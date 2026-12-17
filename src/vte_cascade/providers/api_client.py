"""OpenRouter chat-completions client with an on-disk cache, retries and a hard spend cap.

- The API key is read only from the environment variable ``OPENROUTER_API_KEY``; it is never
  written to any file.
- Every request is pinned to one provider endpoint per model (no fallbacks, all parameters required).
- A call counts only after its response line is written and fsynced to its cache file
  ``<run>/api/<model>/<dataset>_<set>_<call>.jsonl``; re-running a stage repeats only missing calls.
- Spend per call = max(usage x list prices, ``usage.cost`` reported by OpenRouter). A call starts
  only if spent + reserved worst cases + its own worst case <= MAX_USD.

Environment overrides: ``API_BASE`` (default from the config), ``API_CONCURRENCY`` (8), ``MAX_USD``.
"""

from __future__ import annotations

import http.client
import json
import os
import random
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from ..registration.prediction_files import to_json_value
from ..tasks.answers import JUDGE_TEXT
from ..tasks.code.data import CODE_JUDGE_TEXT, CODE_MAX_TOKENS_GENERATE

MAX_TOKENS_GENERATE = {"gsm8k": 2048, "math": 4096, "triviaqa": 64}  # SPEC 5.4
MAX_TOKENS_SHORT = 32
TOP_LOGPROBS = 20
CALLS = ["G", "V", "S"]  # generate, verify, short answer; "Grep" = repeat of G (check C9)
TIMEOUT_S = {"G": 900.0, "V": 120.0, "S": 120.0}
MAX_TRIES = 8
PROBE_TIMEOUT_S, PROBE_TRIES = 60.0, 3
RETRY_HTTP_CODES = (408, 409, 429, 500, 502, 503, 504, 520, 522, 524, 529)


def model_dirname(model: str) -> str:
    """Cache folder name of a model id ("org/name" -> "org__name")."""
    return model.replace("/", "__")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_json(path: str, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


def dump_json(obj, path: str) -> None:
    """Atomic JSON write (indent 1)."""
    json.dump(obj, open(path + ".tmp", "w"), indent=1, default=to_json_value)
    os.replace(path + ".tmp", path)


def append_status(run_dir: str, line: str) -> None:
    with open(f"{run_dir}/STATUS.txt", "a") as f:
        f.write(f"{line} {now()}\n")
    print("STATUS", line, flush=True)


def stop(message: str, code: int = 1) -> None:
    """Print a clear one-line reason and exit."""
    print(message, flush=True)
    sys.exit(code)


# ---------------------------------------------------------------- config
def price_per_token(config: dict, model: str) -> tuple[float, float]:
    """(input, output) list price of a model in USD per token; stops if a price is missing."""
    p = config["prices"].get(model) or {}
    if p.get("in") is None or p.get("out") is None:
        stop(f"API STOPPED: no verified price for model {model} in config_C.json (prices, USD per 1M tokens).")
    return p["in"] / 1e6, p["out"] / 1e6


def check_config(config: dict, models: list[str]) -> None:
    """Stop unless prices are dated, the rent is set and every model has a price."""
    if not config.get("prices_verified_on"):
        stop(
            "API STOPPED: config_C.json 'prices_verified_on' is empty. Check every price on "
            "OpenRouter (the pinned provider of each model), then write the date."
        )
    if config.get("RENT_USD_PER_HOUR") in (None, ""):
        stop("API STOPPED: config_C.json 'RENT_USD_PER_HOUR' (3090 rent, USD per hour) is empty.")
    for m in models:
        price_per_token(config, m)


def frozen_config(run_dir: str, config_path: str | None, name: str = "config_C.json") -> dict:
    """Copy the API config into the run folder once (first API stage, as ``name``) and use that copy afterwards.

    Prices therefore cannot change after the first API stage; a differing source file only warns.
    """
    frozen = f"{run_dir}/{name}"
    if not os.path.exists(frozen):
        if not config_path or not os.path.exists(config_path):
            stop(f"API STOPPED: config file {config_path} not found.")
        shutil.copy(config_path, frozen)
    elif config_path and os.path.exists(config_path) and json.load(open(config_path)) != json.load(open(frozen)):
        print(
            f"WARNING: {config_path} differs from the frozen copy {frozen}; the frozen copy is used "
            "(prices cannot change after the first API stage)."
        )
    return json.load(open(frozen))


def api_key() -> str:
    """The OpenRouter key from ``OPENROUTER_API_KEY``; stops with a message when it is missing."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        stop(
            "API STOPPED: the environment variable OPENROUTER_API_KEY is not set "
            "(export OPENROUTER_API_KEY=... in this terminal).",
            2,
        )
    return key


# ---------------------------------------------------------------- requests and responses
def request_body(model: str, call: str, dataset: str, row: dict, no_think: bool = False) -> dict:
    """Chat-completions body of one call (SPEC 5.6), temperature 0.

    G: [user: task prompt]. V: [user: task prompt, assistant: small answer, user: judge], one
    token with top-20 logprobs. S: [user: short-answer prompt], 32 tokens. ``no_think`` adds
    ``reasoning: {effort: "none"}`` (Qwen3 non-thinking mode).
    """
    if call == "G":
        messages = [{"role": "user", "content": row["prompt"]}]
        max_tokens = CODE_MAX_TOKENS_GENERATE if dataset == "code" else MAX_TOKENS_GENERATE[dataset]
    elif call == "V":
        messages = [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["text"]},
            {"role": "user", "content": CODE_JUDGE_TEXT if dataset == "code" else JUDGE_TEXT},
        ]
        max_tokens = 1
    else:
        messages, max_tokens = [{"role": "user", "content": row["short_prompt"]}], MAX_TOKENS_SHORT
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if call == "V":
        body.update(logprobs=True, top_logprobs=TOP_LOGPROBS)
    if no_think:
        body["reasoning"] = {"effort": "none"}  # OpenRouter: "Disables reasoning entirely"
    return body


def response_text(record: dict) -> str:
    """Message content of a cached record ("" if missing)."""
    choices = (record.get("response") or {}).get("choices") or [{}]
    return choices[0].get("message", {}).get("content") or ""


def top_logprobs(record: dict) -> list[tuple[str, float]]:
    """(token, logprob) list of the first generated token of a cached V record ([] if missing)."""
    try:
        first = record["response"]["choices"][0]["logprobs"]["content"][0]
        return [(t["token"], t["logprob"]) for t in first["top_logprobs"]]
    except (KeyError, IndexError, TypeError):
        return []


def returned_reasoning(response: dict | None) -> bool:
    """True if the reply contains reasoning text or reasoning tokens (thinking mode is on)."""
    message = ((response or {}).get("choices") or [{}])[0].get("message", {}) or {}
    usage = (response or {}).get("usage") or {}
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return (
        "<think>" in (message.get("content") or "")
        or any(str(message.get(k) or "").strip() for k in ("reasoning", "reasoning_content", "reasoning_details"))
        or reasoning_tokens > 0
    )


def error_in_body(response) -> str | None:
    """OpenRouter may answer HTTP 200 with an error object and no choices, or finish_reason "error"."""
    if not isinstance(response, dict):
        return "response is not a JSON object"
    choices = response.get("choices") or []
    if response.get("error") or not choices:
        return f"200 with error: {json.dumps(response.get('error'))[:200]}"
    if choices[0].get("finish_reason") == "error" or choices[0].get("error"):
        return f"200 with finish_reason error: {json.dumps(choices[0].get('error'))[:200]}"
    return None


class Client:
    """Bounded-concurrency client; see the module docstring for the cache and spend rules.

    Parameters
    ----------
    base_url : str
        OpenAI-compatible base URL (".../api/v1").
    key : str
        API key (kept in memory only).
    config : dict
        Frozen config_C.json (prices, provider tags).
    max_usd : float
        Hard spend cap.
    spent0 : float
        Spend already recorded in the cache.
    concurrency : int
        Number of calls in flight.
    time_scale : float
        Multiplies every timeout and back-off wait (1.0 in real runs; small in mock tests).
    """

    def __init__(
        self,
        base_url: str,
        key: str,
        config: dict,
        max_usd: float,
        spent0: float = 0.0,
        concurrency: int = 8,
        time_scale: float = 1.0,
    ):
        self.base_url, self.key, self.config = base_url.rstrip("/"), key, config
        self.max_usd, self.concurrency, self.time_scale = max_usd, concurrency, time_scale
        self.spent, self.reserved, self.lock = spent0, 0.0, threading.Lock()
        self.failed: list[tuple[str, str]] = []
        self.abort: str | None = None
        self.capped = False
        self.n_ok = 0
        self.max_tries = MAX_TRIES

    def post(self, body: dict, timeout: float) -> dict:
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def pin_provider(self, body: dict) -> dict:
        """One provider endpoint per model, no fallbacks, only endpoints that support every parameter."""
        tag = (self.config["prices"].get(body["model"]) or {}).get("provider_tag")
        if not tag:
            return body
        return dict(body, provider={"order": [tag], "allow_fallbacks": False, "require_parameters": True})

    def call(self, job: dict, timeout: float | None = None, tries: int | None = None):
        """Send one job with retries. Returns (response, latency_s) or (None, error text).

        Retried: HTTP 408/409/429/5xx, HTTP-200 error bodies, network errors, incomplete reads.
        401/403 (key rejected) and 402 (credit used up) abort the whole run.
        """
        body, error = self.pin_provider(job["body"]), ""
        job["body"] = body
        tries = tries or self.max_tries
        for k in range(tries):
            if self.abort:
                return None, self.abort
            start = time.perf_counter()
            try:
                response = self.post(body, (timeout or TIMEOUT_S[job["call"][0]]) * self.time_scale)
                error = error_in_body(response)
                if error is None:
                    return response, time.perf_counter() - start
                wait = min(60.0, 2.0**k)
            except urllib.error.HTTPError as e:
                error = f"HTTP {e.code}: {e.read()[:200]!r}"
                if e.code in (401, 403):
                    self.abort = f"API key rejected ({error})"
                    return None, self.abort
                if e.code == 402:
                    self.abort = f"OpenRouter credit is used up: add credit, then run the same command again ({error})"
                    return None, self.abort
                if e.code not in RETRY_HTTP_CODES:
                    return None, error
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    wait = float(retry_after)
                else:
                    wait = min(60.0, 2.0**k)
            except (
                urllib.error.URLError,
                socket.timeout,
                TimeoutError,
                ConnectionError,
                OSError,
                http.client.HTTPException,
                ValueError,
            ) as e:  # HTTPException: e.g. IncompleteRead from a cut connection
                error = f"{type(e).__name__}: {str(e)[:200]}"
                wait = min(60.0, 2.0**k)
            if k + 1 < tries:
                time.sleep(wait * self.time_scale + random.random() * self.time_scale)
        return None, f"gave up after {tries} tries: {error}"

    def list_price_usd(self, model: str, usage: dict | None) -> float:
        p_in, p_out = price_per_token(self.config, model)
        usage = usage or {}
        return usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out

    def spend_usd(self, model: str, response: dict | None) -> tuple[float, float, float | None]:
        """(spend counted = max of the two, list-price USD, USD reported in ``usage.cost`` or None)."""
        usage = (response or {}).get("usage") or {}
        listed = self.list_price_usd(model, usage)
        reported = usage.get("cost")
        reported = float(reported) if isinstance(reported, (int, float)) else None
        return max(listed, reported or 0.0), listed, reported

    def worst_case_usd(self, job: dict) -> float:
        """Reserved before sending: input characters / 2 tokens x p_in + max_tokens x p_out."""
        p_in, p_out = price_per_token(self.config, job["body"]["model"])
        return len(json.dumps(job["body"]["messages"])) / 2.0 * p_in + job["body"]["max_tokens"] * p_out

    def run(self, jobs: list[dict]) -> "Client":
        """Send all jobs (stops early on abort or when the cap would be exceeded)."""
        slots = threading.Semaphore(self.concurrency)

        def work(job: dict, reserved: float) -> None:
            try:
                try:
                    response, latency = self.call(job)
                except Exception as e:  # never lose a job silently: it goes to the failed list
                    response, latency = None, f"unexpected {type(e).__name__}: {str(e)[:200]}"
                if response is None:
                    with self.lock:
                        self.failed.append((job["key"], latency))
                        self.reserved -= reserved
                    return
                record = {
                    "key": job["key"],
                    "qid": job["qid"],
                    "id": job["id"],
                    "call": job["call"],
                    "model": job["body"]["model"],
                    "provider_model": response.get("model"),
                    "provider": response.get("provider"),
                    "usage": response.get("usage"),
                    "latency_s": latency,
                    "ts": now(),
                    "ts_unix": time.time(),
                    "request": job["body"],
                    "response": response,
                }
                record["usd"], record["usd_list"], record["usd_reported"] = self.spend_usd(
                    job["body"]["model"], response
                )
                with self.lock:
                    with open(job["path"], "a") as f:
                        f.write(json.dumps(record) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    self.spent += record["usd"]
                    self.reserved -= reserved
                    self.n_ok += 1
                    if self.n_ok % 200 == 0:
                        print(f"  {now()} {self.n_ok} calls done, spend {self.spent:.4f} USD", flush=True)
            finally:
                slots.release()

        with ThreadPoolExecutor(self.concurrency) as pool:
            for job in jobs:
                slots.acquire()
                if self.abort:
                    slots.release()
                    break
                worst = self.worst_case_usd(job)
                with self.lock:
                    if self.spent + self.reserved + worst > self.max_usd:
                        self.capped = True
                    else:
                        self.reserved += worst
                if self.capped:
                    slots.release()
                    break
                pool.submit(work, job, worst)
        return self


# ---------------------------------------------------------------- cache
def cached_records(path: str) -> dict[str, dict]:
    """Completed calls of one cache file by key (a truncated last line from a kill is ignored)."""
    out = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                record = json.loads(line)
                out[record["key"]] = record
            except json.JSONDecodeError:
                pass
    return out


def total_spend(run_dir: str, field: str = "usd") -> dict[str, float]:
    """Per-model sum of ``usd`` (counted), ``usd_list`` or ``usd_reported`` over the cache (missing -> 0)."""
    totals: dict[str, float] = {}
    for root, _, files in os.walk(f"{run_dir}/api"):
        for name in files:
            if name.endswith(".jsonl"):
                for r in cached_records(os.path.join(root, name)).values():
                    totals[r["model"]] = totals.get(r["model"], 0.0) + (r.get(field) or 0.0)
    return totals


def call_key(model: str, dataset: str, split: str, call: str, qid: int) -> str:
    return f"{model}|{dataset}|{split}|{call}|{qid}"


def make_jobs(
    run_dir: str,
    model: str,
    dataset: str,
    split: str,
    rows: list[dict],
    calls: list[str],
    no_think: bool,
    n_repeat: int = 0,
) -> list[dict]:
    """Jobs for all calls not yet in the cache. ``Grep`` repeats G on the first ``n_repeat`` rows."""
    os.makedirs(f"{run_dir}/api/{model_dirname(model)}", exist_ok=True)
    jobs = []
    for call in calls:
        path = f"{run_dir}/api/{model_dirname(model)}/{dataset}_{split}_{call}.jsonl"
        done = cached_records(path)
        for r in rows[:n_repeat] if call == "Grep" else rows:
            key = call_key(model, dataset, split, call, r["qid"])
            if key not in done:
                jobs.append(
                    {
                        "key": key,
                        "path": path,
                        "qid": r["qid"],
                        "id": r["id"],
                        "call": call,
                        "body": request_body(model, call[0], dataset, r, no_think),
                    }
                )
    return jobs


def execute(run_dir: str, config: dict, jobs: list[dict], what: str, time_scale: float = 1.0) -> None:
    """Run jobs with the key from the environment; stop with a clear line on abort, cap or failures."""
    key = api_key()
    spent = sum(total_spend(run_dir).values())
    max_usd = float(os.environ.get("MAX_USD", config.get("MAX_USD", 30)))
    print(f"{what}: {len(jobs)} calls to make; spend so far {spent:.4f} USD; MAX_USD {max_usd}", flush=True)
    if not jobs:
        return
    if spent >= max_usd:
        stop(f"API STOPPED: spend {spent:.2f} USD has reached MAX_USD {max_usd}.")
    client = Client(
        os.environ.get("API_BASE", config["api_base"]),
        key,
        config,
        max_usd,
        spent,
        int(os.environ.get("API_CONCURRENCY", "8")),
        time_scale,
    ).run(jobs)
    print(f"{what}: {client.n_ok} calls done, total spend {client.spent:.4f} USD", flush=True)
    if client.abort:
        stop(f"API STOPPED: {client.abort}")
    if client.capped:
        stop(
            f"API STOPPED: MAX_USD {max_usd} would be exceeded (spend {client.spent:.2f} USD). "
            "Nothing more was sent. Raise MAX_USD only if the owner agrees."
        )
    if client.failed:
        stop(
            f"API FAILED: {len(client.failed)} calls failed after retries (first: "
            f"{client.failed[0][0]}: {client.failed[0][1]}). Re-run the same command to retry only "
            "the missing calls."
        )
