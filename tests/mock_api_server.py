"""Mock OpenRouter-style chat-completions server for the API tests (never used with a real key).

Returns replies with ``usage`` (including ``usage.cost``) and logprobs, and can inject HTTP 429 / 500,
timeouts, HTTP-200 error bodies, missing logprobs, reasoning output and unknown models.

Model-name rules: "nolp" -> no logprobs (HTTP 404 "No endpoints found" when provider.require_parameters
is true, as on OpenRouter); "think" -> reasoning returned unless reasoning.effort is "none" (a
"reasoning" field for any other model with require_parameters -> 404); "missing" -> 404; "dead" -> 500.
GET /stats returns request counts.

Code task: a value of the --answers file may be a list of reply texts (e.g. the small reply, a correct and a broken
code block); the G reply of that question is one of them, chosen from a hash of the request (deterministic).

Usage: python tests/mock_api_server.py --port 8765 [--answers FILE] [--rate429 0.1] [--rate500 0.05]
       [--rate_timeout 0.02] [--rate_err200 0.05] [--sleep 0] [--cost_factor 0.98]
"""

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8765)
parser.add_argument(
    "--answers", help="JSON {question text: small-model answer text}, to make the large model agree sometimes"
)
parser.add_argument("--rate429", type=float, default=0.0)
parser.add_argument("--rate500", type=float, default=0.0)
parser.add_argument("--rate_timeout", type=float, default=0.0)
parser.add_argument("--rate_err200", type=float, default=0.0)
parser.add_argument(
    "--cost_factor", type=float, default=0.98, help="usage.cost = factor x tokens at 0.1 / 0.5 USD per 1M"
)
parser.add_argument("--timeout_sleep", type=float, default=3.0)
parser.add_argument("--sleep", type=float, default=0.0)
parser.add_argument("--agree", type=float, default=0.6)
ARGS = parser.parse_args()
ANSWERS = json.load(open(ARGS.answers)) if ARGS.answers else {}
LOCK = threading.Lock()
SEEN: dict[str, int] = {}
STATS = {"requests": 0, "ok": 0, "429": 0, "500": 0, "timeout": 0, "404": 0, "err200": 0}
FILLER = [
    "Correct",
    "The",
    "I",
    "**",
    "Answer",
    "1",
    "A",
    "It",
    "This",
    "Based",
    "There",
    "To",
    "We",
    "In",
    "Let",
    "So",
    "For",
    "If",
    "Not",
    "Well",
]


def uniform(text: str, salt: str = "") -> float:
    """Deterministic number in [0, 1] from a text."""
    return int(hashlib.sha256((salt + text).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def question_of(text: str):
    return next((q for q in ANSWERS if q in text), None)


def reply(body: dict):
    messages, model = body["messages"], body["model"]
    key = json.dumps(messages, sort_keys=True) + model
    think = "think" in model and (body.get("reasoning") or {}).get("effort") != "none"
    if body.get("max_tokens") == 1:  # V call: one token + top logprobs
        u, yes = uniform(key, "case"), uniform(key, "yes") < 0.6
        tops = [{"token": t, "logprob": -2.0 - i} for i, t in enumerate(FILLER)]
        if u < 0.85:
            tops[:2] = [
                {"token": "Yes" if yes else "No", "logprob": -0.1},
                {"token": "No" if yes else " yes", "logprob": -2.5},
            ]
        elif u < 0.92:
            tops[0] = {"token": " YES", "logprob": -0.05}
        elif u < 0.98:
            tops[0] = {"token": "no ", "logprob": -0.2}
        content = tops[0]["token"]
        logprobs = (
            None
            if "nolp" in model
            else {
                "content": [
                    {
                        "token": content,
                        "logprob": tops[0]["logprob"],
                        "top_logprobs": tops[: body.get("top_logprobs", 0)],
                    }
                ]
            }
        )
        return content, logprobs, "length", think
    question = question_of(messages[0]["content"])
    if question and isinstance(ANSWERS[question], list):  # code task: one of the given replies
        variants = ANSWERS[question]
        return variants[int(uniform(key, "variant") * len(variants)) % len(variants)], None, "stop", think
    text = (
        ANSWERS[question]
        if question and uniform(key, "agree") < ARGS.agree
        else f"The answer is \\boxed{{{int(uniform(key, 'num') * 1000)}}}."
    )
    if body.get("max_tokens", 9999) <= 32:
        text = text[-60:]
    return text, None, "stop", think


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code: int, obj) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def count(self, key: str) -> None:
        with LOCK:
            STATS[key] += 1

    def do_GET(self):
        with LOCK:
            self.send(200, dict(STATS, unique=len(SEEN)))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        key = json.dumps(body, sort_keys=True)
        with LOCK:
            STATS["requests"] += 1
            attempt = SEEN.get(key, 0)
            SEEN[key] = attempt + 1
        if ARGS.sleep:
            time.sleep(ARGS.sleep)
        if not self.headers.get("Authorization", "").startswith("Bearer "):
            return self.send(401, {"error": "no key"})
        if "missing" in body["model"]:
            self.count("404")
            return self.send(404, {"error": "model not found"})
        require = (body.get("provider") or {}).get("require_parameters")
        if require and (
            ("nolp" in body["model"] and body.get("logprobs")) or ("reasoning" in body and "think" not in body["model"])
        ):
            self.count("404")
            return self.send(
                404, {"error": {"code": 404, "message": "No endpoints found that can handle the requested parameters."}}
            )
        if "dead" in body["model"]:
            self.count("500")
            return self.send(500, {"error": "dead"})
        if attempt == 0:  # the first attempt of a request may fail; retries succeed
            u = uniform(key, "fail")
            if u < ARGS.rate429:
                self.count("429")
                return self.send(429, {"error": "rate limit"})
            if u < ARGS.rate429 + ARGS.rate500:
                self.count("500")
                return self.send(500, {"error": "server error"})
            if u < ARGS.rate429 + ARGS.rate500 + ARGS.rate_timeout:
                self.count("timeout")
                time.sleep(ARGS.timeout_sleep)
                return self.send(500, {"error": "late"})
            if u < ARGS.rate429 + ARGS.rate500 + ARGS.rate_timeout + ARGS.rate_err200:
                self.count("err200")
                return self.send(
                    200, {"id": "mock", "error": {"code": 502, "message": "provider error during generation"}}
                )
        content, logprobs, finish, think = reply(body)
        prompt_tokens = sum(len(m["content"]) for m in body["messages"]) // 4 + 10
        completion_tokens = 1 if body.get("max_tokens") == 1 else len(content) // 4 + 1
        self.count("ok")
        choice = {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}
        if think:
            choice["message"]["reasoning"] = "let me think"
        if logprobs is not None:
            choice["logprobs"] = logprobs
        provider = ((body.get("provider") or {}).get("order") or ["MockProvider"])[0]
        self.send(
            200,
            {
                "id": "mock",
                "object": "chat.completion",
                "model": body["model"] + "-mock",
                "provider": provider,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "cost": ARGS.cost_factor * (prompt_tokens * 0.1 + completion_tokens * 0.5) / 1e6,
                    "completion_tokens_details": {"reasoning_tokens": 5 if think else 0},
                },
            },
        )


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"mock API on http://127.0.0.1:{ARGS.port}/api/v1", flush=True)
    server.serve_forever()
