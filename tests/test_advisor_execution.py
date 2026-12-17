import json

import numpy as np
import pytest

from vte_cascade.cli import build_parser
from vte_cascade.deployment_feasibility import live_latency, prospective
from vte_cascade.providers.api_client import Client, call_key, request_body
from vte_cascade.tasks.loaders import gsm8k_train_splits


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def historical_r2(tmp_path):
    study2 = tmp_path / "study2"
    study2.mkdir()
    model = live_latency.MODEL
    config = {
        "api_base": live_latency.BASE,
        "prices_verified_on": "2026-11-12",
        "prices": {model: {"provider": "AkashML", "provider_tag": "akashml/fp8", "in": 0.20, "out": 0.52}},
    }
    (study2 / "config_C.json").write_text(json.dumps(config))
    rows = [
        {"qid": i, "id": f"train:{j}", "prompt": f"q{i}", "short_prompt": f"short{i}", "text": "draft"}
        for i, j in enumerate(gsm8k_train_splits()["cal"][:50])
    ]
    write_jsonl(study2 / "small/gsm8k_cal.jsonl", rows)
    pin = Client(live_latency.BASE, "", config, 0.10).pin_provider
    for call in "GVS":
        write_jsonl(
            study2 / live_latency._call_path(call),
            [
                {
                    "key": call_key(model, "gsm8k", "cal", call, row["qid"]),
                    "id": row["id"],
                    "qid": row["qid"],
                    "call": call,
                    "model": model,
                    "provider_model": model,
                    "provider": "AkashML",
                    "request": pin(request_body(model, call, "gsm8k", row)),
                    "latency_s": float(row["qid"] + 1),
                    "usd_list": 0.00001,
                    "usd_reported": 0.00001,
                }
                for row in reversed(rows)
            ],
        )
    return study2


def test_r2_dry_joins_registered_rows_by_id_and_never_checks_key(historical_r2, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dry run attempted an API operation")

    monkeypatch.setattr(live_latency, "api_key", forbidden)
    monkeypatch.setattr(Client, "post", forbidden)
    result = live_latency.run(historical_r2)
    assert (result["rows"], result["call_cap"], result["requests_sent"]) == (50, 150, 0)
    assert result["saved_call_mean_s"] == dict.fromkeys("GVS", 25.5)
    path = historical_r2 / live_latency._call_path("V")
    path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    with pytest.raises(ValueError, match="missing saved record"):
        live_latency.run(historical_r2)


def test_r2_records_paired_timings_and_refuses_to_reuse_output(historical_r2, tmp_path, monkeypatch):
    requests = []

    def post(self, body, timeout):
        requests.append(body)
        assert self.concurrency == self.max_tries == 1
        assert body["provider"] == {"order": ["akashml/fp8"], "allow_fallbacks": False, "require_parameters": True}
        choice = {"message": {"content": "ok"}}
        if body.get("logprobs"):
            choice["logprobs"] = {"content": [{"top_logprobs": [{"token": "Yes", "logprob": -0.1}]}]}
        return {
            "model": live_latency.MODEL,
            "provider": "AkashML",
            "choices": [choice],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.00001},
        }

    monkeypatch.setattr(Client, "post", post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    monkeypatch.setenv("MAX_USD", "1000")
    out = tmp_path / "new-run"
    result = live_latency.run(historical_r2, out)
    assert len(requests) == result["requests_sent"] == 150
    assert result["max_usd"] == 0.10 and result["spend_usd"] == pytest.approx(0.0015)
    assert result["latency"]["G+V+S"]["saved_mean_s"] == 76.5
    rows = [json.loads(line) for line in (out / "paired.jsonl").read_text().splitlines()]
    assert len(rows) == 50 and all(r["live_serial_row_wall_s"] >= r["live_s"]["G+V+S"] for r in rows)
    assert json.loads((out / "summary.json").read_text()) == result
    with pytest.raises(FileExistsError):
        live_latency.run(historical_r2, out)
    assert len(requests) == 150


def test_r2_first_failed_attempt_stops_without_retry(historical_r2, tmp_path, monkeypatch):
    requests = []

    def post(self, body, timeout):
        requests.append(body)
        raise TimeoutError("mock timeout")

    monkeypatch.setattr(Client, "post", post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    out = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="mock timeout"):
        live_latency.run(historical_r2, out)
    assert len(requests) == 1
    assert not (out / "summary.json").exists()


def test_r2_spend_cap_can_stop_before_any_request(historical_r2, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("reservation already exceeded the cap")

    monkeypatch.setattr(Client, "post", forbidden)
    monkeypatch.setattr(Client, "worst_case_usd", lambda self, job: 0.11)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    with pytest.raises(RuntimeError, match="spend cap"):
        live_latency.run(historical_r2, tmp_path / "capped-run")


def test_r3_preflight_proves_overlap_and_refuses_the_frozen_sample(tmp_path, capsys):
    round2 = tmp_path / "study1/round2"
    round2.mkdir(parents=True)
    for split, ids in gsm8k_train_splits().items():
        np.savez(round2 / f"raw_{split}.npz", ids=ids)
        if split in ("dev", "cal"):
            write_jsonl(tmp_path / f"study2/small/gsm8k_{split}.jsonl", [{"id": f"train:{i}"} for i in ids])
    args = build_parser().parse_args(["deployment-feasibility", "prospective-preflight", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit, match="previously used questions"):
        args.handler(args)
    result = json.loads(capsys.readouterr().out)
    assert not result["ready"]
    assert result["splits"]["cal"] == {"rows": 200, "seen_study1": 20, "seen_study2": 14, "seen_in_either": 20}
    assert result["splits"]["test"] == {"rows": 2000, "seen_study1": 222, "seen_study2": 69, "seen_in_either": 222}
    assert result["planned_api_calls"] == 22000
    cal, test = prospective.frozen_indices().values()
    assert len(set(cal) | set(test)) == 2200
