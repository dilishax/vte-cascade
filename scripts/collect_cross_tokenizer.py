"""Collector for the cross-tokenizer pair (advisor change 2, regime B2).

The pair is a Qwen2.5-0.5B-Instruct **draft** and a Llama-3.1-8B-Instruct **teacher**:
two different families, two different tokenizers. Speculative decoding needs a shared
vocabulary, so this pair is outside the reach of that method; the verification pass is
not.

Rules of the collector:

* The draft's answer reaches the teacher as **text**. Its token ids and its KV cache never
  reach the teacher: the text is re-tokenised with the teacher's tokenizer, so the judge's
  input is rendered entirely in the teacher's tokenizer.
* The teacher restarts cleanly on reject: the teacher's own answer is generated from
  scratch, with its own prompt and its own decoding settings.
* The pair-specific disagreement ``D`` is recomputed for this pair (it is a property of
  the two models, not of the method).
* Only the **missing** judge pass is computed: the draft's answer is reused, the teacher's
  judge pass is new.
* The timing is paired batch-1: the same rows, the same prompts, the same decoding
  settings for the teacher in every method. The warm-up calls are separate and are not
  counted.

This script needs a GPU and the model weights; it is **not** run by the offline stages.
Run it only after an explicit approval (see ``docs/advisor-revision/RUNBOOK.md``).
"""

from __future__ import annotations

import argparse
import json
import os
import time

DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
JUDGE_TEXT = "Check the solution above. Is its final answer correct? Reply with only Yes or No."

from vte_cascade.deployment_feasibility.regimes import check_uad  # noqa: E402  (reused)


def load_rows(path: str, ids: list[str] | None) -> list[dict]:
    """The eligible rows: the GSM8K train rows of the Study 1 pool, with their questions."""
    rows = [json.loads(line) for line in open(path)]
    if ids:
        wanted = set(ids)
        rows = [r for r in rows if str(r.get("id")) in wanted or str(r.get("idx")) in wanted]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True, help="jsonl with the eligible rows (id, question, gold)")
    ap.add_argument("--out", required=True, help="output folder of this collector")
    ap.add_argument("--draft", default=DRAFT_MODEL)
    ap.add_argument("--teacher", default=TEACHER_MODEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--max-rows", type=int, default=None, help="limit the rows (smoke run)")
    ap.add_argument("--warmup", type=int, default=3, help="warm-up calls, not counted")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--uad-check-only", action="store_true", help="only report the UAD support")
    args = ap.parse_args()

    uad = check_uad()
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/uad_check.json", "w") as f:
        json.dump(uad, f, indent=1)
    print(json.dumps(uad, indent=1))
    if args.uad_check_only:
        return

    import torch

    from vte_cascade.providers.local.decoding import DecodeConfig, Runner, greedy
    from vte_cascade.providers.local.gpu_timing import synchronize, timed
    from vte_cascade.providers.local.models import (
        judge_suffix_ids,
        load_model,
        maths_prompt_ids,
        stop_ids_for,
    )
    from vte_cascade.tasks.answers import disagreement_label, parse_answer

    dtype = getattr(torch, args.dtype)
    draft_tok, draft_model = load_model(args.draft, args.device, dtype)
    teacher_tok, teacher_model = load_model(args.teacher, args.device, dtype)
    stop_ids = stop_ids_for((draft_tok, draft_model), (teacher_tok, teacher_model))
    draft_cfg = DecodeConfig(stop_ids=stop_ids, max_new_tokens=args.max_new_tokens)
    teacher_cfg = DecodeConfig(stop_ids=stop_ids, max_new_tokens=args.max_new_tokens)
    draft_runner = Runner(draft_model, max_len=4096)
    teacher_runner = Runner(teacher_model, max_len=8192)
    judge_ids = judge_suffix_ids(teacher_tok, JUDGE_TEXT)
    yes_id = teacher_tok("Yes", add_special_tokens=False).input_ids[0]
    no_id = teacher_tok("No", add_special_tokens=False).input_ids[0]

    rows = load_rows(args.rows, None)
    if args.max_rows:
        rows = rows[: args.max_rows]

    def draft_answer(row):
        prompt_ids = maths_prompt_ids(draft_tok, row["question"])
        ids, _, truncated = greedy(draft_runner, prompt_ids, draft_cfg)
        text = draft_tok.decode(ids, skip_special_tokens=True)
        return text, truncated

    def teacher_answer(row):
        prompt_ids = maths_prompt_ids(teacher_tok, row["question"])
        ids, _, truncated = greedy(teacher_runner, prompt_ids, teacher_cfg)
        return teacher_tok.decode(ids, skip_special_tokens=True), truncated

    # warm-up, not counted
    for _ in range(args.warmup):
        if rows:
            draft_answer(rows[0])
            teacher_answer(rows[0])

    out_path = f"{args.out}/cross_tokenizer.jsonl"
    with open(out_path, "w") as out:
        for i, row in enumerate(rows):
            # the draft answer (text) and its own timing
            t0 = time.perf_counter()
            text, d_trunc = draft_answer(row)
            synchronize(torch.device(args.device))
            t_draft = time.perf_counter() - t0

            # the teacher's own answer: clean restart, its own prompt and decoding
            t0 = time.perf_counter()
            t_text, t_trunc = teacher_answer(row)
            synchronize(torch.device(args.device))
            t_teacher = time.perf_counter() - t0

            # the teacher's judge pass over the draft's TEXT, rendered in the teacher tokenizer
            t0 = time.perf_counter()
            prompt_ids = maths_prompt_ids(teacher_tok, row["question"])
            answer_ids = teacher_tok(text, add_special_tokens=False).input_ids
            from vte_cascade.core.verifier import verify

            features = verify(
                teacher_runner,
                teacher_tok,
                prompt_ids,
                answer_ids,
                [],
                d_trunc,
                judge_ids,
                yes_id,
                no_id,
                judge_top_k=20,
            )
            synchronize(torch.device(args.device))
            t_verify = time.perf_counter() - t0

            log_odds = float(features["lo"])
            case = str(features["lo_case"])
            d = disagreement_label(
                "gsm8k", parse_answer("gsm8k", text), parse_answer("gsm8k", t_text)
            )
            record = {
                "id": row.get("id", row.get("idx", i)),
                "question": row["question"],
                "gold": row.get("gold"),
                "draft_model": args.draft,
                "teacher_model": args.teacher,
                "draft_answer": text,
                "teacher_answer": t_text,
                "D": int(d),
                "log_odds": log_odds,
                "log_odds_case": case,
                "draft_truncated": bool(d_trunc),
                "teacher_truncated": bool(t_trunc),
                "t_draft_s": t_draft,
                "t_teacher_s": t_teacher,
                "t_verify_s": t_verify,
                "vram_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
                "tokenizer_isolation": "the draft answer is passed as text and re-tokenised by the teacher",
            }
            out.write(json.dumps(record) + "\n")
            out.flush()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
