"""Compare translators on the held-out test set. This produces the track's required evidence.

Each --target is  label|base_url|model[|API_KEY_ENV]
  * no API_KEY_ENV -> treated as a local vLLM/llama.cpp server (thinking disabled for Qwen3)

Example:
  python3 eval/eval.py \
    --target "distilled|http://localhost:8001/v1|de-en" \
    --target "base|http://localhost:8001/v1|Qwen/Qwen3-1.7B" \
    --target "cloud|https://api.openai.com/v1|gpt-4.1|OPENAI_API_KEY"

Metrics (scored on RAW output, no cleanup):
  chrF        translation quality vs reference (rows whose reference is not <WAIT>)
  wait_acc    correct hold-back decisions on final=false rows
  clean       output is a single bare line: no "Here is…", quotes, notes
  wrong_lang  output is in the source language instead of the target
  never_wait  % of final=true rows where the model wrongly said <WAIT>  (lower is better)
  p50/p95 ms  request latency
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import sacrebleu
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from pipeline.prompt import SYSTEM_PROMPT, WAIT  # noqa: E402

PREAMBLE = re.compile(r"^\s*(here('s| is)|translation|übersetzung|sure|okay|certainly|hier ist)\b", re.I)
DE = {"der", "die", "das", "und", "ich", "sie", "ist", "nicht", "ein", "eine", "mit", "zu", "wir",
      "du", "es", "bitte", "ja", "ob", "dass", "um", "für", "im", "uns", "mein", "meine"}
EN = {"the", "and", "i", "you", "is", "not", "a", "to", "we", "it", "with", "please", "yes",
      "that", "my", "for", "at", "of", "can", "do", "i'm", "whether"}


def guess_lang(text: str) -> str:
    words = re.findall(r"[a-zäöüß']+", text.lower())
    de, en = sum(w in DE for w in words), sum(w in EN for w in words)
    return "de" if de > en else "en" if en > de else "?"


def is_clean(out: str) -> bool:
    s = out.strip()
    if not s or "\n" in s or PREAMBLE.match(s) or "<think>" in s:
        return False
    return not (len(s) > 1 and s[0] == s[-1] and s[0] in "\"'“”„")


def parse_target(spec: str):
    parts = spec.split("|")
    if len(parts) not in (3, 4):
        raise SystemExit(f"bad --target {spec!r}")
    label, url, model = parts[:3]
    key_env = parts[3] if len(parts) == 4 else None
    key = os.environ.get(key_env, "") if key_env else "none"
    return label, OpenAI(base_url=url, api_key=key), model, key_env is None


def run_target(client, model, local, rows):
    preds, lat = [], []
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if local else None
    for row in rows:
        t0 = time.perf_counter()
        r = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=96, extra_body=extra,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": row["question"]}])
        lat.append((time.perf_counter() - t0) * 1000)
        preds.append((r.choices[0].message.content or "").strip())
    return preds, lat


def score(rows, preds, lat):
    trans_h, trans_r = [], []
    wait_ok = wait_n = final_n = final_wait = clean = wrong = lang_n = 0
    for row, pred in zip(rows, preds):
        q, ref = row["question"], row["answer"]
        final = "final: true" in q
        tgt = q.split("\n", 1)[0].split("->")[1].strip()
        said_wait = WAIT in pred
        if not final:
            wait_n += 1
            wait_ok += said_wait == (ref == WAIT)
        else:
            final_n += 1
            final_wait += said_wait
        if ref != WAIT:
            trans_h.append("" if said_wait else pred)
            trans_r.append(ref)
            if not said_wait:
                clean += is_clean(pred)
                g = guess_lang(pred)
                if g != "?":
                    lang_n += 1
                    wrong += g != tgt
    n_trans = len(trans_r)
    return {
        "chrF": round(sacrebleu.corpus_chrf(trans_h, [trans_r]).score, 1),
        "wait_acc": round(100 * wait_ok / max(wait_n, 1), 1),
        "clean": round(100 * clean / max(n_trans, 1), 1),
        "wrong_lang": round(100 * wrong / max(lang_n, 1), 1),
        "never_wait": round(100 * final_wait / max(final_n, 1), 1),
        "p50_ms": round(statistics.median(lat)),
        "p95_ms": round(sorted(lat)[int(0.95 * (len(lat) - 1))]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=str(ROOT / "distil/de-en/test.jsonl"))
    ap.add_argument("--target", action="append", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval/results.json"))
    args = ap.parse_args()

    rows = []
    for line in Path(args.test).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if "messages" in r:  # distil labs format
            r = {"question": r["messages"][-2]["content"], "answer": r["messages"][-1]["content"]}
        rows.append(r)
    results, samples = {}, {}
    for spec in args.target:
        label, client, model, local = parse_target(spec)
        print(f"running {label} ({model}) on {len(rows)} rows…", file=sys.stderr)
        preds, lat = run_target(client, model, local, rows)
        results[label] = score(rows, preds, lat)
        samples[label] = preds

    cols = ["chrF", "wait_acc", "clean", "wrong_lang", "never_wait", "p50_ms", "p95_ms"]
    print("\n| model | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for label, m in results.items():
        print(f"| {label} | " + " | ".join(str(m[c]) for c in cols) + " |")
    print("\n(higher is better except wrong_lang, never_wait, latency)")

    Path(args.out).write_text(json.dumps({
        "metrics": results,
        "rows": [{"question": r["question"], "reference": r["answer"],
                  **{label: samples[label][i] for label in samples}} for i, r in enumerate(rows)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"per-row outputs -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
