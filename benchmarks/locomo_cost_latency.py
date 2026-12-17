"""Measured cost and reply time: the whole history pasted in vs collivind's recall.

BENCHMARKS.md's cost table estimates tokens from word counts and has no timing.
This script asks the same LoCoMo questions with the same reader prompt as
locomo_summary_qa.py, but reads the model's own accounting for every call
(`claude -p --output-format json`): prompt tokens, output tokens, the cost the
CLI reports at API list prices, and the API time of the reply. Prompt caching
is turned off (DISABLE_PROMPT_CACHING=1) so every call pays for, and waits for,
its whole prompt: the plain case of an app that sends the context each time.

Arms (contexts built by locomo_summary_qa.py into <work>/contexts.json):
  none                the question alone: the fixed cost of every call (prompt template, CLI overhead)
  full                the whole conversation pasted in
  hook_default        collivind's prompt hook at its shipped defaults
  hook_default_summ   the same, with one summary memory per session

    uv run python benchmarks/locomo_summary_qa.py locomo10.json summaries.json --work benchmarks/data/cost \\
        --n 300 --arms full,hook_default,hook_default_summ
    uv run python benchmarks/locomo_cost_latency.py locomo10.json --work benchmarks/data/cost --model haiku

Correctness uses locomo_summary_qa.py's judge (Mem0's prompt) through the CLI,
cached by prompt hash. The report holds ids and numbers only, no dataset text
(LoCoMo is CC BY-NC); --work holds dataset text and stays out of commits.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locomo_summary_qa import JUDGE, READER, Claude, mcnemar_exact, sample_questions  # noqa: E402

ARMS = ("none", "full", "hook_default", "hook_default_summ")


class MeteredClaude:
    """One uncached `claude -p` call per prompt, keeping the CLI's usage and timing; cached on disk by prompt hash."""

    def __init__(self, model: str, cache_path: Path):
        self.model, self.lock, self.cache = model, threading.Lock(), {}
        self.empty = Path(tempfile.mkdtemp(prefix="collivind-claude-"))
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                row = json.loads(line)
                self.cache.setdefault(row["k"], row["v"])
        self.file = cache_path.open("a")
        self.env = {**os.environ, "DISABLE_PROMPT_CACHING": "1"}

    def __call__(self, prompt: str) -> dict:
        key = hashlib.sha256((self.model + "\0" + prompt).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        err = ""
        for _ in range(4):
            p = subprocess.run(
                ["claude", "-p", "--model", self.model, "--setting-sources", "", "--strict-mcp-config", "--tools", "",
                 "--system-prompt", "You are a careful assistant.", "--no-session-persistence",
                 "--output-format", "json"],
                input=prompt, capture_output=True, text=True, cwd=self.empty, timeout=600, env=self.env,
            )  # fmt: skip
            try:
                out = json.loads(p.stdout)
            except json.JSONDecodeError:
                err = (p.stderr or p.stdout)[-300:]
                continue
            usage = out.get("usage") or {}
            if out.get("is_error") or not usage.get("output_tokens"):
                err = str(out.get("result"))[-300:]
                continue
            row = {
                "answer": (out.get("result") or "").strip(),
                "prompt_tokens": usage.get("input_tokens", 0)
                + usage.get("cache_creation_input_tokens", 0)
                + usage.get("cache_read_input_tokens", 0),
                "cache_read_tokens": usage.get("cache_read_input_tokens", 0),
                "cache_write_tokens": usage.get("cache_creation_input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "cost_usd": out.get("total_cost_usd", 0.0),
                "api_ms": out.get("duration_api_ms", 0),
            }
            with self.lock:
                if key in self.cache:
                    return self.cache[key]
                self.cache[key] = row
                self.file.write(json.dumps({"k": key, "v": row}) + "\n")
                self.file.flush()
            return row
        raise RuntimeError(f"claude failed: {err}")


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarise(rows: list) -> dict:
    ms = [r["api_ms"] for r in rows]
    return {
        "correct_pct": round(100 * sum(r["correct"] for r in rows) / len(rows), 1),
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in rows)),
        "output_tokens_mean": round(statistics.mean(r["output_tokens"] for r in rows), 1),
        "cache_read_tokens_total": sum(r["cache_read_tokens"] for r in rows),
        "cache_write_tokens_total": sum(r["cache_write_tokens"] for r in rows),
        "cost_usd_per_1000_questions": round(1000 * statistics.mean(r["cost_usd"] for r in rows), 2),
        "api_ms_median": round(statistics.median(ms)),
        "api_ms_p90": round(pct(ms, 0.9)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--work", required=True, help="directory holding contexts.json (dataset text!)")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--judge-model", default="haiku")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--workers", type=int, default=4, help="parallel calls; fewer keeps timings cleaner")
    parser.add_argument("--out", required=True, help="report path (ids and numbers only, safe to commit)")
    args = parser.parse_args()

    work = Path(args.work)
    data = {s["sample_id"]: s for s in json.loads(Path(args.dataset).read_text())}
    sample = sample_questions(list(data.values()), args.n)
    contexts = json.loads((work / "contexts.json").read_text())
    arms = args.arms.split(",")
    reader = MeteredClaude(args.model, work / f"metered_{args.model}.jsonl")
    judge = Claude(args.judge_model, work / f"judge_{args.judge_model}.jsonl")

    def one(job):
        (sid, i), arm = job
        qa, conv = data[sid]["qa"][i], data[sid]["conversation"]
        context = "\n".join(contexts[f"{sid}:{i}"][arm])
        call = reader(READER.format(a=conv["speaker_a"], b=conv["speaker_b"], context=context, question=qa["question"]))
        verdict = judge(
            JUDGE.format(question=qa["question"], gold_answer=qa["answer"], generated_answer=call["answer"])
        )
        ok = "CORRECT" in verdict.upper() and "WRONG" not in verdict.upper()
        return f"{sid}:{i}", arm, {k: v for k, v in call.items() if k != "answer"} | {"correct": ok}

    jobs = [(q, a) for q in sample for a in arms]
    results: dict = {arm: {} for arm in arms}
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (qid, arm, row) in enumerate(pool.map(one, jobs), 1):
            results[arm][qid] = row
            if n % 50 == 0:
                print(f"{n}/{len(jobs)}", flush=True)

    report = {
        "n": len(sample),
        "reader": args.model,
        "judge": args.judge_model,
        "prompt_caching": "off",
        "arms": {arm: summarise(list(results[arm].values())) for arm in arms},
        "mcnemar": {},
        "per_question": results,
    }
    if "none" in arms:  # tokens the context itself adds, net of the fixed per-call overhead
        fixed = report["arms"]["none"]["prompt_tokens_mean"]
        for arm in arms:
            report["arms"][arm]["context_tokens_mean"] = report["arms"][arm]["prompt_tokens_mean"] - fixed
    base = "full"
    if base in arms:
        b = report["arms"][base]
        for arm in arms:
            if arm in (base, "none"):
                continue
            a = report["arms"][arm]
            a["vs_full"] = {
                "cost_ratio": round(a["cost_usd_per_1000_questions"] / b["cost_usd_per_1000_questions"], 3),
                "median_time_ratio": round(a["api_ms_median"] / b["api_ms_median"], 3),
            }
            qids = list(results[base])
            wa, wb, p = mcnemar_exact(
                [results[arm][q]["correct"] for q in qids], [results[base][q]["correct"] for q in qids]
            )
            report["mcnemar"][f"{arm} vs full"] = {f"{arm} only": wa, "full only": wb, "p": round(p, 4)}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
