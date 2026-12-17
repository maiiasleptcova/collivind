"""Compare cross-encoders on locomo_bench.py per-question logs (ids only, no model calls).

    uv run python benchmarks/rerank_compare.py BASE.jsonl OTHER.jsonl [OTHER2.jsonl ...]
    uv run python benchmarks/rerank_compare.py --coding LOG.jsonl [LOG2.jsonl ...]   # coding_recall.py --out logs

Per file: non-adversarial strict hit@5 / hit@10, the share of questions on the
no-confident-match path (best returned rerank score < 0.5, i.e. logit < 0, so
dense order was served) and mean memories returned. Each OTHER is paired with
BASE on (sample_id, qa_index) and tested with exact two-sided McNemar.
"""

import json
import sys
from pathlib import Path

from locomo_summary_qa import mcnemar_exact

ADVERSARIAL = 5


def load(path: str) -> dict:
    rows = (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    return {(r["sample_id"], r["qa_index"]): r for r in rows if r["category"] != ADVERSARIAL}


def describe(rows: dict) -> dict:
    n = len(rows)
    tops = [r.get("top_rerank") for r in rows.values()]
    return {
        "n": n,
        "strict_hit@5": round(100 * sum(r["strict_hit@5"] for r in rows.values()) / n, 1),
        "strict_hit@10": round(100 * sum(r["strict_hit@10"] for r in rows.values()) / n, 1),
        "no_confident_match_pct": round(100 * sum(t is not None and t < 0.5 for t in tops) / n, 1),
        "mean_returned": round(sum(r["returned"] for r in rows.values()) / n, 2),
    }


def paired(base: dict, other: dict, k: int) -> dict:
    keys = sorted(base)
    if set(keys) != set(other):
        raise SystemExit("question sets differ: the runs are not paired")
    b = [bool(base[q][f"strict_hit@{k}"]) for q in keys]
    o = [bool(other[q][f"strict_hit@{k}"]) for q in keys]
    base_only, other_only, p = mcnemar_exact(b, o)
    return {
        "delta_pts": round(100 * (sum(o) - sum(b)) / len(keys), 1),
        "base_only": base_only,
        "other_only": other_only,
        "p": round(p, 4),
    }


def coding(path: str) -> dict:
    """coding_recall.py --out log (top 20 at the floor): rank-sensitive hits, fallback path, empties.

    A prompt is empty at threshold t when no logged memory scores >= t: t = 0.00002 is
    recall_min_score's default, 0.001 the recall_fallback_min_score measured in 0.23
    (the floor applies only on the fallback path, which nearly every unrelated prompt takes).
    """
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rel = [r for r in rows if r["n_gold"]]
    unrel = [r for r in rows if not r["n_gold"]]

    def top(r):
        return max((x["p"] for x in r["ranked"]), default=0.0)

    def gold_in(r, k):
        return any(x["gold"] for x in r["ranked"][:k])

    def kept_at_floor(r):
        return any(x["gold"] and (top(r) >= 0.5 or x["p"] >= 0.001) for x in r["ranked"])

    return {
        "relevant": len(rel),
        "relevant_gold_top5": sum(gold_in(r, 5) for r in rel),
        "relevant_gold_top20": sum(gold_in(r, 20) for r in rel),
        "relevant_on_fallback_path": sum(top(r) < 0.5 for r in rel),
        "relevant_kept_with_floor_0.001": sum(kept_at_floor(r) for r in rel),
        "unrelated": len(unrel),
        "unrelated_on_fallback_path": sum(top(r) < 0.5 for r in unrel),
        "unrelated_empty_at_0.00002": sum(top(r) < 0.00002 for r in unrel),
        "unrelated_empty_at_0.001": sum(top(r) < 0.001 for r in unrel),
    }


def main() -> None:
    if sys.argv[1] == "--coding":
        print(json.dumps({p: coding(p) for p in sys.argv[2:]}, indent=1))
        return
    base_path, *others = sys.argv[1:]
    base = load(base_path)
    report = {base_path: describe(base)}
    for path in others:
        other = load(path)
        report[path] = {**describe(other), "vs_base@5": paired(base, other, 5), "vs_base@10": paired(base, other, 10)}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
