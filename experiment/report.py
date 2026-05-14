"""Turn scores.json into markdown comparison tables.

Produces:
  results/table_main.md             aggregate (method × pair-type) with deltas vs pivot
  results/table_per_dir_<metric>.md per-direction × method table for each metric

Pair-type = {same_group, cross_group} per pairs.is_same_group().
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent))
from pairs import LANG2GROUP, is_same_group  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("XALMA_RESULTS_DIR", REPO_ROOT / "results"))
SCORES_PATH = RESULTS_DIR / "scores.json"
METHODS = ["pivot", "single_src", "single_tgt", "composed_linear", "composed_ties"]
METRICS = ["comet22", "xcomet", "bleu"]


def load_scores():
    if not SCORES_PATH.exists():
        print(f"No scores at {SCORES_PATH}. Run score.py first.")
        sys.exit(1)
    raw = json.loads(SCORES_PATH.read_text())
    # raw[key="method|src-tgt"] = {comet22: ..., bleu: ..., n: ...}
    out = defaultdict(dict)
    for key, vals in raw.items():
        method, pair = key.split("|", 1)
        src, tgt = pair.split("-", 1)
        out[(src, tgt)][method] = vals
    return out


def fmt(x):
    if x is None:
        return "  -  "
    return f"{x:5.2f}"


def per_dir_table(scores, metric):
    rows = ["# Per-direction scores: " + metric.upper(), ""]
    header = ["direction", "type", "group"] + METHODS + ["best - pivot"]
    rows.append("| " + " | ".join(header) + " |")
    rows.append("| " + " | ".join(["---"] * len(header)) + " |")

    for (src, tgt) in sorted(scores):
        d = scores[(src, tgt)]
        same = is_same_group(src, tgt)
        type_s = "same" if same else "cross"
        grp = f"G{LANG2GROUP[src]}{'==' if same else '→'}G{LANG2GROUP[tgt]}"

        vals = [d.get(m, {}).get(metric) for m in METHODS]
        pivot_v = d.get("pivot", {}).get(metric)
        best = max([v for v in vals if v is not None], default=None)
        delta = (best - pivot_v) if (best is not None and pivot_v is not None) else None

        rows.append("| " + " | ".join(
            [f"{src}→{tgt}", type_s, grp] + [fmt(v) for v in vals] + [fmt(delta)]
        ) + " |")
    return "\n".join(rows)


def aggregate_by_type(scores, metric):
    """Mean per (pair-type, method) across all directions of that type."""
    buckets = defaultdict(list)  # (type, method) -> [scores]
    for (src, tgt), d in scores.items():
        type_s = "same_group" if is_same_group(src, tgt) else "cross_group"
        for method in METHODS:
            v = d.get(method, {}).get(metric)
            if v is not None:
                buckets[(type_s, method)].append(v)
    return {k: mean(v) for k, v in buckets.items() if v}


def main_table(scores):
    rows = ["# Main results: mean score by (method × pair-type)", ""]
    rows.append("Cell = average over all directions of that pair-type. "
                "Δ rows are vs pivot baseline for that pair-type.\n")

    for metric in METRICS:
        agg = aggregate_by_type(scores, metric)
        if not agg:
            continue
        rows.append(f"\n## {metric.upper()}\n")
        header = ["method"] + ["same_group", "cross_group", "all"]
        rows.append("| " + " | ".join(header) + " |")
        rows.append("| " + " | ".join(["---"] * len(header)) + " |")

        # collect pivot values for delta calc
        pivot_same = agg.get(("same_group", "pivot"))
        pivot_cross = agg.get(("cross_group", "pivot"))

        for method in METHODS:
            same = agg.get(("same_group", method))
            cross = agg.get(("cross_group", method))
            all_vals = []
            if same is not None: all_vals.append(same)
            if cross is not None: all_vals.append(cross)
            allmean = mean(all_vals) if all_vals else None
            rows.append("| " + " | ".join([
                method, fmt(same), fmt(cross), fmt(allmean)
            ]) + " |")

        # delta-vs-pivot row
        rows.append("|" + " | ".join([" "] * (len(header)+1)) + "|")
        for method in METHODS:
            if method == "pivot":
                continue
            same = agg.get(("same_group", method))
            cross = agg.get(("cross_group", method))
            d_same = (same - pivot_same) if (same and pivot_same) else None
            d_cross = (cross - pivot_cross) if (cross and pivot_cross) else None
            rows.append("| " + " | ".join([
                f"Δ {method}-pivot", fmt(d_same), fmt(d_cross), "  -  "
            ]) + " |")

    return "\n".join(rows)


if __name__ == "__main__":
    scores = load_scores()
    print(f"Loaded scores for {len(scores)} directions.\n")

    out_main = main_table(scores)
    (RESULTS_DIR / "table_main.md").write_text(out_main)
    print(out_main)
    print()

    for metric in METRICS:
        t = per_dir_table(scores, metric)
        (RESULTS_DIR / f"table_per_dir_{metric}.md").write_text(t)
    print(f"\nWrote per-direction tables to {RESULTS_DIR}/table_per_dir_*.md")
