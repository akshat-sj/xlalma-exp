"""Score hypotheses with sacreBLEU and COMET-22. XCOMET-XL optional (HF-gated).

Reads:
  results/<method>__<src>-<tgt>.txt   hypotheses
  results/refs/<src>-<tgt>.src.<src>  sources
  results/refs/<src>-<tgt>.ref.<tgt>  references

Writes:
  results/scores.json   keyed by "<method>|<src>-<tgt>"
"""
import argparse
import json
import os
from pathlib import Path

import sacrebleu

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("XALMA_RESULTS_DIR", REPO_ROOT / "results"))
REFS_DIR = RESULTS_DIR / "refs"
SCORES_PATH = RESULTS_DIR / "scores.json"

COMET_22 = "Unbabel/wmt22-comet-da"
XCOMET_XL = "Unbabel/XCOMET-XL"


def parse_filename(name: str):
    """method__src-tgt.txt -> (method, src, tgt) or None"""
    if not name.endswith(".txt"):
        return None
    stem = name[:-4]
    if "__" not in stem:
        return None
    method, pair = stem.split("__", 1)
    if "-" not in pair:
        return None
    src, tgt = pair.split("-", 1)
    return method, src, tgt


def load_existing_scores():
    if SCORES_PATH.exists():
        return json.loads(SCORES_PATH.read_text())
    return {}


def save_scores(scores):
    SCORES_PATH.write_text(json.dumps(scores, indent=2, ensure_ascii=False))


def bleu_score(hyps, refs, tgt_lang):
    tok = "zh" if tgt_lang == "zh" else ("ja-mecab" if tgt_lang == "ja" else "13a")
    try:
        return sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score
    except Exception as e:
        print(f"  BLEU failed ({e}); falling back to 13a")
        return sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a").score


def run_comet(model_id, all_data):
    """all_data: list of dicts [{src, mt, ref}, ...]. Returns list of segment-level scores.

    XCOMET-XL/XXL are HF-gated. If unavailable, prints a hint and returns None.
    """
    from comet import download_model, load_from_checkpoint
    try:
        path = download_model(model_id)
    except KeyError:
        print(f"  [skip] {model_id} is not accessible. "
              f"For XCOMET models: request access at huggingface.co/{model_id} "
              f"and set HF_TOKEN env var.")
        return None
    model = load_from_checkpoint(path)
    out = model.predict(all_data, batch_size=32, gpus=1, progress_bar=True)
    return out.scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", default=["bleu", "comet22"],
                    choices=["bleu", "comet22", "xcomet"])
    ap.add_argument("--methods", nargs="+", default=None,
                    help="If set, score only these methods")
    args = ap.parse_args()

    scores = load_existing_scores()

    # Discover all (method, src, tgt) we have hypotheses for
    runs = []
    for path in sorted(RESULTS_DIR.glob("*__*.txt")):
        parsed = parse_filename(path.name)
        if parsed is None:
            continue
        method, src, tgt = parsed
        if args.methods and method not in args.methods:
            continue
        runs.append((method, src, tgt, path))

    print(f"Found {len(runs)} hypothesis files.")

    # BLEU is per-direction; do it inline
    if "bleu" in args.metrics:
        print("\n=== BLEU ===")
        for method, src, tgt, hyp_path in runs:
            hyps = hyp_path.read_text().splitlines()
            ref_path = REFS_DIR / f"{src}-{tgt}.ref.{tgt}"
            if not ref_path.exists():
                print(f"  skip {hyp_path.name}: no refs")
                continue
            refs = ref_path.read_text().splitlines()
            n = min(len(hyps), len(refs))
            score = bleu_score(hyps[:n], refs[:n], tgt)
            key = f"{method}|{src}-{tgt}"
            scores.setdefault(key, {})["bleu"] = round(score, 2)
            scores[key]["n"] = n
            print(f"  {key}: BLEU={score:.2f} (n={n})")
        save_scores(scores)

    # COMET-22 and XCOMET: batch across all runs to amortize model load
    for metric in ("comet22", "xcomet"):
        if metric not in args.metrics:
            continue
        model_id = COMET_22 if metric == "comet22" else XCOMET_XL
        print(f"\n=== {metric.upper()}: {model_id} ===")

        flat_data = []
        index = []  # (key, start, end) into flat_data
        for method, src, tgt, hyp_path in runs:
            hyps = hyp_path.read_text().splitlines()
            src_path = REFS_DIR / f"{src}-{tgt}.src.{src}"
            ref_path = REFS_DIR / f"{src}-{tgt}.ref.{tgt}"
            if not src_path.exists() or not ref_path.exists():
                continue
            srcs = src_path.read_text().splitlines()
            refs = ref_path.read_text().splitlines()
            n = min(len(hyps), len(srcs), len(refs))
            start = len(flat_data)
            for s, h, r in zip(srcs[:n], hyps[:n], refs[:n]):
                flat_data.append({"src": s, "mt": h, "ref": r})
            index.append((f"{method}|{src}-{tgt}", start, len(flat_data)))

        if not flat_data:
            print("  (nothing to score)")
            continue

        seg_scores = run_comet(model_id, flat_data)
        if seg_scores is None:
            continue
        for key, start, end in index:
            sys_score = sum(seg_scores[start:end]) / max(1, end - start)
            scores.setdefault(key, {})[metric] = round(sys_score * 100, 2)
            print(f"  {key}: {metric}={sys_score*100:.2f}")
        save_scores(scores)


if __name__ == "__main__":
    main()
