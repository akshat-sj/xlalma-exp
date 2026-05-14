"""Base-model-only control: X-ALMA's base (haoranxu/X-ALMA-13B-Pretrain) with no
LoRA adapter attached, running the same translation prompts. Tests whether the
wrong-language failure observed under single-module cross-group prompting is
induced by the adapter or already present in the base.

Hypotheses are written, one per line, to results/base_only__<src>-<tgt>.txt.
"""
import argparse
import os
import re
import sys
from pathlib import Path
from typing import List

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from pairs import LANG_NAME  # noqa: E402

BASE = "haoranxu/X-ALMA-13B-Pretrain"
TOKENIZER_FROM = "haoranxu/X-ALMA-13B-Group2"  # any group's tokenizer works — shared vocab
FLORES_REPO = "haoranxu/FLORES-200"

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("XALMA_RESULTS_DIR", REPO_ROOT / "results"))
REFS_DIR = RESULTS_DIR / "refs"

GEN_KWARGS = dict(num_beams=5, max_new_tokens=256, do_sample=False)


def _flores_get(lang: str):
    if lang == "en":
        ds = load_dataset(FLORES_REPO, "en-es", split="test")
        return [ex["en-es"]["en"] for ex in ds]
    ds = load_dataset(FLORES_REPO, f"en-{lang}", split="test")
    col = f"en-{lang}"
    return [ex[col][lang] for ex in ds]


def load_flores(src_lang, tgt_lang, n):
    src_sents = _flores_get(src_lang)
    tgt_sents = _flores_get(tgt_lang)
    n = min(n, len(src_sents))
    return list(zip(src_sents[:n], tgt_sents[:n]))


def build_prompt(tok, src_lang, tgt_lang, src_text):
    """X-ALMA chat-style prompt template (matches translate.py)."""
    prompt = (
        f"Translate this from {LANG_NAME[src_lang]} into {LANG_NAME[tgt_lang]}:\n"
        f"{LANG_NAME[src_lang]}: {src_text}\n"
        f"{LANG_NAME[tgt_lang]}:"
    )
    chat = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def clean_output(text, tgt_lang):
    marker = f"{LANG_NAME[tgt_lang]}:"
    if marker in text:
        text = text.rsplit(marker, 1)[-1]
    text = re.sub(r"</?s>|\[/?INST\]", "", text)
    text = text.split("\n", 1)[0]
    return text.strip()


@torch.no_grad()
def translate_batch(model, tok, src_lang, tgt_lang, sources, batch_size=2):
    outputs = []
    for i in range(0, len(sources), batch_size):
        batch = sources[i:i + batch_size]
        prompts = [build_prompt(tok, src_lang, tgt_lang, s) for s in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        gen = model.generate(**enc, pad_token_id=tok.pad_token_id, **GEN_KWARGS)
        for ids in gen:
            new_ids = ids[enc.input_ids.shape[1]:]
            text = tok.decode(new_ids, skip_special_tokens=True)
            outputs.append(clean_output(text, tgt_lang))
        del enc, gen
        torch.cuda.empty_cache()
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--directions", nargs="+", default=["hi-ja", "ja-hi"],
                    help="src-tgt direction strings")
    args = ap.parse_args()

    directions = [tuple(d.split("-")) for d in args.directions]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REFS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from {TOKENIZER_FROM} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_FROM, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"Loading base {BASE} in fp16 (NO LoRA adapter) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
    )
    model.eval()
    print("Base loaded.", flush=True)

    for src_lang, tgt_lang in directions:
        out_path = RESULTS_DIR / f"base_only__{src_lang}-{tgt_lang}.txt"
        if out_path.exists() and len(out_path.read_text().splitlines()) >= args.n_samples:
            print(f"[skip] {out_path.name} already has {args.n_samples} lines", flush=True)
            continue

        data = load_flores(src_lang, tgt_lang, args.n_samples)
        sources, refs = zip(*data)

        src_path = REFS_DIR / f"{src_lang}-{tgt_lang}.src.{src_lang}"
        ref_path = REFS_DIR / f"{src_lang}-{tgt_lang}.ref.{tgt_lang}"
        if not src_path.exists():
            src_path.write_text("\n".join(sources) + "\n", encoding="utf-8")
        if not ref_path.exists():
            ref_path.write_text("\n".join(refs) + "\n", encoding="utf-8")

        print(f"Translating {src_lang}->{tgt_lang} (base-only, n={args.n_samples}) ...", flush=True)
        hyps = translate_batch(model, tok, src_lang, tgt_lang, list(sources), args.batch_size)
        out_path.write_text("\n".join(hyps) + "\n", encoding="utf-8")
        print(f"[done] {out_path.name} ({len(hyps)} lines, first hyp: {hyps[0][:100]!r})", flush=True)


if __name__ == "__main__":
    main()
