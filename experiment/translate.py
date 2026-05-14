"""X-ALMA non-English-centric translation harness.

Methods:
  pivot           xx -> en (src-group adapter) -> yy (tgt-group adapter), 2 passes.
  single_src      load only src-group adapter, prompt xx -> yy directly.
  single_tgt      load only tgt-group adapter, prompt xx -> yy directly.
  composed_linear add_weighted_adapter([src, tgt], [0.5, 0.5], combination_type="svd").
  composed_ties   add_weighted_adapter([src, tgt], [0.5, 0.5], combination_type="ties_svd").

Hypotheses are written, one per line, to results/<method>__<src>-<tgt>.txt.
"""
import argparse
import gc
import os
import re
from pathlib import Path
from typing import List

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from pairs import LANG2GROUP, LANG_NAME, all_directions

BASE = "haoranxu/X-ALMA-13B-Pretrain"
ADAPTER_REPO = "haoranxu/X-ALMA-13B-Group{}"
FLORES_REPO = "haoranxu/FLORES-200"

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("XALMA_RESULTS_DIR", REPO_ROOT / "results"))
REFS_DIR = RESULTS_DIR / "refs"

GEN_KWARGS = dict(num_beams=5, max_new_tokens=256, do_sample=False)


def adapter_name(group_id: int) -> str:
    return f"group{group_id}"


def build_prompt(tok, src_lang: str, tgt_lang: str, src_text: str) -> str:
    """X-ALMA chat-style prompt template."""
    prompt = (
        f"Translate this from {LANG_NAME[src_lang]} into {LANG_NAME[tgt_lang]}:\n"
        f"{LANG_NAME[src_lang]}: {src_text}\n"
        f"{LANG_NAME[tgt_lang]}:"
    )
    chat = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def clean_output(text: str, tgt_lang: str) -> str:
    """Strip chat-template markup and isolate the model's first-line answer."""
    marker = f"{LANG_NAME[tgt_lang]}:"
    if marker in text:
        text = text.rsplit(marker, 1)[-1]
    text = re.sub(r"</?s>|\[/?INST\]", "", text)
    text = text.split("\n", 1)[0]
    return text.strip()


def load_model_with_one_adapter(initial_group: int):
    """Load base + a single initial group adapter (required to wrap as PeftModel).
    Further adapters are loaded lazily via ensure_loaded_groups()."""
    print(f"Loading tokenizer from {ADAPTER_REPO.format(initial_group)} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(ADAPTER_REPO.format(initial_group), padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"Loading base {BASE} in fp16 ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
    )

    print(f"Attaching initial adapter {adapter_name(initial_group)} ...", flush=True)
    model = PeftModel.from_pretrained(
        base, ADAPTER_REPO.format(initial_group), adapter_name=adapter_name(initial_group)
    )
    model.eval()
    return tok, model


def _free_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def ensure_loaded_groups(model, needed: set):
    """Make sure exactly the group adapters in `needed` (set of ints) are loaded.
    Evict any other group adapters first to keep VRAM bounded. Any previously built
    composed adapters are also dropped — they get rebuilt per direction."""
    needed_names = {adapter_name(g) for g in needed}
    current = set(model.peft_config.keys())

    for n in list(current):
        if not n.startswith("group"):
            model.delete_adapter(n)
            current.discard(n)

    for n in list(current):
        if n.startswith("group") and n not in needed_names:
            model.delete_adapter(n)
            current.discard(n)

    _free_cuda()

    for g in sorted(needed):
        nm = adapter_name(g)
        if nm not in model.peft_config:
            print(f"  loading adapter {nm} ...", flush=True)
            model.load_adapter(ADAPTER_REPO.format(g), adapter_name=nm)
    _free_cuda()


def drop_source_groups_keep_composed(model, composed_name: str):
    """After add_weighted_adapter the two source group adapters are no longer
    needed for inference — drop them to free VRAM."""
    for n in list(model.peft_config.keys()):
        if n.startswith("group") and n != composed_name:
            model.delete_adapter(n)
    _free_cuda()


def groups_needed_for_directions(directions):
    groups = set()
    for src, tgt in directions:
        groups.add(LANG2GROUP[src])
        groups.add(LANG2GROUP[tgt])
    return groups


def ensure_composed_adapter(model, src_group: int, tgt_group: int, method: str) -> str:
    """Build the composed adapter if it does not exist; return its name.

    PEFT 0.13.0 distinguishes per-matrix and delta-space composition. The
    per-matrix combination types ('linear', 'ties') operate on lora_A and
    lora_B separately and introduce cross-product noise terms `B_i @ A_j` for
    i != j that don't correspond to any clean task-arithmetic interpretation.
    The SVD variants operate on the delta tensors directly:

      composed_linear -> 'svd'      : Σ w_i · ΔW_i in delta space, SVD-truncated
                                       back to rank r (memory equivalent to a
                                       single adapter; mathematically equivalent
                                       to 'cat' aside from the rank cap).
      composed_ties   -> 'ties_svd' : TIES sparsify + sign election + averaging
                                       in delta space.
    """
    if method == "composed_linear":
        name = f"svd_g{src_group}_g{tgt_group}"
        kwargs = dict(combination_type="svd")
    elif method == "composed_ties":
        name = f"tiessvd_g{src_group}_g{tgt_group}"
        kwargs = dict(combination_type="ties_svd", density=0.5)
    else:
        raise ValueError(method)
    if name in model.peft_config:
        return name
    model.add_weighted_adapter(
        adapters=[adapter_name(src_group), adapter_name(tgt_group)],
        weights=[0.5, 0.5],
        adapter_name=name,
        **kwargs,
    )
    return name


@torch.no_grad()
def translate_batch(model, tok, src_lang: str, tgt_lang: str, sources: List[str], batch_size: int = 4) -> List[str]:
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


def _flores_get(lang: str):
    """Return all FLORES-200 devtest sentences for `lang`, row-aligned across
    languages. `haoranxu/FLORES-200` only ships English-centric configs, so
    non-English pairs are built by joining `en-X` configs on row index (FLORES
    is multi-way parallel)."""
    if lang == "en":
        ds = load_dataset(FLORES_REPO, "en-es", split="test")
        return [ex["en-es"]["en"] for ex in ds]
    ds = load_dataset(FLORES_REPO, f"en-{lang}", split="test")
    col = f"en-{lang}"
    return [ex[col][lang] for ex in ds]


def load_flores(src_lang: str, tgt_lang: str, n: int):
    src_sents = _flores_get(src_lang)
    tgt_sents = _flores_get(tgt_lang)
    assert len(src_sents) == len(tgt_sents)
    n = min(n, len(src_sents))
    return list(zip(src_sents[:n], tgt_sents[:n]))


def run_method(method: str, model, tok, directions, n_samples: int, batch_size: int):
    print(f"\n========= METHOD: {method} =========", flush=True)
    for src_lang, tgt_lang in directions:
        out_path = RESULTS_DIR / f"{method}__{src_lang}-{tgt_lang}.txt"
        if out_path.exists() and len(out_path.read_text().splitlines()) >= n_samples:
            print(f"[skip] {out_path.name} already has {n_samples} lines", flush=True)
            continue

        data = load_flores(src_lang, tgt_lang, n_samples)
        sources, refs = zip(*data)

        REFS_DIR.mkdir(parents=True, exist_ok=True)
        src_path = REFS_DIR / f"{src_lang}-{tgt_lang}.src.{src_lang}"
        ref_path = REFS_DIR / f"{src_lang}-{tgt_lang}.ref.{tgt_lang}"
        if not src_path.exists():
            src_path.write_text("\n".join(sources) + "\n", encoding="utf-8")
        if not ref_path.exists():
            ref_path.write_text("\n".join(refs) + "\n", encoding="utf-8")

        src_group = LANG2GROUP[src_lang]
        tgt_group = LANG2GROUP[tgt_lang]

        if method == "pivot":
            # Two phases, each with only ONE adapter loaded — required to fit
            # base (26 GB) + adapter (4 GB) + KV cache (~8 GB) in 40 GB.
            ensure_loaded_groups(model, {src_group})
            model.set_adapter(adapter_name(src_group))
            mids = translate_batch(model, tok, src_lang, "en", list(sources), batch_size)
            ensure_loaded_groups(model, {tgt_group})
            model.set_adapter(adapter_name(tgt_group))
            hyps = translate_batch(model, tok, "en", tgt_lang, mids, batch_size)
        elif method == "single_src":
            ensure_loaded_groups(model, {src_group})
            model.set_adapter(adapter_name(src_group))
            hyps = translate_batch(model, tok, src_lang, tgt_lang, list(sources), batch_size)
        elif method == "single_tgt":
            ensure_loaded_groups(model, {tgt_group})
            model.set_adapter(adapter_name(tgt_group))
            hyps = translate_batch(model, tok, src_lang, tgt_lang, list(sources), batch_size)
        elif method in ("composed_linear", "composed_ties"):
            if src_group == tgt_group:
                # Degenerate same-group: composing a group with itself is the group.
                ensure_loaded_groups(model, {src_group})
                model.set_adapter(adapter_name(src_group))
            else:
                ensure_loaded_groups(model, {src_group, tgt_group})
                name = ensure_composed_adapter(model, src_group, tgt_group, method)
                # Free the two source adapters now that the merged one is built —
                # keeps VRAM at base (26) + composed (4) + KV cache (~8) = ~38 GB.
                drop_source_groups_keep_composed(model, composed_name=name)
                model.set_adapter(name)
            hyps = translate_batch(model, tok, src_lang, tgt_lang, list(sources), batch_size)
        else:
            raise ValueError(method)

        out_path.write_text("\n".join(hyps) + "\n", encoding="utf-8")
        print(f"[done] {out_path.name}  ({len(hyps)} lines, first hyp: {hyps[0][:80]!r})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=100, help="FLORES devtest sentences per direction")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--methods", nargs="+",
                    default=["pivot", "single_src", "single_tgt", "composed_linear", "composed_ties"])
    ap.add_argument("--pairs", choices=["all", "pilot_same", "pilot_cross", "pilot", "more_same"],
                    default="pilot_same",
                    help="'pilot_same'=es↔pt (1 adapter, no memory pressure). "
                         "'pilot_cross'=hi↔ja (2 adapters, exercises swap+merge). "
                         "'pilot'=both. 'more_same'=5 additional same-group pairs. "
                         "'all'=full pair set from pairs.py.")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.pairs == "pilot_same":
        directions = [("es", "pt"), ("pt", "es")]
    elif args.pairs == "pilot_cross":
        directions = [("hi", "ja"), ("ja", "hi")]
    elif args.pairs == "pilot":
        directions = [("es", "pt"), ("pt", "es"), ("hi", "ja"), ("ja", "hi")]
    elif args.pairs == "more_same":
        directions = [
            ("da", "sv"), ("sv", "da"),
            ("de", "nl"), ("nl", "de"),
            ("hi", "mr"), ("mr", "hi"),
            ("ja", "ko"), ("ko", "ja"),
            ("ru", "uk"), ("uk", "ru"),
        ]
    else:
        directions = list(all_directions())

    needed_groups = groups_needed_for_directions(directions)
    print(f"Directions: {directions}", flush=True)
    print(f"Methods: {args.methods}", flush=True)
    print(f"Adapter groups needed: {sorted(needed_groups)}", flush=True)
    print(f"n_samples = {args.n_samples}, batch_size = {args.batch_size}", flush=True)

    initial_group = min(needed_groups)
    tok, model = load_model_with_one_adapter(initial_group)

    for method in args.methods:
        run_method(method, model, tok, directions, args.n_samples, args.batch_size)
        _free_cuda()


if __name__ == "__main__":
    main()
