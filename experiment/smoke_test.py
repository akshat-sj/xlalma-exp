"""Smoke test: load X-ALMA's base + one LoRA adapter, generate one sentence.

Verifies the environment (HF download, transformers/peft versions, chat template,
VRAM) before running the full inference harness.
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "haoranxu/X-ALMA-13B-Pretrain"
GROUP = "haoranxu/X-ALMA-13B-Group2"  # Romance: ca, ro, gl, it, pt, es

print(f"Loading tokenizer from {GROUP} ...", flush=True)
tok = AutoTokenizer.from_pretrained(GROUP, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

print(f"Loading base {BASE} in fp16 onto cuda ...", flush=True)
base = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
)

print(f"Attaching adapter {GROUP} as 'group2' ...", flush=True)
model = PeftModel.from_pretrained(base, GROUP, adapter_name="group2")
model.eval()

prompt = "Translate this from English into Spanish:\nEnglish: I love machine translation.\nSpanish:"
chat = [{"role": "user", "content": prompt}]
text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
print("\n=== PROMPT ===\n", text, flush=True)

inputs = tok(text, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(
        **inputs, num_beams=5, max_new_tokens=64, do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
gen = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print("\n=== GENERATED ===\n", gen, flush=True)
print("\nSmoke test passed.")
