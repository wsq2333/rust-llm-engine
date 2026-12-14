"""Generate compact FP32 reference cases with torch 2.8.0 and transformers 4.53.3."""
import json
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
snapshot = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    snapshot, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
).eval()
sdpa = AutoModelForCausalLM.from_pretrained(
    snapshot, local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa"
).eval()
# Repeat token IDs to control exact positions, independently of BPE merges.
pattern = tokenizer.encode(
    "Every spring we take the train to a small town in France. "
    "The river flows under the old bridge. The capital of France is",
    add_special_tokens=False,
)
cases = []
max_delta = 0.0
with torch.inference_mode():
    for length in [1, 7, 8, 9, 63, 64, 65, 512, 1024, 2047]:
        ids = (pattern * (length // len(pattern) + 1))[:length]
        inputs = torch.tensor([ids])
        steps = []
        for _ in range(min(3, 2048 - length)):
            # Teacher-force an identical prefix through two independent FP32
            # attention implementations before comparing with Rust.
            logits = model(inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            scores, candidates = logits.topk(5)
            other = sdpa(inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            max_delta = max(max_delta, (scores - other[candidates]).abs().max().item())
            steps.append({"ids": candidates.tolist(), "scores": scores.tolist()})
            if candidates[0].item() == 0:
                break
            inputs = torch.cat([inputs, candidates[:1].view(1, 1)], dim=1)
        cases.append({"length": length, "steps": steps})
print(json.dumps({
    "pattern": pattern, "max_calibration_delta": max_delta,
    "atol": max(1e-4, 8 * max_delta), "rtol": 1e-5, "cases": cases,
}, allow_nan=False, indent=2))
