"""Regenerate the CPU FP32 reference with torch 2.8.0 and transformers 4.53.3."""
import json
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

snapshot = sys.argv[1]
torch.set_num_threads(2)
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    snapshot, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
).eval()
cases = []
for prompt in ["The capital of France is", "Once upon a time,", "Water freezes at", "Copyright © 2022"]:
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=8, pad_token_id=0)
    length = inputs.input_ids.size(1)
    cases.append(dict(prompt=prompt, inputs=ids[0,:length].tolist(), outputs=ids[0,length:].tolist()))
print(json.dumps(cases, indent=2))
