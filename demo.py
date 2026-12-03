"""Offline demo: type a farmer question, get JSON back.

Run:  python demo.py --adapter outputs/adapter
(After the first download, set HF_HUB_OFFLINE=1 to prove it works with no internet.)
"""
import argparse
import json
import sys
sys.path.insert(0, "src")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from predict import parse_json
from prompts import short_prompt

HELP = "Need human help? Call the Kisan Call Centre (toll-free 1800-180-1551) or visit your nearest KVK."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--adapter", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(args.model), args.adapter).eval()
    print("Type a farmer question (empty line to quit).")
    while True:
        q = input("\n> ").strip()
        if not q:
            break
        enc = tok(short_prompt(q), return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_json(raw)
        print(json.dumps(parsed, ensure_ascii=False) if parsed else f"(could not read model output: {raw!r})")
        print(HELP)


if __name__ == "__main__":
    main()
