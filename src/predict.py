"""Run inference with a fine-tuned checkpoint (or any HF sequence-classification model)."""

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="outputs/demo_run/model", help="Local checkpoint or HF model id")
    ap.add_argument("texts", nargs="+", help="Sentence(s) to classify")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()
    enc = tok(args.texts, truncation=True, padding=True, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)
    for text, p in zip(args.texts, probs):
        label_idx = int(p.argmax())
        print(f"{text!r} -> {label_idx} (neg={float(p[0]):.3f} pos={float(p[1]):.3f})")


if __name__ == "__main__":
    main()
