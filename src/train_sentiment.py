"""Fine-tune a transformer for SST-2 sentiment classification (PyTorch).

Manual training loop (no Trainer magic): tokenize -> DataLoader -> AdamW ->
evaluate. A TF-IDF + logistic-regression baseline is trained on the same
subsets so the fine-tuned result is compared against something honest.
Writes results.json, a per-step training log, and the fine-tuned model in
safetensors format (inspect it afterwards with the `tensv` explorer:
https://github.com/mranuplaal/tensv).

Examples:
  # Full-size run (DistilBERT, 1 epoch over a 3k subset -- CPU, several minutes)
  python src/train_sentiment.py

  # Fast smoke run (tiny BERT, 500 train examples)
  python src/train_sentiment.py --model prajjwal1/bert-tiny --max-train 500 --max-val 100 --max-test 200
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = {0: "negative", 1: "positive"}


def load_sst2():
    from datasets import load_dataset

    last_err = None
    for args in [("nyu-mll/glue", "sst2"), ("stanfordnlp/sst2", None)]:
        try:
            return load_dataset(args[0], args[1]) if args[1] else load_dataset(args[0])
        except Exception as exc:  # dataset hub layouts change over time
            last_err = exc
    raise RuntimeError(f"Could not load SST-2 from any known source: {last_err}")


def subset(split, n, seed=42):
    idx = list(range(len(split)))
    random.Random(seed).shuffle(idx)
    return [split[i] for i in idx[:n]]


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()} | {"labels": self.labels[i]}


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def tfidf_baseline(train_texts, train_labels, test_texts, test_labels):
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    clf = LogisticRegression(max_iter=1000)
    clf.fit(vec.fit_transform(train_texts), train_labels)
    pred = clf.predict(vec.transform(test_texts))
    return compute_metrics(test_labels, pred)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    yt, yp = [], []
    for batch in loader:
        labels = batch.pop("labels")
        out = model(**batch)
        yp.extend(out.logits.argmax(-1).tolist())
        yt.extend(labels.tolist())
    return compute_metrics(yt, yp)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--max-val", type=int, default=500)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--output-dir", default="outputs/demo_run")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_sst2()
    train_rows = subset(ds["train"], args.max_train, args.seed)
    # NOTE: the GLUE SST-2 *test* split is unlabeled (label == -1), so val and
    # test are taken as disjoint slices of the labeled validation split.
    val_idx = list(range(len(ds["validation"])))
    random.Random(args.seed).shuffle(val_idx)
    val_rows = [ds["validation"][i] for i in val_idx[: args.max_val]]
    test_rows = [ds["validation"][i] for i in val_idx[args.max_val : args.max_val + args.max_test]]
    pack = lambda rows: ([r["sentence"] for r in rows], [r["label"] for r in rows])
    tr_text, tr_y = pack(train_rows)
    va_text, va_y = pack(val_rows)
    te_text, te_y = pack(test_rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    train_ds = SentimentDataset(tr_text, tr_y, tokenizer, args.max_len)
    val_ds = SentimentDataset(va_text, va_y, tokenizer, args.max_len)
    test_ds = SentimentDataset(te_text, te_y, tokenizer, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    results = {
        "model": args.model,
        "device": str(device),
        "n_train": len(tr_y), "n_val": len(va_y), "n_test": len(te_y),
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "max_len": args.max_len,
        "tfidf_baseline_test": tfidf_baseline(tr_text, tr_y, te_text, te_y),
        "pretrained_head_test": evaluate_model(model, test_loader, device),
    }

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    log_rows = []
    step = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            log_rows.append({"step": step, "epoch": epoch + 1, "loss": round(float(out.loss.detach()), 6)})
            if step % 25 == 0:
                print(f"step {step} loss {float(out.loss):.4f}", flush=True)

    results["fine_tuned_val"] = evaluate_model(model, val_loader, device)
    results["fine_tuned_test"] = evaluate_model(model, test_loader, device)
    results["steps"] = step

    with open(out_dir / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "epoch", "loss"])
        w.writeheader()
        w.writerows(log_rows)

    model.save_pretrained(out_dir / "model", safe_serialization=True)  # safetensors
    tokenizer.save_pretrained(out_dir / "model")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved fine-tuned safetensors model to {out_dir / 'model'}")


if __name__ == "__main__":
    main()
