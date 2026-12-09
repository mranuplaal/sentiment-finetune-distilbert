import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_sentiment import SentimentDataset, compute_metrics, tfidf_baseline


class FakeTokenizer:
    """Trivial whitespace tokenizer: keeps tests offline and download-free."""

    vocab = {"good": 1, "great": 2, "bad": 3, "awful": 4, "movie": 5, "film": 6}

    def __call__(self, texts, truncation=True, padding="max_length", max_length=8, return_tensors="pt"):
        import torch

        rows = [[self.vocab.get(tok, 0) for tok in text.lower().split()] for text in texts]
        rows = [r[:max_length] + [0] * max(0, max_length - len(r)) for r in rows]
        ids = torch.tensor(rows, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


def test_dataset_shapes_and_labels():
    ds = SentimentDataset(["good movie", "bad film"], [1, 0], FakeTokenizer(), max_len=4)
    assert len(ds) == 2
    item = ds[0]
    assert item["input_ids"].shape == (4,)
    assert int(item["labels"]) == 1


def test_metrics_and_baseline_on_toy_data():
    m = compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert 0.0 <= m["accuracy"] <= 1.0 and 0.0 <= m["f1_macro"] <= 1.0
    train_x = ["good great movie", "bad awful film"] * 5
    train_y = [1, 0] * 5
    out = tfidf_baseline(train_x, train_y, ["good movie"], [1])
    assert out["accuracy"] == 1.0
