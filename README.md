# sentiment-finetune-distilbert

Fine-tune **DistilBERT** (`distilbert-base-uncased`) for SST-2 movie-review
sentiment with a manual PyTorch training loop, and compare it honestly against
a TF-IDF baseline and the untrained classification head. The fine-tuned model
is exported in **safetensors** format — open it in
[tensv](https://github.com/mranuplaal/tensv) to inspect every tensor.

## Results (actual CPU run, seed 42)

3,000 train / 500 val / 372 test examples (disjoint slices; the GLUE SST-2
*test* split is unlabeled, so val/test come from the labeled validation split),
1 epoch, lr 2e-5, batch 32, max_len 64, 94 optimizer steps.

| Model | Test accuracy | Test F1 (macro) |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.729 | 0.719 |
| DistilBERT, pretrained head (untrained) | 0.417 | 0.355 |
| **DistilBERT fine-tuned** | **0.815** | **0.812** |

Fine-tuned validation accuracy: 0.858. Full numbers: `results/demo_run_results.json`;
per-step loss: `results/demo_run_training_log.csv`.

Sanity check with the trained checkpoint:

```
'I loved this movie, it was fantastic' -> positive (0.971)
'Terrible film, I hated every minute'  -> negative (0.903)
```

## Run

```bash
pip install -r requirements.txt
python src/train_sentiment.py                 # full demo run above (CPU, a few minutes)
python src/predict.py --model outputs/demo_run/model "great movie" "awful movie"
python -m pytest tests -q
```

Faster smoke run (defaults are the demo config; scale with
`--max-train 500 --max-val 100 --batch-size 32`).

## Notes

- The model weights are **not committed** (`outputs/` is git-ignored, ~260 MB);
  retrain with the command above (~minutes on CPU) to regenerate
  `outputs/demo_run/model/model.safetensors`, or push that folder to your own
  Hugging Face Hub repo with `huggingface-cli upload`.
- Manual loop on purpose: tokenization → `Dataset`/`DataLoader` → AdamW →
  evaluate, so every step is inspectable. A `sentencepiece` dependency is listed
  because some checkpoints ship slow tokenizers that transformers v5 converts.
- Training only the new classification head at first (missing-head warning at
  load) is expected for `distilbert-base-uncased`; the encoder is fully fine-tuned.

Dataset: GLUE SST-2 via Hugging Face `datasets` (`nyu-mll/glue`, config `sst2`).

License: MIT
