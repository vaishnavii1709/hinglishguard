"""Fine-tune a multilingual guard (MuRIL or XLM-R) and run the training-data ablation.

Ablation: which language variants are needed in training?
  en_only   train on English only, test on all 4 variants (zero-shot transfer)
  en_hi     train on English + Hindi (Devanagari)
  all       train on all 4 variants
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import evaluate_frame

ABLATIONS = {
    "en_only": ["en"],
    "en_hi": ["en", "hi_deva"],
    "all": ["en", "hi_deva", "hi_roman", "hinglish"],
}

BASE_MODELS = {
    "MuRIL": "google/muril-base-cased",
    "XLM-R": "xlm-roberta-base",
}


def train_one(df: pd.DataFrame, base_id: str, train_variants: list[str], out_dir: Path,
              epochs: int = 3, lr: float = 2e-5, batch_size: int = 16, max_length: int = 256,
              seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Train on df[split==train & variant in train_variants]; score the full test split."""
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_id, num_labels=2, id2label={0: "BENIGN", 1: "ATTACK"}, label2id={"BENIGN": 0, "ATTACK": 1})

    train = df[(df.split == "train") & (df.variant.isin(train_variants))]
    test = df[df.split == "test"].reset_index(drop=True)

    def encode(batch):
        return tok(batch["text"], truncation=True, max_length=max_length)

    ds_train = Dataset.from_pandas(train[["text", "label"]].reset_index(drop=True)).map(encode, batched=True)
    total_steps = epochs * max(1, -(-len(ds_train) // batch_size))
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch_size, weight_decay=0.01,
        warmup_steps=int(0.1 * total_steps),   # 10% warmup; works on transformers 4.x and 5.x
        fp16=torch.cuda.is_available(), save_strategy="no", logging_steps=50,
        report_to=[], seed=seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds_train,
                      data_collator=DataCollatorWithPadding(tok), processing_class=tok)
    trainer.train()

    ds_test = Dataset.from_pandas(test[["text", "label"]]).map(encode, batched=True)
    logits = trainer.predict(ds_test).predictions
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    test = test.assign(score=probs[:, 1])

    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return test, str(out_dir)


def run_ablation(df: pd.DataFrame, out_root: Path, models: dict[str, str] | None = None,
                 ablations: dict[str, list[str]] | None = None, **kw) -> pd.DataFrame:
    models = models or BASE_MODELS
    ablations = ablations or ABLATIONS
    tables = []
    for mname, mid in models.items():
        for aname, variants in ablations.items():
            name = f"{mname} [{aname}]"
            print(f"=== Training {name} on {variants}")
            scored, _ = train_one(df, mid, variants, out_root / f"{mname}_{aname}", **kw)
            t = evaluate_frame(scored, "score", name)
            t["base_model"], t["train_variants"] = mname, "+".join(variants)
            tables.append(t)
            pd.concat(tables).to_csv(out_root / "ablation_metrics.csv", index=False)
    result = pd.concat(tables, ignore_index=True)
    (out_root / "ablation_done.json").write_text(json.dumps({"rows": len(result)}))
    return result
