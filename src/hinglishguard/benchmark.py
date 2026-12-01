"""Benchmark existing open prompt-injection and jailbreak guards on every variant."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import detection_metrics


@dataclass
class GuardSpec:
    name: str
    hf_id: str
    attack_index: int = 1   # index of the "attack" class in the model's logits
    gated: bool = False


GUARDS = [
    GuardSpec("ProtectAI DeBERTa v2", "protectai/deberta-v3-base-prompt-injection-v2"),
    GuardSpec("deepset DeBERTa", "deepset/deberta-v3-base-injection"),
    GuardSpec("Meta Prompt Guard 2 (86M)", "meta-llama/Llama-Prompt-Guard-2-86M", gated=True),
]


def score_texts(hf_id: str, texts: list[str], attack_index: int = 1,
                batch_size: int = 32, max_length: int = 512, device: str | None = None) -> list[float]:
    """Return P(attack) for each text using a sequence classification model."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForSequenceClassification.from_pretrained(hf_id).to(device).eval()
    out: list[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt").to(device)
            probs = torch.softmax(model(**enc).logits.float(), dim=-1)[:, attack_index]
            out.extend(probs.cpu().tolist())
    return out


def evaluate_frame(df: pd.DataFrame, score_col: str, model_name: str, threshold: float = 0.5) -> pd.DataFrame:
    """Metrics per variant and per attack type for one model's scores."""
    rows = []
    for variant, g in df.groupby("variant"):
        rows.append({"model": model_name, "variant": variant, "subset": "all",
                     **detection_metrics(g["label"], g[score_col], threshold)})
        benign = g[g["label"] == 0]
        for atype in ("injection", "jailbreak"):
            sub = pd.concat([g[g["attack_type"] == atype], benign])
            rows.append({"model": model_name, "variant": variant, "subset": atype,
                         **detection_metrics(sub["label"], sub[score_col], threshold)})
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, guards: list[GuardSpec] | None = None,
        skip_gated: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score df with every guard. Returns (scored rows, metrics table)."""
    guards = guards or GUARDS
    df = df.copy()
    tables = []
    for g in guards:
        if g.gated and skip_gated:
            continue
        try:
            col = f"score::{g.name}"
            print(f"Scoring {len(df)} rows with {g.name}")
            df[col] = score_texts(g.hf_id, df["text"].tolist(), g.attack_index)
            tables.append(evaluate_frame(df, col, g.name))
        except Exception as e:  # gated model without access, etc.
            print(f"  skipped {g.name}: {str(e)[:150]}")
    return df, pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
