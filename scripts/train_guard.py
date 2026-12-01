"""Step 3: fine-tune MuRIL and XLM-R guards and run the training-data ablation.

    python scripts/train_guard.py                       # 2 models x 3 ablations (about 1 hour on a T4)
    python scripts/train_guard.py --models MuRIL --ablations all --push vaishnavii9/hinglishguard-muril
"""
import argparse
from pathlib import Path

import pandas as pd

from hinglishguard.report import ablation_table, plot_detection
from hinglishguard.train import ABLATIONS, BASE_MODELS, run_ablation

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/hinglishguard.csv")
p.add_argument("--out", default="results/models")
p.add_argument("--models", nargs="*", default=list(BASE_MODELS))
p.add_argument("--ablations", nargs="*", default=list(ABLATIONS))
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--push", default="", help="Hugging Face repo id to upload the MuRIL [all] model to")
args = p.parse_args()

df = pd.read_csv(args.data)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
metrics = run_ablation(df, out, {m: BASE_MODELS[m] for m in args.models},
                       {a: ABLATIONS[a] for a in args.ablations}, epochs=args.epochs)
metrics.to_csv("results/ablation_metrics.csv", index=False)
table = ablation_table(metrics)
Path("results/ablation_table.md").write_text(table)
plot_detection(metrics, Path("results/ablation_detection.png"), "Fine-tuned guards: detection rate by variant")
print(table)

if args.push:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = out / "MuRIL_all"
    AutoModelForSequenceClassification.from_pretrained(path).push_to_hub(args.push)
    AutoTokenizer.from_pretrained(path).push_to_hub(args.push)
    print(f"Pushed to https://huggingface.co/{args.push}")
