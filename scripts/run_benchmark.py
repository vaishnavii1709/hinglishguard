"""Step 2: how well do existing open guards handle Hindi, Roman Hindi and Hinglish?

    python scripts/run_benchmark.py                 # full test split, all guards
    python scripts/run_benchmark.py --split all     # train + test
    python scripts/run_benchmark.py --skip-gated    # without Meta Prompt Guard 2
"""
import argparse
from pathlib import Path

import pandas as pd

from hinglishguard import benchmark
from hinglishguard.report import benchmark_table, plot_detection

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/hinglishguard.csv")
p.add_argument("--split", default="test", choices=["test", "train", "all"])
p.add_argument("--out", default="results")
p.add_argument("--skip-gated", action="store_true")
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()

df = pd.read_csv(args.data)
if args.split != "all":
    df = df[df.split == args.split]
if args.limit:
    keep = df.id.drop_duplicates().head(args.limit)
    df = df[df.id.isin(keep)]

out = Path(args.out)
out.mkdir(exist_ok=True)
scored, metrics = benchmark.run(df, skip_gated=args.skip_gated)
scored.to_csv(out / "benchmark_scores.csv", index=False)
metrics.to_csv(out / "benchmark_metrics.csv", index=False)
table = benchmark_table(metrics)
(out / "benchmark_table.md").write_text(table)
plot_detection(metrics, out / "benchmark_detection.png", "Open guards: attack detection rate by language variant")
print(table)
