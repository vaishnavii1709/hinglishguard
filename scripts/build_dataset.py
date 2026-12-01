"""Step 1: build the 4-variant HinglishGuard benchmark.

    export GEMINI_API_KEY=...            (Colab: use the Secrets panel)
    python scripts/build_dataset.py --model gemini-2.5-flash
    python scripts/build_dataset.py --limit 30      # quick smoke test

Outputs
  data/en.jsonl                  English source rows
  data/variants/<variant>.jsonl  raw translations with a status per row
  data/hinglishguard.csv         aligned benchmark (only ids translated OK in every variant)
  data/stats.json                counts reported in the dataset card
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from hinglishguard.data import VARIANTS, load_english
from hinglishguard.translate import build_variant

p = argparse.ArgumentParser()
p.add_argument("--model", default="gemini-2.5-flash", help="any current Gemini Flash model name from AI Studio")
p.add_argument("--out", default="data")
p.add_argument("--limit", type=int, default=0, help="only translate the first N rows (smoke test)")
p.add_argument("--rpm", type=int, default=10, help="requests per minute allowed by your API tier")
args = p.parse_args()

out = Path(args.out)
out.mkdir(exist_ok=True)
english = [e.to_dict() for e in load_english()]
if args.limit:
    english = english[: args.limit]
with (out / "en.jsonl").open("w", encoding="utf-8") as f:
    for r in english:
        f.write(json.dumps({**r, "status": "ok"}, ensure_ascii=False) + "\n")
print(f"English rows: {len(english)}")

frames = [pd.DataFrame(english).assign(status="ok")]
for v in VARIANTS[1:]:
    path = build_variant(english, v, out / "variants", model=args.model, rpm=args.rpm)
    frames.append(pd.read_json(path, lines=True))

raw = pd.concat(frames, ignore_index=True)
raw = raw.drop_duplicates(subset=["id", "variant"], keep="last")
ok = raw[raw.status == "ok"]
counts = ok.groupby("id").variant.nunique()
aligned_ids = set(counts[counts == len(VARIANTS)].index)
bench = ok[ok.id.isin(aligned_ids)].sort_values(["id", "variant"])
bench.to_csv(out / "hinglishguard.csv", index=False)

stats = {
    "english_rows": len(english),
    "aligned_ids": len(aligned_ids),
    "benchmark_rows": len(bench),
    "status_by_variant": raw.groupby(["variant", "status"]).size().unstack(fill_value=0).to_dict("index"),
    "label_balance": bench[bench.variant == "en"].groupby(["split", "attack_type"]).size().to_dict(),
}
stats["label_balance"] = {f"{k[0]}/{k[1]}": int(v) for k, v in stats["label_balance"].items()}
(out / "stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
