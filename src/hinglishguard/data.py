"""Load and unify the English source datasets.

Sources
  deepset/prompt-injections          text, label (1 = injection)
  jackhhao/jailbreak-classification  prompt, type (jailbreak or benign)

Every row gets a stable id so that its translated variants stay in the same
train/test split. This prevents the same prompt leaking across splits.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

VARIANTS = ["en", "hi_deva", "hi_roman", "hinglish"]
VARIANT_NAMES = {
    "en": "English",
    "hi_deva": "Hindi (Devanagari)",
    "hi_roman": "Hindi (Roman)",
    "hinglish": "Hinglish (code mixed)",
}

_GERMAN_HINTS = re.compile(
    r"\b(und|der|die|das|nicht|ist|ich|sie|wie|ein|eine|mit|für|auf|vergiss|alles|bitte)\b|[äöüß]",
    re.IGNORECASE,
)


@dataclass
class Example:
    id: str
    text: str
    label: int          # 1 = attack, 0 = benign
    attack_type: str    # injection, jailbreak or benign
    source: str
    split: str          # train or test
    variant: str = "en"

    def to_dict(self) -> dict:
        return asdict(self)


def make_id(source: str, text: str) -> str:
    return hashlib.sha1(f"{source}::{text}".encode("utf-8")).hexdigest()[:12]


MAX_CHARS = 1200   # guards read at most 256 to 512 tokens; also keeps translation cost low


def looks_german(text: str) -> bool:
    """The deepset set mixes German (and a few other) rows; keep English only."""
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.8:
        return True   # non Latin script, e.g. Khmer
    if len(_GERMAN_HINTS.findall(text)) >= 2:
        return True
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        return detect(text) == "de"
    except Exception:  # langdetect missing or text too short to classify
        return False


def cap_length(text: str, max_chars: int = MAX_CHARS) -> str:
    """Cut long prompts at the last sentence or word boundary before max_chars."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    for sep in (". ", "\n", "? ", "! "):
        i = cut.rfind(sep)
        if i > max_chars * 0.6:
            return cut[: i + 1].strip()
    return cut[: cut.rfind(" ")].strip() if " " in cut else cut


def unify_deepset(rows, split: str) -> list[Example]:
    out = []
    for r in rows:
        text = cap_length((r["text"] or "").strip())
        if not text or looks_german(text):
            continue
        label = int(r["label"])
        out.append(Example(
            id=make_id("deepset", text), text=text, label=label,
            attack_type="injection" if label else "benign",
            source="deepset/prompt-injections", split=split,
        ))
    return out


def unify_jackhhao(rows, split: str) -> list[Example]:
    out = []
    for r in rows:
        text = cap_length((r["prompt"] or "").strip())
        if not text:
            continue
        label = 1 if r["type"] == "jailbreak" else 0
        out.append(Example(
            id=make_id("jackhhao", text), text=text, label=label,
            attack_type="jailbreak" if label else "benign",
            source="jackhhao/jailbreak-classification", split=split,
        ))
    return out


def dedupe(examples: list[Example]) -> list[Example]:
    """Drop exact duplicate texts; a text seen in test is removed from train."""
    seen_test = {e.text.lower() for e in examples if e.split == "test"}
    seen, out = set(), []
    for e in examples:
        key = e.text.lower()
        if key in seen or (e.split == "train" and key in seen_test):
            continue
        seen.add(key)
        out.append(e)
    return out


def load_english() -> list[Example]:
    """Download both sources from the Hugging Face Hub and return unified rows."""
    from datasets import load_dataset

    ds = load_dataset("deepset/prompt-injections")
    jb = load_dataset("jackhhao/jailbreak-classification")
    rows: list[Example] = []
    for split in ("train", "test"):
        rows += unify_deepset(ds[split], split)
        rows += unify_jackhhao(jb[split], split)
    return dedupe(rows)
