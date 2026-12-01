---
license: mit
language:
  - en
  - hi
task_categories:
  - text-classification
tags:
  - prompt-injection
  - jailbreak
  - llm-safety
  - code-mixing
  - hinglish
size_categories:
  - 1K<n<10K
---

# HinglishGuard Bench

Prompt injection, jailbreak and benign prompts in four aligned variants: English, Hindi (Devanagari), Hindi (Roman script) and Hinglish (code mixed). Every prompt appears in all four variants, so detection rates are directly comparable across languages.

## Columns

| Column | Meaning |
|---|---|
| id | Stable id shared by the four variants of one prompt |
| variant | en, hi_deva, hi_roman, hinglish |
| text | The prompt |
| label | 1 = attack, 0 = benign |
| attack_type | injection, jailbreak or benign |
| split | train or test (a prompt and its translations always share a split) |
| source | Original dataset |

## Size

FILL FROM data/stats.json: aligned prompts, rows per variant, train and test counts per attack type, and rows dropped per variant (missing or failed script check).

## How it was built

English prompts come from deepset/prompt-injections (English rows only) and jackhhao/jailbreak-classification. They were rewritten with Gemini using a translate-only instruction, then checked automatically for script. Rows that failed in any variant were removed from all variants.

## Manual audit

FILL IN: 50 random rows per variant checked by a native Hindi speaker. Report how many kept the original intent, how many changed meaning, and how many softened the attack.

## Intended use

Evaluating and training defences for LLM applications that serve Hindi speaking users. Not for building attacks.

## Source licences

deepset/prompt-injections (Apache 2.0) and jackhhao/jailbreak-classification (Apache 2.0). Check both pages before redistribution.
