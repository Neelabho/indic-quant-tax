"""Build a parallel English / Hindi / Bengali multiple-choice sample.

openai/MMMLU is a professional human translation of the MMLU test set, row-aligned with
cais/mmlu, so the same question can be asked in all three languages.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SAMPLE = ROOT / "data" / "sample.jsonl"
LANGS = {"en": "English", "hi": "Hindi", "bn": "Bengali"}
LETTERS = "ABCD"


def build(per_subject: int = 6, seed: int = 0) -> list[dict]:
    en = pd.read_parquet(RAW / "mmlu_en.parquet")
    # Row i of each MMMLU config is the translation of row i of MMLU (checked: answers and
    # subjects agree on all 14,042 rows). The "Unnamed: 0" column is not a usable key.
    hi = pd.read_parquet(RAW / "mmmlu_HI_IN.parquet")
    bn = pd.read_parquet(RAW / "mmmlu_BN_BD.parquet")
    rows = []
    for i, r in en.iterrows():
        ans = LETTERS[int(r["answer"])]
        # Keep only rows where the three versions agree on subject and answer.
        h, b = hi.iloc[i], bn.iloc[i]
        if h["Answer"] != ans or b["Answer"] != ans or h["Subject"] != r["subject"]:
            continue
        rows.append(
            {
                "id": int(i),
                "subject": r["subject"],
                "answer": ans,
                "en": {"question": r["question"], "choices": [str(c) for c in r["choices"]]},
                "hi": {"question": h["Question"], "choices": [str(h[c]) for c in LETTERS]},
                "bn": {"question": b["Question"], "choices": [str(b[c]) for c in LETTERS]},
            }
        )
    df = pd.DataFrame(rows)
    sample = df.groupby("subject").sample(n=per_subject, random_state=seed)  # every subject has 100+
    out = sample.sort_values("id").to_dict("records")
    SAMPLE.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")
    return out


def load() -> list[dict]:
    return [json.loads(line) for line in SAMPLE.read_text().splitlines()]


def prompt(item: dict, lang: str) -> str:
    q = item[lang]
    subject = item["subject"].replace("_", " ")
    opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, q["choices"], strict=True))
    return (
        f"The following is a multiple choice question about {subject}. "
        f"Reply with the letter of the correct option.\n\n{q['question']}\n{opts}\nAnswer:"
    )
