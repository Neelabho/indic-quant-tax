"""Rewrite the README's findings and results blocks from results/summary.json."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = json.loads((ROOT / "results" / "summary.json").read_text())
ms = {m["model"]: m for m in s["models"]}


def fam(prefix: str, key) -> float:
    vals = [key(m) for name, m in ms.items() if name.startswith(prefix)]
    return sum(vals) / len(vals)


gap = lambda lang: sum(m["langs"][lang]["language_gap"]["diff"] for m in ms.values()) / len(ms)  # noqa: E731
sig = [
    f"{q['family']} {q['size']} {lang}" for q in s["quant_tax"] for lang, v in q["langs"].items() if v["significant"]
]
pairs = ", ".join(f"{q['family']} {q['size']}" for q in s["quant_tax"])
largest = max(
    (v["diff"], q["family"] + " " + q["size"], lang) for q in s["quant_tax"] for lang, v in q["langs"].items()
)
names = {"en": "English", "hi": "Hindi", "bn": "Bengali"}
findings = f"""1. **The language gap is large; the 4-bit gap is not.** Across {len(ms)} model variants, asking the same question in Bengali instead of English costs **{100 * gap("bn"):.0f} points** on average (Hindi: {100 * gap("hi"):.0f}). Every gap's 95% interval excludes zero. Going from 8-bit to 4-bit ({pairs}) moved accuracy by at most {100 * largest[0]:.1f} points ({largest[1]}, {names[largest[2]]}), and {"no" if not sig else "only " + ", ".join(sig) + ": the"} 4-bit-vs-8-bit difference {"is distinguishable from noise" if not sig else "excludes zero"} at 342 questions. For these models, choosing the model matters far more for Indian languages than choosing the bit-width.
2. **The tokenizer goes with the gap.** gemma3's tokenizer needs about {fam("gemma3", lambda m: m["langs"]["bn"]["token_ratio"]):.1f}× English's tokens for a Bengali question; qwen3's needs {fam("qwen3", lambda m: m["langs"]["bn"]["token_ratio"]):.1f}×. qwen3 loses {100 * fam("qwen3", lambda m: m["langs"]["bn"]["language_gap"]["diff"]):.0f} points in Bengali; gemma3 loses {100 * fam("gemma3", lambda m: m["langs"]["bn"]["language_gap"]["diff"]):.0f}. llama3.2 sits in between for Hindi ({ms["llama3.2:3b"]["langs"]["hi"]["token_ratio"]:.1f}×) but is the most expensive for Bengali ({ms["llama3.2:3b"]["langs"]["bn"]["token_ratio"]:.1f}×). That is a correlation across three model families, not a controlled experiment.
3. **Bigger English scores don't carry over evenly.** qwen3:8b has the best English score ({100 * ms["qwen3:8b"]["langs"]["en"]["acc"]:.0f}%), but in Bengali it is only {100 * (ms["qwen3:8b"]["langs"]["bn"]["acc"] - ms["gemma3:4b"]["langs"]["bn"]["acc"]):.0f} points ahead of the half-size gemma3:4b."""
results = (ROOT / "results" / "summary.md").read_text().strip()
text = (ROOT / "README.md").read_text()
text = re.sub(
    r"<!-- findings:start -->.*<!-- findings:end -->",
    f"<!-- findings:start -->\n{findings}\n<!-- findings:end -->",
    text,
    flags=re.S,
)
text = re.sub(
    r"<!-- results:start -->.*<!-- results:end -->",
    f"<!-- results:start -->\n{results}\n<!-- results:end -->",
    text,
    flags=re.S,
)
(ROOT / "README.md").write_text(text)
print(findings)
