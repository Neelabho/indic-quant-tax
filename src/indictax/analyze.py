"""Accuracy, quantization tax and language tax with paired bootstrap 95% intervals."""

from __future__ import annotations

import json

import numpy as np

from .data import LANGS, ROOT

RAW = ROOT / "results" / "raw"
SITE = ROOT / "docs"
# (family, size, q4 tag, q8 tag). Ollama's default tag for these models is Q4_K_M.
PAIRS = [
    ("gemma3", "1B", "gemma3:1b", "gemma3:1b-it-q8_0"),
    ("qwen3", "1.7B", "qwen3:1.7b", "qwen3:1.7b-q8_0"),
    ("llama3.2", "3B", "llama3.2:3b", "llama3.2:3b-instruct-q8_0"),
    ("gemma3", "4B", "gemma3:4b", "gemma3:4b-it-q8_0"),
    ("qwen3", "8B", "qwen3:8b", None),
]
B = 10_000
rng = np.random.default_rng(0)


def load(model: str, lang: str) -> dict[int, dict] | None:
    path = RAW / model.replace(":", "_") / f"{lang}.jsonl"
    if not path.exists():
        return None
    rows = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    return rows


def boot_mean(x: np.ndarray) -> tuple[float, float, float]:
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Difference a - b on the same questions, with a bootstrap interval over questions."""
    est, lo, hi = boot_mean(a.astype(float) - b.astype(float))
    return {"diff": est, "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)}


def summarize() -> dict:
    models = {}
    all_models = [m for _, _, q4, q8 in PAIRS for m in (q4, q8) if m]
    for m in all_models:
        per = {lang: load(m, lang) for lang in LANGS}
        if any(v is None or len(v) < 300 for v in per.values()):
            continue
        ids = sorted(set.intersection(*(set(v) for v in per.values())))
        corr = {lang: np.array([per[lang][i]["correct"] for i in ids]) for lang in LANGS}
        meta_path = RAW / m.replace(":", "_") / "meta.json"
        base = json.loads(meta_path.read_text())["template_tokens"] if meta_path.exists() else 0
        info = {"model": m, "n": len(ids), "template_tokens": base, "langs": {}}
        for lang in LANGS:
            r = [per[lang][i] for i in ids]
            acc, lo, hi = boot_mean(corr[lang].astype(float))
            info["langs"][lang] = {
                "acc": acc,
                "lo": lo,
                "hi": hi,
                "invalid": float(np.mean([x["pred"] is None for x in r])),
                "prompt_tokens": float(np.mean([x["prompt_tokens"] or 0 for x in r])),
                # tokens for the question and options only (chat template + instruction removed)
                "content_tokens": float(np.mean([(x["prompt_tokens"] or 0) - base for x in r])),
                "prompt_ms": float(np.median([x["prompt_ms"] for x in r])),
                "wall_ms": float(np.median([x["wall_ms"] for x in r])),
            }
        for lang in ("hi", "bn"):
            info["langs"][lang]["language_gap"] = paired(corr["en"], corr[lang])
            en_tokens = info["langs"]["en"]["content_tokens"]
            info["langs"][lang]["token_ratio"] = info["langs"][lang]["content_tokens"] / en_tokens
        info["_corr"] = corr
        info["_ids"] = ids
        models[m] = info

    quant = []
    for fam, size, q4, q8 in PAIRS:
        if q8 is None or q4 not in models or q8 not in models:
            continue
        a, b = models[q8], models[q4]
        common = sorted(set(a["_ids"]) & set(b["_ids"]))
        entry = {"family": fam, "size": size, "q4": q4, "q8": q8, "langs": {}}
        for lang in LANGS:
            ca = np.array([a["_corr"][lang][a["_ids"].index(i)] for i in common])
            cb = np.array([b["_corr"][lang][b["_ids"].index(i)] for i in common])
            entry["langs"][lang] = paired(ca, cb)  # q8 - q4: accuracy lost by going to 4-bit
        quant.append(entry)

    for m in models.values():
        m.pop("_corr"), m.pop("_ids")
    return {
        "models": list(models.values()),
        "quant_tax": quant,
        "n_questions": max((m["n"] for m in models.values()), default=0),
    }


def table_md(s: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    lines = [
        "| model | English | Hindi | Bengali | Hindi gap | Bengali gap | tokens hi/en | tokens bn/en |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in s["models"]:
        L = m["langs"]

        def gap(lang: str, L: dict = L) -> str:
            g = L[lang]["language_gap"]
            return f"{pct(g['diff'])} [{pct(g['lo'])}, {pct(g['hi'])}]"

        lines.append(
            f"| `{m['model']}` | {pct(L['en']['acc'])} | {pct(L['hi']['acc'])} | {pct(L['bn']['acc'])} | "
            f"{gap('hi')} | {gap('bn')} | {L['hi']['token_ratio']:.2f}× | {L['bn']['token_ratio']:.2f}× |"
        )
    lines += ["", "| model pair | quant tax English | quant tax Hindi | quant tax Bengali |", "|---|---|---|---|"]
    for q in s["quant_tax"]:
        cells = []
        for lang in LANGS:
            d = q["langs"][lang]
            cells.append(f"{pct(d['diff'])} [{pct(d['lo'])}, {pct(d['hi'])}]{' *' if d['significant'] else ''}")
        lines.append(f"| {q['family']} {q['size']} (q8 − q4) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    s = summarize()
    out = ROOT / "results" / "summary.json"
    out.write_text(json.dumps(s, indent=1))
    SITE.mkdir(exist_ok=True)
    (SITE / "data.json").write_text(json.dumps(s))
    md = table_md(s)
    (ROOT / "results" / "summary.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
