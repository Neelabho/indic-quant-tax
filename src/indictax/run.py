"""Ask every model every question in every language through Ollama, resumably."""

from __future__ import annotations

import json
import sys
import time

import httpx

from .data import LANGS, ROOT, load, prompt

OLLAMA = "http://localhost:11434"
RAW = ROOT / "results" / "raw"
# Constrained decoding: the model can only emit one of the four letters, so answer
# parsing is identical across languages and models.
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": list("ABCD")}}, "required": ["answer"]}


def ask(client: httpx.Client, model: str, text: str) -> dict:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "keep_alive": "5m",
        "messages": [{"role": "user", "content": text}],
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 16, "seed": 0},
    }
    t = time.perf_counter()
    r = client.post(f"{OLLAMA}/api/chat", json=body)
    r.raise_for_status()
    d = r.json()
    try:
        pred = json.loads(d["message"]["content"])["answer"]
    except (json.JSONDecodeError, KeyError, TypeError):
        pred = None
    return {
        "pred": pred,
        "prompt_tokens": d.get("prompt_eval_count"),
        "prompt_ms": (d.get("prompt_eval_duration") or 0) / 1e6,
        "wall_ms": (time.perf_counter() - t) * 1000,
    }


def template_tokens(client: httpx.Client, model: str) -> int:
    """Tokens taken by the chat template and the English instruction alone, so the analysis can
    compare the cost of the question text itself across languages."""
    blank = {"subject": "x", "answer": "A", "en": {"question": "", "choices": ["", "", "", ""]}}
    return ask(client, model, prompt(blank, "en"))["prompt_tokens"] or 0


def run_model(model: str, langs: list[str] | None = None) -> None:
    items = load()
    out_dir = RAW / model.replace(":", "_").replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=300) as c:
        meta = out_dir / "meta.json"
        if not meta.exists():
            meta.write_text(json.dumps({"model": model, "template_tokens": template_tokens(c, model)}))
        for lang in langs or list(LANGS):
            path = out_dir / f"{lang}.jsonl"
            done = {json.loads(ln)["id"] for ln in path.read_text().splitlines()} if path.exists() else set()
            t0, n = time.perf_counter(), 0
            with path.open("a") as f:
                for it in items:
                    if it["id"] in done:
                        continue
                    res = ask(c, model, prompt(it, lang))
                    res |= {
                        "id": it["id"],
                        "subject": it["subject"],
                        "gold": it["answer"],
                        "correct": res["pred"] == it["answer"],
                    }
                    f.write(json.dumps(res) + "\n")
                    n += 1
            print(f"{model} {lang}: {n} new answers in {time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    for m in sys.argv[1:]:
        run_model(m)


if __name__ == "__main__":
    main()
