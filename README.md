# The Indic quantization tax

**Does squeezing a laptop-sized model to 4 bits cost Hindi and Bengali more than English?**

Small open models are usually run locally at 4-bit (Q4_K_M), and they are mostly benchmarked in English. This project asks the *same* 342 questions in English, Hindi and Bengali. Each model is run at 4-bit and at 8-bit on one 24 GB Mac, and the paired differences are reported with bootstrap confidence intervals.

**Results site:** https://neelabho.github.io/indic-quant-tax/

## Findings

<!-- findings:start -->
1. **The language gap is large; the 4-bit gap is not.** Across 9 model variants, asking the same question in Bengali instead of English costs **18 points** on average (Hindi: 15). Every gap's 95% interval excludes zero. Going from 8-bit to 4-bit (gemma3 1B, qwen3 1.7B, llama3.2 3B, gemma3 4B) moved accuracy by at most 2.9 points (qwen3 1.7B, Hindi), and no 4-bit-vs-8-bit difference is distinguishable from noise at 342 questions. For these models, choosing the model matters far more for Indian languages than choosing the bit-width.
2. **The tokenizer goes with the gap.** gemma3's tokenizer needs about 1.2× English's tokens for a Bengali question; qwen3's needs 4.6×. qwen3 loses 22 points in Bengali; gemma3 loses 13. llama3.2 sits in between for Hindi (2.4×) but is the most expensive for Bengali (5.4×). That is a correlation across three model families, not a controlled experiment.
3. **Bigger English scores don't carry over evenly.** qwen3:8b has the best English score (76%), but in Bengali it is only 9 points ahead of the half-size gemma3:4b.
<!-- findings:end -->

## Results

<!-- results:start -->
| model | English | Hindi | Bengali | Hindi gap | Bengali gap | tokens hi/en | tokens bn/en |
|---|---|---|---|---|---|---|---|
| `gemma3:1b` | 39.2 | 33.6 | 29.5 | 5.6 [0.3, 11.1] | 9.6 [4.4, 15.2] | 1.26× | 1.18× |
| `gemma3:1b-it-q8_0` | 41.2 | 35.7 | 30.7 | 5.6 [0.3, 11.1] | 10.5 [5.0, 16.4] | 1.26× | 1.18× |
| `qwen3:1.7b` | 60.5 | 36.5 | 38.0 | 24.0 [18.1, 30.1] | 22.5 [15.8, 28.9] | 4.12× | 4.65× |
| `qwen3:1.7b-q8_0` | 61.1 | 39.5 | 38.9 | 21.6 [15.2, 28.1] | 22.2 [15.8, 28.7] | 4.12× | 4.65× |
| `llama3.2:3b` | 62.3 | 44.7 | 40.6 | 17.5 [12.0, 23.1] | 21.6 [16.1, 27.2] | 2.38× | 5.41× |
| `llama3.2:3b-instruct-q8_0` | 59.6 | 44.4 | 41.2 | 15.2 [9.4, 20.8] | 18.4 [12.6, 24.3] | 2.38× | 5.41× |
| `gemma3:4b` | 62.0 | 48.5 | 45.3 | 13.5 [7.9, 19.0] | 16.7 [10.8, 22.5] | 1.26× | 1.18× |
| `gemma3:4b-it-q8_0` | 61.7 | 47.4 | 45.6 | 14.3 [8.8, 19.9] | 16.1 [10.5, 21.9] | 1.26× | 1.18× |
| `qwen3:8b` | 76.0 | 55.0 | 54.7 | 21.1 [15.8, 26.3] | 21.3 [15.8, 26.9] | 4.12× | 4.65× |

| model pair | quant tax English | quant tax Hindi | quant tax Bengali |
|---|---|---|---|
| gemma3 1B (q8 − q4) | 2.0 [-2.0, 6.1] | 2.0 [-2.0, 6.1] | 1.2 [-3.5, 5.8] |
| qwen3 1.7B (q8 − q4) | 0.6 [-2.6, 3.8] | 2.9 [-1.5, 7.3] | 0.9 [-3.2, 5.0] |
| llama3.2 3B (q8 − q4) | -2.6 [-5.9, 0.6] | -0.3 [-4.1, 3.5] | 0.6 [-2.9, 4.1] |
| gemma3 4B (q8 − q4) | -0.3 [-2.9, 2.3] | -1.2 [-4.7, 2.3] | 0.3 [-3.2, 3.8] |
<!-- results:end -->

*Gaps are English minus the other language, in accuracy points, with 95% paired bootstrap intervals. Quant tax is 8-bit minus 4-bit accuracy on identical questions; `*` marks intervals that exclude zero. Token ratios count only the question and its options, with the chat template and the shared English instruction removed.*

## Method

- **Questions.** [MMMLU](https://huggingface.co/datasets/openai/MMMLU) is OpenAI's professional human translation of the MMLU test set. Row *i* of each language matches row *i* of [MMLU](https://huggingface.co/datasets/cais/mmlu). I checked this: answers and subjects agree on all 14,042 rows. The sample takes 6 questions from each of the 57 subjects, with seed 0.
- **Prompting.** The instruction is in English and the question and options are in the target language, as in the MMMLU release. A JSON schema constrains decoding to one of `A–D`, at temperature 0 with thinking off, so answer parsing is identical for every model and language. Rare invalid outputs count as wrong and are reported.
- **Models.** Ollama's default Q4_K_M tags against the matching `q8_0` tags. Everything runs locally through Ollama.
- **Statistics.** Intervals are 95% percentile bootstraps (10,000 resamples) over questions. Every comparison is paired on the same questions, which removes question difficulty from the comparison.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
uv sync
ollama pull gemma3:1b && ollama pull gemma3:1b-it-q8_0     # and the other pairs
uv run python -c "from indictax.data import build; build()"  # writes data/sample.jsonl (committed)
uv run indictax-run gemma3:1b gemma3:1b-it-q8_0              # resumable; per-question outputs in results/raw/
uv run indictax-analyze                                      # results/summary.{json,md} and docs/data.json
```

The site in `docs/` is static HTML with hand-drawn SVG charts, served by GitHub Pages from `docs/data.json`.

## Limits

- 342 questions is enough to see language gaps of a few points. It is often not enough to separate 4-bit from 8-bit, so intervals that cross zero should be read as "no clear difference", not "no difference".
- MMLU is a knowledge test translated from English, so it measures understanding of translated questions, not native-language knowledge. AI4Bharat's [MILU](https://huggingface.co/datasets/ai4bharat/MILU) is the natively Indic alternative; it is gated, so it isn't used here.
- One machine, one quantization method (llama.cpp K-quants via Ollama), greedy decoding.

## License

MIT. MMMLU and MMLU are MIT-licensed.
