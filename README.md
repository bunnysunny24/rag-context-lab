# RAG Context Lab

A small, dependency-free lab for **measuring** retrieval-augmented generation (RAG) choices instead of guessing them: how you chunk documents, which retriever you use, how many chunks you pass, how you order them in the prompt, and when the model should refuse to answer.

Every choice is a config entry, every config is scored on the same labeled question set, and the whole retrieval and evaluation core runs offline on the Python standard library, so results are reproducible in CI. Plug in Gemini or any OpenAI-compatible model to run the same evaluation on real LLM answers, including an LLM-as-judge faithfulness check and a tool-calling agent.

## What it measures

| Area | What is compared | Metrics |
|---|---|---|
| Chunking | fixed-size word windows (60 and 150 words), sentence groups, one chunk per markdown section | chunk count, retrieval metrics below |
| Retrieval | BM25, TF-IDF cosine, hybrid (Reciprocal Rank Fusion), all written from scratch | Recall@k, MRR, nDCG@k |
| Context engineering | top-k, token budget, near-duplicate removal, ordering (`ranked` vs `edges`: best chunks at the start and end of the context) | evidence-in-context rate, avg context tokens |
| Answers | grounded answers with `[S#]` citations and an explicit "I don't know." | answer recall, token F1, citation precision, false / correct abstention rate, LLM-judge "supported" rate |
| Agent | JSON tool calling with `search_docs` and a safe `calculator` | tested with scripted model replies |

**How relevance is labeled.** Each question in `data/qa.jsonl` carries an `evidence` quote copied from the source document. A chunk counts as relevant if it contains that quote. Labels therefore don't depend on any chunking strategy, so strategies can be compared fairly. A test checks every quote really exists in its document.

## Dataset

`data/docs/` is a fictional operations handbook for a logistics company, "Northwind Freight" (8 documents: invoicing and late fees, driver safety, shipment exceptions, claims, hazardous materials, warehouse operations, service levels, fuel surcharge). It was written for this project so it can be published and changed freely.

`data/qa.jsonl` has 56 questions:

| Type | Count | Why it is there |
|---|---|---|
| factual | 36 | answer is stated in one place |
| paraphrase | 8 | asked in everyday words that barely overlap with the document ("Can I send fireworks?" vs "Explosives (Class 1) ... are never accepted") |
| numeric | 3 | needs a calculation from a stated rule |
| multi-hop | 1 | needs a rule from one document applied to a fact from another |
| unanswerable | 8 | the handbook does not say; the right answer is "I don't know." |

## Results (offline baseline)

`python -m ctxlab run --config configs/offline_grid.json` runs 36 configurations (4 chunkers x 3 retrievers x k in {1, 3, 5}). The answers here come from the offline **extractive baseline**: it returns the source sentence that best matches the question and cites it, or abstains. Full tables are in [`results/summary.md`](results/summary.md).

Selected rows (k = 3 unless noted):

| Config | Chunks | Recall@k | MRR | Answer recall | Citation precision | Avg context tokens |
|---|---|---|---|---|---|---|
| fixed 150 words, TF-IDF, k = 5 (best MRR) | 18 | 0.979 | 0.875 | 0.627 | 0.921 | 774 |
| fixed 150 words, BM25 | 18 | 0.896 | 0.854 | 0.593 | 0.868 | 499 |
| markdown sections, BM25 | 43 | 0.875 | 0.830 | 0.564 | 0.865 | 188 |
| markdown sections, hybrid | 43 | 0.875 | 0.816 | 0.564 | 0.865 | 184 |
| sentence groups of 3, BM25 | 78 | 0.875 | 0.809 | 0.575 | 0.833 | 142 |
| fixed 60 words, BM25 | 44 | 0.833 | 0.750 | 0.578 | 0.784 | 220 |

Recall@k by question type, k = 3:

| Config | factual | paraphrase | numeric | multi-hop |
|---|---|---|---|---|
| fixed 150 words, BM25 | 1.000 | 0.375 | 1.000 | 1.000 |
| markdown sections, BM25 | 1.000 | 0.250 | 1.000 | 1.000 |
| fixed 60 words, BM25 | 0.944 | 0.375 | 1.000 | 0.000 |

### What the numbers say

1. **Factual questions are solved; paraphrases are not.** Every chunker reaches Recall@3 of 1.0 (or close) on factual questions. Almost all of the differences between configs come from the 8 paraphrased questions, where lexical retrieval finds the evidence only 25 to 50% of the time at k = 3, depending on the config. This is the vocabulary gap that embedding retrieval is meant to close (see Roadmap).
2. **Big chunks buy recall with tokens.** 150-word chunks give the best MRR, partly because each chunk covers about half a document. But at k = 5 they cost about 774 context tokens per question, against 188 for section chunks at k = 3, for +0.045 MRR. Section chunks are the better default when context is paid for per token.
3. **Small fixed windows lose context.** 60-word windows have the lowest MRR of any config at k = 3 (0.750). They also miss the multi-hop question with every retriever: "Can a Medium risk driver drive a hazmat route?" pulls in three driver-safety windows that repeat "driver" and "risk", and the hazmat window that holds the rule only comes 4th. Bigger chunks keep enough surrounding text to rank it higher.
4. **Hybrid fusion of two lexical retrievers adds nothing here.** BM25 and TF-IDF make the same mistakes, so Reciprocal Rank Fusion has nothing to fix. Fusion pays off when the signals differ, such as keyword plus embeddings.
5. **Retrieval is not the bottleneck for numeric questions.** The evidence is retrieved 100% of the time, but the extractive answerer scores 0 because the answer must be computed (200 kg x 100 rupees per kg). That is what the tool-calling agent with a calculator is for.

### Abstention trade-off

`python -m ctxlab sweep --config configs/offline_grid.json` sweeps the extractive answerer's confidence threshold (markdown sections, hybrid, k = 3):

| Threshold | Answer recall | False abstain (answerable) | Correct abstain (unanswerable) |
|---|---|---|---|
| 0.20 | 0.625 | 0.104 | 0.125 |
| 0.30 | 0.610 | 0.167 | 0.500 |
| **0.35 (default)** | 0.564 | 0.229 | 0.625 |
| 0.40 | 0.538 | 0.292 | 0.750 |
| 0.45 | 0.483 | 0.375 | 1.000 |
| 0.60 | 0.320 | 0.625 | 1.000 |

Refusing every unanswerable question costs refusing 37.5% of the answerable ones. With only 8 unanswerable questions these rates move in steps of 0.125, so treat them as a shape, not exact values.

## Quick start

Python 3.10+ and nothing else:

```bash
git clone https://github.com/bunnysunny24/rag-context-lab.git
cd rag-context-lab
pip install -e ".[dev]"      # optional: adds pytest and the `ctxlab` command

python -m ctxlab run --config configs/offline_grid.json      # full grid -> results/
python -m ctxlab sweep --config configs/offline_grid.json    # abstention trade-off
python -m ctxlab ask "What is the late fee on an unpaid invoice?"
pytest -q                                                    # 40 tests
```

### With a real LLM

```bash
export GEMINI_API_KEY=...            # or LLM_API_KEY / LLM_BASE_URL / LLM_MODEL for an OpenAI-compatible API
export GEMINI_MODEL=gemini-2.5-flash # optional, any model your key can use

python -m ctxlab ask "Can I send fireworks with you?" --llm gemini
python -m ctxlab run --config configs/llm_ordering.json --out results_llm --judge gemini
python -m ctxlab agent "Max compensation for a lost 200 kg shipment without declared-value cover?" --llm gemini
```

`configs/llm_ordering.json` compares `ranked` and `edges` ordering at k = 3 and k = 8. The extractive baseline ignores order, so this experiment only means something with a real model. `--judge` adds an LLM-as-judge check of whether each answer is supported by its sources. For a local model, point `LLM_BASE_URL` at Ollama or vLLM (`http://localhost:11434/v1`) and use `--llm openai`.

## Project layout

```
ctxlab/
  text.py        tokenizer, stemmer, sentence splitter, token estimate
  corpus.py      Document / Chunk / QAItem and loaders
  chunking.py    fixed-size, sentence and markdown-section chunkers
  retrievers.py  BM25, TF-IDF, hybrid RRF
  context.py     context builder: ordering, token budget, dedupe, [S#] labels
  prompts.py     answer, agent and judge prompts
  llm.py         extractive baseline, Gemini and OpenAI-compatible clients (urllib only)
  tools.py       safe calculator, search tool, JSON tool-calling agent loop
  metrics.py     Recall@k, MRR, nDCG, token F1, answer recall, citation precision, abstention
  evaluate.py    grid runner, per-type breakdowns, markdown reports, abstention sweep
  cli.py         run | sweep | ask | agent
configs/         experiment grids
data/            handbook documents and the labeled QA set
results/         offline results committed for reference
tests/           pytest suite (also run in GitHub Actions)
```

## Design notes

- **No dependencies.** Retrieval and metrics are implemented directly, so every ranking decision can be read and tested, and the offline grid finishes in seconds.
- **Prompt contract.** The answer prompt asks for source-only answers, a `[S#]` citation on every fact, and the exact string "I don't know." when the sources are silent. Each of those three behaviours has its own metric.
- **Calculator safety.** The agent's calculator parses expressions with `ast` and allows only numbers and arithmetic operators, never `eval`. Tests check that names, calls and huge exponents are rejected.
- **Tool calling without vendor lock-in.** Tools are described in the system prompt and called with plain JSON, so the agent works with any chat model, with or without native function calling.

## Roadmap

- Embedding retriever (Gemini or a local sentence-transformer) and keyword + embedding fusion, to close the paraphrase gap.
- More paraphrased and unanswerable questions, so abstention rates are less coarse.
- Re-ranking the top 20 with a cross-encoder or an LLM.
- Results from real LLMs for the `edges` vs `ranked` ordering experiment.

## How this was built

Built with an AI coding assistant (Claude) as a pair programmer.

## License

MIT
