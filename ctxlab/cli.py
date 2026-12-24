"""Command line interface.

    python -m ctxlab run --config configs/offline_grid.json
    python -m ctxlab ask "What is the late fee?" --llm gemini
    python -m ctxlab sweep --config configs/offline_grid.json
    python -m ctxlab agent "Max compensation for a lost 200 kg shipment?" --llm gemini
"""

from __future__ import annotations

import argparse
import json
import sys

from .chunking import make_chunker
from .context import build_context
from .corpus import load_documents
from .evaluate import abstention_sweep, run_experiments
from .llm import make_llm
from .prompts import answer_messages
from .retrievers import make_retriever
from .tools import default_tools, run_agent

DEFAULT_CHUNKER = {"type": "heading", "max_words": 180}


def _retriever(args):
    docs = load_documents(args.docs)
    chunks = make_chunker(DEFAULT_CHUNKER).chunk_all(docs)
    return make_retriever(args.retriever).index(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ctxlab", description="RAG context engineering lab")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an experiment grid from a JSON config")
    run.add_argument("--config", required=True)
    run.add_argument("--out", default="results")
    run.add_argument("--llm", help="override the config's LLM: extractive | gemini | openai")
    run.add_argument("--judge", help="optional LLM-as-judge for faithfulness: gemini | openai")

    sweep = sub.add_parser("sweep", help="abstention threshold trade-off for the offline answerer")
    sweep.add_argument("--config", required=True)
    sweep.add_argument("--out", default="results")

    for name in ("ask", "agent"):
        p = sub.add_parser(name, help="answer one question" if name == "ask" else "answer with tool calling")
        p.add_argument("question")
        p.add_argument("--llm", default="extractive")
        p.add_argument("--docs", default="data/docs")
        p.add_argument("--retriever", default="hybrid")
        p.add_argument("--k", type=int, default=4)
        p.add_argument("--ordering", default="edges", choices=["ranked", "edges"])

    args = parser.parse_args(argv)

    if args.command == "run":
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
        run_experiments(config, args.out, llm_name=args.llm, judge_name=args.judge)
        print(f"\nWrote {args.out}/summary.md and {args.out}/summary.json")
        return 0

    if args.command == "sweep":
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
        for row in abstention_sweep(config, [0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6], args.out):
            print(row)
        print(f"\nWrote {args.out}/abstention_sweep.md")
        return 0

    retriever = _retriever(args)
    llm = make_llm(args.llm)
    if args.command == "ask":
        ctx = build_context(retriever.search(args.question, args.k), ordering=args.ordering)
        print(llm.chat(answer_messages(args.question, ctx.text)))
        print("\nSources:")
        for i, h in enumerate(ctx.sources, 1):
            print(f"  [S{i}] {h.chunk.chunk_id}")
        return 0

    if args.llm == "extractive":
        print("The agent needs a real LLM: use --llm gemini or --llm openai.", file=sys.stderr)
        return 2
    result = run_agent(llm, args.question, default_tools(retriever, args.k))
    for step in result.steps:
        print(f"-> {step['tool']}({step['args']})")
    print(result.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
