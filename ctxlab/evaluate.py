"""Experiment runner: every combination of chunker x retriever x k x context ordering,
scored on retrieval and answer quality."""

from __future__ import annotations

import itertools
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import metrics as M
from .chunking import make_chunker
from .context import build_context
from .corpus import QAItem, load_documents, load_qa
from .llm import LLM, make_llm
from .prompts import answer_messages, judge_messages
from .retrievers import make_retriever
from .tools import parse_action


@dataclass
class RunConfig:
    chunker: dict
    retriever: str
    k: int
    ordering: str = "ranked"
    token_budget: int | None = None

    @property
    def label(self) -> str:
        c = self.chunker
        chunk = {"fixed": f"fixed{c.get('size', 100)}", "sentence": f"sent{c.get('max_sentences', 4)}", "heading": "heading"}[c["type"]]
        budget = f"-b{self.token_budget}" if self.token_budget else ""
        return f"{chunk}/{self.retriever}/k{self.k}/{self.ordering}{budget}"


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def evaluate_config(cfg: RunConfig, docs, qa: list[QAItem], llm: LLM, judge: LLM | None = None) -> tuple[dict, list[dict]]:
    chunker = make_chunker(cfg.chunker)
    chunks = chunker.chunk_all(docs)
    retriever = make_retriever(cfg.retriever).index(chunks)
    rows = []
    start = time.perf_counter()
    for item in qa:
        hits = retriever.search(item.question, cfg.k)
        ctx = build_context(hits, ordering=cfg.ordering, token_budget=cfg.token_budget)
        prediction = llm.chat(answer_messages(item.question, ctx.text))
        row = {"qid": item.qid, "type": item.qtype, "question": item.question, "prediction": prediction, "context_tokens": ctx.tokens}
        abstained = M.is_abstention(prediction)
        if item.answerable:
            n_rel = sum(M.is_relevant(c, item.evidence) for c in chunks)
            row.update(
                recall=M.recall_at_k(hits, item.evidence),
                mrr=M.reciprocal_rank(hits, item.evidence),
                ndcg=M.ndcg_at_k(hits, item.evidence, n_rel),
                evidence_in_context=M.recall_at_k(ctx.sources, item.evidence),
                f1=0.0 if abstained else M.token_f1(prediction, item.answer),
                answer_recall=0.0 if abstained else M.answer_recall(prediction, item.answer),
                cited=bool(M._CITE_RE.search(prediction)),
                citation_precision=M.citation_precision(prediction, ctx.sources, item.evidence),
                false_abstain=abstained,
            )
        else:
            row.update(correct_abstain=abstained)
        if judge is not None and item.answerable and not abstained:
            verdict = parse_action(judge.chat(judge_messages(item.question, ctx.text, prediction)))
            row["judge_supported"] = bool(verdict.get("supported"))
        rows.append(row)
    elapsed = time.perf_counter() - start

    ans = [r for r in rows if "recall" in r]
    unans = [r for r in rows if "correct_abstain" in r]
    summary = {
        "config": cfg.label,
        **{k: v for k, v in asdict(cfg).items()},
        "chunker_name": chunker.name,
        "n_chunks": len(chunks),
        "llm": llm.name,
        "recall@k": _mean([r["recall"] for r in ans]),
        "mrr": _mean([r["mrr"] for r in ans]),
        "ndcg@k": _mean([r["ndcg"] for r in ans]),
        "evidence_in_context": _mean([r["evidence_in_context"] for r in ans]),
        "answer_recall": _mean([r["answer_recall"] for r in ans]),
        "token_f1": _mean([r["f1"] for r in ans]),
        "citation_rate": _mean([float(r["cited"]) for r in ans]),
        "citation_precision": _mean([r["citation_precision"] for r in ans]),
        "false_abstain_rate": _mean([float(r["false_abstain"]) for r in ans]),
        "correct_abstain_rate": _mean([float(r["correct_abstain"]) for r in unans]),
        "avg_context_tokens": _mean([r["context_tokens"] for r in rows]),
        "judge_supported_rate": _mean([float(r["judge_supported"]) for r in rows if "judge_supported" in r]),
        "seconds": round(elapsed, 3),
        "recall_by_type": {
            t: _mean([r["recall"] for r in ans if r["type"] == t]) for t in sorted({r["type"] for r in ans})
        },
        "answer_recall_by_type": {
            t: _mean([r["answer_recall"] for r in ans if r["type"] == t]) for t in sorted({r["type"] for r in ans})
        },
    }
    return summary, rows


def expand_grid(config: dict) -> list[RunConfig]:
    grid = itertools.product(
        config["chunkers"], config["retrievers"], config["k"], config.get("orderings", ["ranked"]), config.get("token_budgets", [None])
    )
    return [RunConfig(chunker=c, retriever=r, k=k, ordering=o, token_budget=b) for c, r, k, o, b in grid]


def run_experiments(config: dict, out_dir: str | Path = "results", llm_name: str | None = None, judge_name: str | None = None) -> list[dict]:
    docs = load_documents(config["docs"])
    qa = load_qa(config["qa"])
    llm = make_llm(llm_name or config.get("llm", "extractive"))
    judge = make_llm(judge_name) if judge_name else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summaries, per_question = [], {}
    for cfg in expand_grid(config):
        summary, rows = evaluate_config(cfg, docs, qa, llm, judge)
        summaries.append(summary)
        per_question[cfg.label] = rows
        print(f"{cfg.label:40s} recall@k={summary['recall@k']:.3f} mrr={summary['mrr']:.3f} answer_recall={summary['answer_recall']:.3f}")

    summaries.sort(key=lambda s: (-(s["mrr"] or 0), -(s["recall@k"] or 0)))
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    best = summaries[0]["config"]
    with (out / "best_config_per_question.jsonl").open("w") as f:
        for row in per_question[best]:
            f.write(json.dumps(row) + "\n")
    (out / "summary.md").write_text(to_markdown(summaries, n_docs=len(docs), n_questions=len(qa)))
    return summaries


def to_markdown(summaries: list[dict], n_docs: int, n_questions: int) -> str:
    cols = [
        ("config", "Config"),
        ("n_chunks", "Chunks"),
        ("recall@k", "Recall@k"),
        ("mrr", "MRR"),
        ("ndcg@k", "nDCG@k"),
        ("answer_recall", "Answer recall"),
        ("token_f1", "Token F1"),
        ("citation_precision", "Citation precision"),
        ("correct_abstain_rate", "Correct abstain"),
        ("avg_context_tokens", "Avg ctx tokens"),
    ]
    lines = [
        f"Results for {n_questions} questions over {n_docs} documents, LLM: `{summaries[0]['llm']}`. Sorted by MRR.",
        "",
        "| " + " | ".join(h for _, h in cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for s in summaries:
        cells = []
        for key, _ in cols:
            v = s.get(key)
            cells.append(f"{v:.3f}" if isinstance(v, float) else ("-" if v is None else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    best = summaries[0]
    types = list(best["recall_by_type"])
    lines += [
        "",
        f"Best config `{best['config']}` by question type:",
        "",
        "| Metric | " + " | ".join(types) + " |",
        "|---|" + "|".join("---" for _ in types) + "|",
        "| Recall@k | " + " | ".join(f"{best['recall_by_type'][t]:.3f}" for t in types) + " |",
        "| Answer recall | " + " | ".join(f"{best['answer_recall_by_type'][t]:.3f}" for t in types) + " |",
    ]
    return "\n".join(lines) + "\n"


def abstention_sweep(config: dict, thresholds: list[float], out_dir: str | Path = "results") -> list[dict]:
    """Trade-off curve for the offline answerer's abstention threshold: how many
    answerable questions it wrongly refuses vs. how many unanswerable ones it
    correctly refuses."""
    from .llm import ExtractiveLLM

    docs, qa = load_documents(config["docs"]), load_qa(config["qa"])
    sweep_cfg = config.get("sweep", {})
    cfg = RunConfig(
        chunker=sweep_cfg.get("chunker", {"type": "heading", "max_words": 180}),
        retriever=sweep_cfg.get("retriever", "hybrid"),
        k=sweep_cfg.get("k", 3),
    )
    rows = []
    for th in thresholds:
        summary, _ = evaluate_config(cfg, docs, qa, ExtractiveLLM(min_overlap=th))
        rows.append(
            {
                "threshold": th,
                "answer_recall": summary["answer_recall"],
                "false_abstain_rate": summary["false_abstain_rate"],
                "correct_abstain_rate": summary["correct_abstain_rate"],
            }
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "abstention_sweep.json").write_text(json.dumps(rows, indent=2))
    md = [
        f"Abstention threshold sweep (offline answerer, config `{cfg.label}`).",
        "",
        "| Threshold | Answer recall | False abstain (answerable) | Correct abstain (unanswerable) |",
        "|---|---|---|---|",
    ]
    md += [f"| {r['threshold']:.2f} | {r['answer_recall']:.3f} | {r['false_abstain_rate']:.3f} | {r['correct_abstain_rate']:.3f} |" for r in rows]
    (out / "abstention_sweep.md").write_text("\n".join(md) + "\n")
    return rows
