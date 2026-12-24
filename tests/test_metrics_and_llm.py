import json

import pytest

from ctxlab import llm as llm_module
from ctxlab import metrics as M
from ctxlab.context import build_context
from ctxlab.corpus import Chunk
from ctxlab.llm import IDK, ExtractiveLLM, GeminiClient, OpenAICompatibleClient
from ctxlab.prompts import answer_messages
from ctxlab.retrievers import BM25Retriever, Hit


def _hits(*texts):
    return [Hit(Chunk(f"d#{i}", "d", t), 1.0, i + 1) for i, t in enumerate(texts)]


def test_relevance_is_normalised_substring():
    assert M.is_relevant(Chunk("a", "a", "The  late FEE is capped."), "late fee is capped")
    assert not M.is_relevant(Chunk("a", "a", "Something else"), "late fee")
    assert not M.is_relevant(Chunk("a", "a", "anything"), None)


def test_rank_metrics():
    hits = _hits("nothing here", "the answer is here", "the answer is here too")
    assert M.recall_at_k(hits, "answer is here") == 1.0
    assert M.reciprocal_rank(hits, "answer is here") == 0.5
    assert M.reciprocal_rank(hits, "missing") == 0.0
    perfect = _hits("the answer is here")
    assert M.ndcg_at_k(perfect, "answer is here", n_relevant_in_corpus=1) == pytest.approx(1.0)


def test_token_f1_and_answer_recall():
    assert M.token_f1("Net 30", "Net 30") == 1.0
    assert M.token_f1("Net 45", "Net 30") == pytest.approx(0.5)
    assert M.answer_recall("Payment is due Net 30 days after invoice [S1]", "Net 30") == 1.0


def test_citation_precision():
    sources = _hits("unrelated text", "the late fee is capped at 9%")
    assert M.citation_precision("capped at 9% [S2]", sources, "capped at 9%") == 1.0
    assert M.citation_precision("capped at 9% [S1][S2]", sources, "capped at 9%") == 0.5
    assert M.citation_precision("no citation", sources, "capped at 9%") is None


def test_abstention_detection():
    assert M.is_abstention(IDK)
    assert M.is_abstention("I don't know")
    assert not M.is_abstention("The fee is 1.5%.")


def test_extractive_llm_answers_with_citation():
    chunks = [Chunk("a#0", "a", "Cold rooms are kept between 2 and 8 degrees Celsius.")]
    ctx = build_context(BM25Retriever().index(chunks).search("cold room temperature", 1))
    answer = ExtractiveLLM().chat(answer_messages("What temperature are cold rooms kept at?", ctx.text))
    assert "2 and 8 degrees" in answer and answer.endswith("[S1]")


def test_extractive_llm_abstains_and_never_quotes_the_question():
    chunks = [Chunk("a#0", "a", "Northwind Freight bills customers monthly. Invoices list every shipment.")]
    ctx = build_context(BM25Retriever().index(chunks).search("Northwind Freight", 1))
    question = "What is the pet policy for Northwind Freight drivers?"
    answer = ExtractiveLLM().chat(answer_messages(question, ctx.text))
    assert answer == IDK
    assert "Question" not in ExtractiveLLM(min_overlap=0.0).chat(answer_messages(question, ctx.text))


def test_gemini_payload(monkeypatch):
    captured = {}

    def fake_post(url, payload, headers, **kw):
        captured.update(url=url, payload=payload, headers=headers)
        return {"candidates": [{"content": {"parts": [{"text": " ok "}]}}]}

    monkeypatch.setattr(llm_module, "_post_json", fake_post)
    client = GeminiClient(model="test-model", api_key="k")
    out = client.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    assert out == "ok"
    assert "test-model:generateContent" in captured["url"]
    assert captured["payload"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert captured["payload"]["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert captured["headers"] == {"x-goog-api-key": "k"}


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        GeminiClient()


def test_openai_compatible_payload(monkeypatch):
    captured = {}

    def fake_post(url, payload, headers, **kw):
        captured.update(url=url, payload=payload, headers=headers)
        return {"choices": [{"message": {"content": "answer"}}]}

    monkeypatch.setattr(llm_module, "_post_json", fake_post)
    client = OpenAICompatibleClient(model="m", base_url="http://localhost:11434/v1/", api_key="")
    assert client.chat([{"role": "user", "content": "q"}]) == "answer"
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert captured["headers"] == {}
    assert json.dumps(captured["payload"])  # serialisable
