"""Prompt templates.

The answer prompt enforces three behaviours that the evaluation then measures:
grounding (answer only from the sources), citation (every claim cites [S#]), and
abstention (say "I don't know" when the sources do not contain the answer).
"""

ANSWER_SYSTEM = """You answer questions about Northwind Freight's operating policies.
Rules:
1. Use ONLY the numbered sources provided. Do not use outside knowledge.
2. Cite the source of every fact with its label, for example [S2].
3. If the sources do not contain the answer, reply exactly: I don't know.
4. Keep the answer to one or two sentences. Give numbers with their units."""

ANSWER_USER = """Sources:
{context}

Question: {question}
Answer:"""

AGENT_SYSTEM = """You are an assistant for Northwind Freight's policies with access to tools.
Call a tool by replying with ONLY a JSON object: {{"tool": "<name>", "args": {{...}}}}.
When you have enough information, reply with ONLY: {{"final": "<answer with [S#] citations>"}}.
Available tools:
{tools}"""

JUDGE_SYSTEM = """You are grading whether an answer is supported by its sources.
Reply with ONLY a JSON object: {"supported": true|false, "reason": "<one sentence>"}.
An answer is supported if every factual claim in it can be found in the sources."""

JUDGE_USER = """Sources:
{context}

Question: {question}
Answer: {answer}"""


def answer_messages(question: str, context: str) -> list[dict]:
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": ANSWER_USER.format(context=context, question=question)},
    ]


def judge_messages(question: str, context: str, answer: str) -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_USER.format(context=context, question=question, answer=answer)},
    ]
