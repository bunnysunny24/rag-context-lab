"""Tools an agent can call, plus a JSON tool-calling loop.

The protocol is plain JSON in the model's reply, so it works with any chat model,
including ones without native function calling:
    {"tool": "search_docs", "args": {"query": "late fee rate"}}
    {"final": "The late fee is 1.5% per 7 days [S1]."}
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from typing import Callable

from .context import build_context
from .llm import LLM
from .prompts import AGENT_SYSTEM
from .retrievers import Retriever

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic only (numbers, + - * / // % ** and brackets). Never eval()."""

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")

    return ev(ast.parse(expression.replace(",", ""), mode="eval"))


@dataclass
class Tool:
    name: str
    description: str
    params: dict
    fn: Callable[..., str]

    def spec(self) -> str:
        return f"- {self.name}({', '.join(f'{k}: {v}' for k, v in self.params.items())}): {self.description}"


def default_tools(retriever: Retriever, k: int = 3) -> list[Tool]:
    def search_docs(query: str) -> str:
        ctx = build_context(retriever.search(query, k))
        return ctx.text or "No matching sources."

    def calculator(expression: str) -> str:
        try:
            return str(round(safe_calculate(expression), 6))
        except Exception as e:  # report errors back to the model instead of crashing
            return f"error: {e}"

    return [
        Tool("search_docs", "Search the policy documents. Returns numbered sources [S#].", {"query": "string"}, search_docs),
        Tool("calculator", "Evaluate an arithmetic expression, e.g. '200 * 100'.", {"expression": "string"}, calculator),
    ]


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_action(text: str) -> dict:
    match = _JSON_RE.search(text)
    if not match:
        return {"final": text.strip()}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"final": text.strip()}


@dataclass
class AgentResult:
    answer: str
    steps: list[dict] = field(default_factory=list)


def run_agent(llm: LLM, question: str, tools: list[Tool], max_steps: int = 5) -> AgentResult:
    by_name = {t.name: t for t in tools}
    messages = [
        {"role": "system", "content": AGENT_SYSTEM.format(tools="\n".join(t.spec() for t in tools))},
        {"role": "user", "content": question},
    ]
    steps: list[dict] = []
    for _ in range(max_steps):
        reply = llm.chat(messages)
        action = parse_action(reply)
        if "final" in action:
            return AgentResult(str(action["final"]), steps)
        tool = by_name.get(action.get("tool", ""))
        if tool is None:
            observation = f"error: unknown tool {action.get('tool')!r}. Use one of {sorted(by_name)}."
        else:
            try:
                observation = tool.fn(**action.get("args", {}))
            except TypeError as e:
                observation = f"error: bad arguments: {e}"
        steps.append({"tool": action.get("tool"), "args": action.get("args", {}), "observation": observation})
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content": f"Tool result:\n{observation}"})
    return AgentResult("I don't know.", steps)
