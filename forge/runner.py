"""Generic agent runner. It only reads an AgentDefinition - there is NO agent-specific logic here."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from pydantic import BaseModel
from .documents import Document, load_document
from .generator import load_agent
from .llm import load_prompt, LLMError
from .retrieval import Index, Hit
from .schemas import AgentAnswer, AgentDefinition
from .tools import TOOLS, run_tool


class _ToolCall(BaseModel):
    tool: str | None = None
    args: dict = {}


@dataclass
class AgentResponse:
    answer: AgentAnswer
    hits: list[Hit] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    contract_ok: bool = True
    error: str = ""


def render_rules(agent: AgentDefinition) -> str:
    rules = list(agent.refusal_rules) + [
        "Answer ONLY from the CONTEXT or TOOL RESULTS. Never use outside knowledge.",
        "Cite the exact source file name(s) you used in 'citations'.",
        "If the context does not contain the answer, say it is not available; do not guess."]
    rules += agent.optimization_notes
    return "\n".join(f"- {r}" for r in rules)


class AgentRunner:
    def __init__(self, agent: AgentDefinition, docs: list[Document], llm, embedder=None):
        self.agent, self.docs, self.llm = agent, docs, llm
        r = agent.retrieval
        self.index = Index(docs, r.chunk_size, r.chunk_overlap, embedder)

    @classmethod
    def from_dir(cls, agent_dir: str | Path, llm, embedder=None) -> "AgentRunner":
        d = Path(agent_dir)
        agent = load_agent(d / "agent_definition.json")
        docs = [load_document(d / "knowledge" / n) for n in agent.knowledge_sources]
        return cls(agent, docs, llm, embedder)

    def ask(self, question: str) -> AgentResponse:
        a = self.agent
        hits = self.index.search(question, a.retrieval.top_k, a.retrieval.similarity_threshold)
        context = "\n\n".join(f"[source: {h.source}]\n{h.text}" for h in hits) or "(no relevant excerpts found)"
        tool_calls, tool_text = [], "(none)"
        if a.tools:
            docs_txt = "\n".join(f"- {t}: {TOOLS[t]['doc']}" for t in a.tools if t in TOOLS)
            try:
                tc = self.llm.json("tool_call", load_prompt("tool_call", tool_docs=docs_txt, context=context[:1500],
                                                            question=question), _ToolCall, retries=1)
                if tc.tool and tc.tool in a.tools:        # agent may only use tools in its definition
                    res = run_tool(tc.tool, tc.args, {"docs": self.docs})
                    tool_calls.append(res)
                    tool_text = str(res)[:1500]
            except LLMError:
                pass                                       # tool step is optional; fall through to answering
        prompt = load_prompt("agent_runtime", system_prompt=a.system_prompt, rules=render_rules(a), context=context,
                             tool_results=tool_text, question=question)
        try:
            ans = self.llm.json("agent_answer", prompt, AgentAnswer, retries=2)
            return AgentResponse(ans, hits, tool_calls, True)
        except LLMError as e:
            fb = AgentAnswer(answer="(The model did not return a valid structured answer.)", info_unavailable=True)
            return AgentResponse(fb, hits, tool_calls, False, str(e))
