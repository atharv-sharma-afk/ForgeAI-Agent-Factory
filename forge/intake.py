"""Stage 1-2: intake interviewer, requirements extraction, groundability guard."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel
from .documents import Document
from .llm import load_prompt
from .retrieval import Index
from .schemas import (ClarifyingQuestion, QuestionList, Requirements, GroundingItem, GroundabilityReport)

MAX_QUESTIONS = 5


def doc_summaries(docs: list[Document], n: int = 500) -> str:
    return "\n\n".join(f"### {d.name} ({d.kind}, {len(d.text)} chars)\n{d.text[:n]}" for d in docs)


def generate_questions(llm, brief: str, docs: list[Document]) -> list[ClarifyingQuestion]:
    p = load_prompt("intake_questions", brief=brief, doc_summaries=doc_summaries(docs), max_q=MAX_QUESTIONS)
    qs = llm.json("intake_questions", p, QuestionList).questions
    return [q for q in qs if q.question.strip()][:MAX_QUESTIONS]       # hard cap at 5


def extract_requirements(llm, brief: str, docs: list[Document], qa: list[dict], unattended: bool) -> Requirements:
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "(none)"
    mode = "unattended (document every assumption)" if unattended else "interactive"
    p = load_prompt("intake_requirements", brief=brief, qa=qa_text, mode=mode, doc_summaries=doc_summaries(docs))
    req = llm.json("intake_requirements", p, Requirements)
    if unattended and not req.assumptions:
        req.assumptions = ["Unattended mode: all unspecified details were inferred from the brief and documents."]
    return req


class _GroundLLM(BaseModel):
    status: Literal["supported", "partially_supported", "unsupported"]
    missing_information: str = ""


def check_groundability(llm, req: Requirements, docs: list[Document], embedder=None) -> GroundabilityReport:
    """Retrieval evidence + LLM audit, with a deterministic similarity floor so the LLM
    cannot silently turn an unsupported requirement into a 'supported' one."""
    idx = Index(docs, 500, 100, embedder)
    emb = idx.embedder
    items = []
    for cap in req.required_capabilities:
        hits = idx.search(cap, top_k=3, threshold=-1.0)
        evidence = [{"source": h.source, "excerpt": h.text[:400], "score": round(h.score, 3)} for h in hits]
        best = hits[0].score if hits else 0.0
        if best < emb.ground_low:
            items.append(GroundingItem(capability=cap, status="unsupported", best_similarity=round(best, 3),
                                       evidence=evidence, method="similarity floor",
                                       missing_information="No document passage is related to this capability."))
            continue
        ev_text = "\n\n".join(f"[{e['source']}]\n{e['excerpt']}" for e in evidence)
        v = llm.json("groundability", load_prompt("groundability", capability=cap, evidence=ev_text), _GroundLLM)
        status = v.status
        if status == "supported" and best < emb.ground_high:
            status = "partially_supported"       # weak retrieval evidence -> downgrade
        items.append(GroundingItem(capability=cap, status=status, best_similarity=round(best, 3), evidence=evidence,
                                   missing_information=v.missing_information, method="similarity + LLM audit"))
    return GroundabilityReport(items=items)
