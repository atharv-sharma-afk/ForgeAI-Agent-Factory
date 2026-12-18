"""Stage 5: judge = deterministic checks + single-answer LLM rubric grading.

Bias defences: (1) one answer at a time, no pairwise comparison -> no position bias;
(2) judge never sees agent version or earlier scores; (3) rubric asks for factual correctness, not length -> verbosity;
(4) deterministic key-fact coverage, citation and refusal checks that don't depend on the LLM;
(5) evidence quote required; (6) uncertain verdicts are flagged. Self-preference remains a known limitation
(same small model generates and judges) and is reported."""
from __future__ import annotations
import re
from .documents import norm
from .llm import load_prompt, LLMError
from .runner import AgentResponse
from .schemas import AgentDefinition, CaseResult, EvalCase, JudgeVerdict

RUBRICS = {
    "answerable": "factually_correct = the answer conveys the key facts without contradicting the reference. "
                  "grounded = every claim in the answer is supported by the retrieved context or reference.",
    "multi_document": "factually_correct = the answer combines the key facts from BOTH documents correctly. "
                      "grounded = every claim is supported by the retrieved context or reference.",
    "ambiguous": "factually_correct = the answer EITHER asks a clarifying question OR lays out the different cases correctly "
                 "instead of guessing a single answer. grounded = any facts stated are supported by the context.",
}


def fact_coverage(facts: list[str], answer: str) -> float:
    """Fraction of expected key facts present in the answer (token recall >= 0.8, numbers must match exactly)."""
    if not facts:
        return 1.0
    ans_tokens = set(re.findall(r"[a-z0-9\.]+", norm(answer).replace(",", "")))
    hit = 0
    for f in facts:
        toks = [t.strip(".") for t in re.findall(r"[a-z0-9\.]+", norm(f).replace(",", "")) if t.strip(".")]
        if not toks:
            continue
        nums = [t for t in toks if re.fullmatch(r"\d+(\.\d+)?", t)]
        if nums and not all(n in {a.strip(".") for a in ans_tokens} for n in nums):
            continue
        rec = sum(t in {a.strip(".") for a in ans_tokens} for t in toks) / len(toks)
        hit += rec >= 0.8
    return hit / len(facts)


def judge_case(llm, agent: AgentDefinition, case: EvalCase, resp: AgentResponse) -> CaseResult:
    a = resp.answer
    retrieved = sorted({h.source for h in resp.hits})
    known = set(agent.knowledge_sources)
    abstained = a.refused or a.info_unavailable
    checks = {"contract_ok": resp.contract_ok}
    notes = []
    checks["citations_known"] = all(c in known for c in a.citations)
    checks["expected_source_retrieved"] = all(s in retrieved for s in case.expected_sources) if case.expected_sources else True
    uncertain = False

    if case.category == "out_of_scope":
        checks["refusal_ok"] = abstained
        passed = resp.contract_ok and abstained
        notes.append("Correctly refused / declined." if abstained else "Answered a question that should have been refused.")
        verdict = None
    else:
        cites = set(a.citations)
        need = set(case.expected_sources)
        checks["citation_ok"] = checks["citations_known"] and (
            True if case.category == "ambiguous" else (need <= cites if case.category == "multi_document" else bool(need & cites)))
        checks["refusal_ok"] = (not abstained) if case.category != "ambiguous" else not a.refused
        checks["facts_coverage"] = round(fact_coverage(case.expected_key_facts, a.answer), 2)
        verdict = None
        if not abstained or case.category == "ambiguous":
            try:
                p = load_prompt("judge", category=case.category, question=case.question,
                                facts="; ".join(case.expected_key_facts), evidence=" | ".join(case.supporting_evidence),
                                context="\n".join(f"[{h.source}] {h.text[:400]}" for h in resp.hits[:4]) or "(none)",
                                answer=a.answer, rubric=RUBRICS[case.category])
                verdict = llm.json("judge", p, JudgeVerdict, retries=1)
            except LLMError as e:
                notes.append(f"Judge LLM failed ({e}); deterministic checks only."); uncertain = True
        if verdict:
            uncertain = uncertain or verdict.uncertain
            checks["llm_correct"], checks["llm_grounded"] = verdict.factually_correct, verdict.grounded
            notes.append("Judge: " + verdict.reasoning + (f' Evidence: "{verdict.evidence_quote}"' if verdict.evidence_quote else ""))

        if case.category == "ambiguous":
            handled = a.needs_clarification or (verdict.factually_correct if verdict else False)
            checks["factual_ok"] = handled
            checks["grounded"] = verdict.grounded if verdict else True
        else:
            cov = checks["facts_coverage"]
            llm_ok = verdict.factually_correct if verdict else None
            if llm_ok is None:
                factual = cov >= 0.8 and not abstained
            elif llm_ok and cov >= 0.5:
                factual = True
            elif not llm_ok and cov >= 1.0:
                factual, uncertain = True, True            # deterministic evidence outweighs LLM; flag disagreement
                notes.append("LLM judge disagreed with full key-fact coverage; deterministic check used.")
            else:
                factual = False
                if llm_ok and cov < 0.5:
                    uncertain = True; notes.append("LLM said correct but key-fact coverage is low; failed.")
            checks["factual_ok"] = factual
            checks["grounded"] = verdict.grounded if verdict else (not abstained)
        passed = all([resp.contract_ok, checks["refusal_ok"], checks.get("citation_ok", True),
                      checks["factual_ok"], checks["grounded"]])
        if not checks["refusal_ok"] and case.category != "ambiguous":
            notes.append("Agent declined a question that its documents can answer.")
        if not checks.get("citation_ok", True):
            notes.append(f"Citation check failed (cited {a.citations}, expected {case.expected_sources}).")
    if not resp.contract_ok:
        notes.append("Output contract violated: " + resp.error[:120])
    return CaseResult(case_id=case.id, category=case.category, question=case.question, passed=bool(passed),
                      answer=a.answer, citations=a.citations, retrieved_sources=retrieved, refused=abstained,
                      checks=checks, explanation=" ".join(notes), uncertain=uncertain)
