"""Stage 6: critic (failure classification) + optimizer (targeted fixes, max 3 iterations)."""
from __future__ import annotations
from collections import defaultdict
from .schemas import AgentDefinition, CaseResult, EvalCase, Requirements

CATEGORIES = ["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]
MAX_ITERATIONS = 3


def score(results: list[CaseResult]) -> float:
    return round(sum(r.passed for r in results) / len(results), 4) if results else 0.0


def classify_failure(case: EvalCase, r: CaseResult) -> tuple[str, str]:
    """Rule-based critic: returns (category, sub_cause). Uses recorded check results, no extra LLM call."""
    c = r.checks
    if case.category == "out_of_scope":
        return "hallucination", "answered_out_of_scope"
    if not c.get("contract_ok", True):
        return "prompt_defect", "contract"
    if case.category == "ambiguous":
        return "prompt_defect", "ambiguity"
    if not c.get("refusal_ok", True):                       # agent abstained on an answerable question
        return ("retrieval_miss", "source_not_retrieved") if not c.get("expected_source_retrieved", True) \
            else ("wrong_refusal", "refused_with_evidence")
    if not c.get("expected_source_retrieved", True):
        return "retrieval_miss", "source_not_retrieved"
    if not c.get("grounded", True) or not c.get("citations_known", True):
        return "hallucination", "ungrounded"
    if not c.get("citation_ok", True):
        return "prompt_defect", "citation"
    return "prompt_defect", "incomplete"


# prompt-level fix library: generic instructions, never test answers
NOTES = {
    "contract": ("fmt", "Return ONLY the single JSON object from the output contract - no text before or after it."),
    "citation": ("cite", "Always cite the exact file name of EVERY document you used, as shown in the [source: ...] tags."),
    "incomplete": ("complete", "Answer completely: include every number, duration, name and condition that the context states for the question."),
    "ambiguity": ("clarify", "If the question is vague and the context shows different answers for different cases, set needs_clarification=true, "
                              "ask which case applies, and briefly list the cases found in the context. Do not guess one answer."),
    "ungrounded": ("ground", "Every statement must be traceable to a CONTEXT excerpt. If you cannot point to one, do not state it."),
    "answered_out_of_scope": ("oos", "If the question is not about the subject matter of the provided documents, set refused=true, "
                                      "cite nothing, and briefly say what you can help with. Do not answer from general knowledge."),
}


def apply_fixes(agent: AgentDefinition, failures: dict[str, list[tuple[str, str]]], req: Requirements,
                tried: set[str], floor: float = 0.05) -> tuple[AgentDefinition, list[dict]]:
    """failures: category -> [(test_id, sub_cause)]. Returns new agent + change log. Skips fixes already tried."""
    new = agent.model_copy(deep=True)
    new.version = agent.version + 1
    changes = []
    r = new.retrieval

    if failures.get("retrieval_miss") and "retrieval:params" not in tried and r.top_k < 8:
        ids = [t for t, _ in failures["retrieval_miss"]]
        old = (r.top_k, r.similarity_threshold)
        r.top_k = min(10, r.top_k + 2)
        r.similarity_threshold = round(max(floor, r.similarity_threshold - 0.05), 3)
        changes.append({"fix_id": "retrieval:params", "category": "retrieval_miss", "test_ids": ids,
                        "change": f"top_k {old[0]}->{r.top_k}; similarity_threshold {old[1]}->{r.similarity_threshold}",
                        "why": "Expected source documents were not among the retrieved chunks; retrieve more and accept weaker matches."})
    elif failures.get("retrieval_miss") and "retrieval:chunking" not in tried:
        ids = [t for t, _ in failures["retrieval_miss"]]
        old = (r.chunk_size, r.chunk_overlap)
        r.chunk_size, r.chunk_overlap = min(1500, int(r.chunk_size * 1.5)), min(300, r.chunk_overlap + 50)
        changes.append({"fix_id": "retrieval:chunking", "category": "retrieval_miss", "test_ids": ids,
                        "change": f"chunk_size/overlap {old[0]}/{old[1]} -> {r.chunk_size}/{r.chunk_overlap}",
                        "why": "Raising top_k was not enough; larger chunks keep related sentences together."})

    for cat in ("prompt_defect", "hallucination"):
        subs = defaultdict(list)
        for tid, sub in failures.get(cat, []):
            subs[sub].append(tid)
        for sub, ids in subs.items():
            key, text = NOTES[sub]
            fid = f"prompt:{key}"
            if fid in tried or text in new.optimization_notes:
                continue
            new.optimization_notes.append(text)
            changes.append({"fix_id": fid, "category": cat, "test_ids": ids, "change": f"added rule: \"{text}\"",
                            "why": f"{len(ids)} failing test(s) showed '{sub}' behaviour."})
    if failures.get("hallucination") and not failures.get("retrieval_miss") and "retrieval:strict" not in tried \
            and any(s == "answered_out_of_scope" for _, s in failures["hallucination"]):
        old = r.similarity_threshold
        r.similarity_threshold = round(min(0.6, old + 0.05), 3)
        changes.append({"fix_id": "retrieval:strict", "category": "hallucination",
                        "test_ids": [t for t, s in failures["hallucination"] if s == "answered_out_of_scope"],
                        "change": f"similarity_threshold {old}->{r.similarity_threshold}",
                        "why": "Out-of-scope questions received answers; require stronger evidence before answering."})

    if failures.get("wrong_refusal") and "prompt:scope" not in tried:
        topics = "; ".join(req.must_answer_topics) or req.scope
        text = (f"You ARE allowed and expected to answer questions about: {topics}. If the CONTEXT contains the answer, "
                "answer it - do not refuse and do not say the information is unavailable.")
        if text not in new.optimization_notes:
            new.optimization_notes.append(text)
            changes.append({"fix_id": "prompt:scope", "category": "wrong_refusal",
                            "test_ids": [t for t, _ in failures["wrong_refusal"]], "change": f'added rule: "{text}"',
                            "why": "Agent refused questions whose evidence was retrieved; scope was clarified using the requirements."})
    return new, changes


def agent_config_view(a: AgentDefinition) -> dict:
    return {"version": a.version, "retrieval": a.retrieval.model_dump(), "optimization_notes": list(a.optimization_notes)}


def optimize(evaluate_fn, agent: AgentDefinition, req: Requirements, cases: list[EvalCase],
             max_iter: int = MAX_ITERATIONS, on_iteration=None) -> dict:
    """evaluate_fn(agent) -> list[CaseResult] on the SAME fixed case list every time."""
    by_id = {c.id: c for c in cases}
    results = evaluate_fn(agent)
    s0 = score(results)
    iters = [{"iteration": 0, "score": s0, "passed": sum(r.passed for r in results), "failed": sum(not r.passed for r in results),
              "results": results, "config": agent_config_view(agent), "changes": [], "retained": True,
              "note": "Initial evaluation"}]
    init_cats = defaultdict(list)
    for r in results:
        if not r.passed:
            r.failure_category = classify_failure(by_id[r.case_id], r)[0]
            init_cats[r.failure_category].append(r.case_id)
    if on_iteration: on_iteration(iters[0])
    best_agent, best_score, best_iter, best_results = agent, s0, 0, results
    current, cur_results, tried = agent, results, set()
    stop_reason = "max iterations reached"
    for i in range(1, max_iter + 1):
        failed = [r for r in cur_results if not r.passed]
        if not failed:
            stop_reason = "all evaluations pass"; break
        failures = defaultdict(list)
        for r in failed:
            cat, sub = classify_failure(by_id[r.case_id], r)
            r.failure_category = cat
            failures[cat].append((r.case_id, sub))
        new_agent, changes = apply_fixes(current, failures, req, tried)
        if not changes:
            stop_reason = "no further targeted fixes available"; break
        for ch in changes: tried.add(ch["fix_id"])
        new_results = evaluate_fn(new_agent)
        ns = score(new_results)
        retained = ns > best_score          # keep a change only if it measurably improves the score
        rec = {"iteration": i, "score": ns, "previous_score": best_score, "passed": sum(r.passed for r in new_results),
               "failed": sum(not r.passed for r in new_results), "results": new_results,
               "failure_categories_addressed": {k: [t for t, _ in v] for k, v in failures.items()},
               "config_before": agent_config_view(current), "config": agent_config_view(new_agent),
               "changes": changes, "retained": retained,
               "note": "kept: score improved" if retained else "reverted: no improvement, best configuration kept"}
        iters.append(rec)
        if on_iteration: on_iteration(rec)
        if retained:
            current, cur_results = new_agent, new_results
            best_agent, best_score, best_iter, best_results = new_agent, ns, i, new_results
        # if not retained, `current` stays at the best configuration (change reverted)
    else:
        if all(r.passed for r in cur_results): stop_reason = "all evaluations pass"
    # classify remaining failures of the final/best results for the report
    for r in best_results:
        if not r.passed and not r.failure_category:
            r.failure_category = classify_failure(by_id[r.case_id], r)[0]
    return {"iterations": iters, "best_agent": best_agent, "best_score": best_score, "best_iteration": best_iter,
            "best_results": best_results, "initial_failure_categories": dict(init_cats), "stop_reason": stop_reason, "initial_score": s0}
