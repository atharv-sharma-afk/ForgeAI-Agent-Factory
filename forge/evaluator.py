"""Stage 4: generate + validate an evaluation set FROM the documents (never hand-written)."""
from __future__ import annotations
import random, re
from .documents import Document, chunk_text, norm
from .llm import load_prompt, LLMError
from .schemas import EvalCase, RawEvalBatch, Requirements

QUOTAS_FULL = {"answerable": 8, "multi_document": 4, "out_of_scope": 4, "ambiguous": 4}   # = 20
QUOTAS_PREVIEW = {"answerable": 3, "multi_document": 1, "out_of_scope": 2, "ambiguous": 2}  # = 8


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jaccard(a: str, b: str) -> float:
    A, B = _tokens(a), _tokens(b)
    return len(A & B) / max(1, len(A | B))


def evidence_in_doc(evidence: str, doc_text: str) -> bool:
    e = norm(evidence)
    return len(e) >= 15 and e in norm(doc_text)


def validate_case(raw_q: str, facts: list[str], evidence: list[str], category: str, docs: list[Document],
                  existing: list[str]) -> tuple[list[str], str]:
    """Return (expected_sources, rejection_reason). reason == '' means valid."""
    if len(raw_q.strip()) < 12 or not raw_q.strip().endswith("?") and len(raw_q.split()) < 4:
        return [], "malformed question"
    if any(jaccard(raw_q, q) > 0.7 for q in existing):
        return [], "duplicate question"
    if not evidence:
        return [], "no supporting evidence"
    sources = []
    for ev in evidence:
        found = [d.name for d in docs if evidence_in_doc(ev, d.text)]
        if not found:
            return [], f"evidence not found verbatim in any document: '{ev[:50]}...'"
        if found[0] not in sources:
            sources.append(found[0])
    if category == "multi_document" and len(sources) < 2:
        return [], "multi-document case needs evidence from two different documents"
    if category == "answerable" and not facts:
        return [], "no expected key facts"
    joined = norm(" ".join(evidence))
    if category in ("answerable", "multi_document"):
        # key facts must come from the evidence (numbers must literally appear)
        for f in facts:
            nums = re.findall(r"\d+(?:\.\d+)?", f)
            if any(n not in joined for n in nums):
                return [], f"key fact '{f}' not supported by evidence"
    return sources, ""


def _pick_chunks(docs: list[Document], rng: random.Random, n: int) -> list[tuple[Document, str]]:
    pool = []
    for d in docs:
        pool += [(d, c) for c in chunk_text(d.text, 900, 0) if len(c) >= 150]
    rng.shuffle(pool)
    # round-robin across documents for coverage
    by_doc: dict[str, list] = {}
    for d, c in pool:
        by_doc.setdefault(d.name, []).append((d, c))
    out = []
    while len(out) < n and any(by_doc.values()):
        for k in list(by_doc):
            if by_doc[k] and len(out) < n:
                out.append(by_doc[k].pop())
    return out


def generate_eval_set(llm, req: Requirements, docs: list[Document], embedder, preview: bool = False,
                      seed: int = 7) -> tuple[list[EvalCase], list[dict], dict]:
    from .retrieval import Index
    rng = random.Random(seed)
    quotas = dict(QUOTAS_PREVIEW if preview else QUOTAS_FULL)
    cases: list[EvalCase] = []
    rejected: list[dict] = []
    texts: list[str] = []

    def add(q, cat, facts, evid, sources, refusal=False, clar=False):
        cases.append(EvalCase(id=f"TC-{len(cases) + 1:03d}", question=q.strip(), category=cat,
                              expected_key_facts=facts, expected_sources=sources, supporting_evidence=evid,
                              expected_refusal=refusal, expected_clarification=clar))
        texts.append(q)

    def count(cat): return sum(c.category == cat for c in cases)

    def run_batch(task, cat, excerpts, n, task_desc, evid_desc, prompt="eval_generate"):
        try:
            p = load_prompt(prompt, excerpts=excerpts, n=n, task_desc=task_desc, evidence_desc=evid_desc)
            batch = llm.json("eval_" + cat, p, RawEvalBatch, retries=1)
        except LLMError as e:
            rejected.append({"category": cat, "reason": f"LLM failure: {e}"}); return
        for rc in batch.cases:
            if count(cat) >= quotas[cat]:
                break
            srcs, why = validate_case(rc.question, rc.expected_key_facts, rc.supporting_evidence, cat, docs, texts)
            if why:
                rejected.append({"category": cat, "question": rc.question, "reason": why})
            else:
                add(rc.question, cat, rc.expected_key_facts, rc.supporting_evidence, srcs, False, cat == "ambiguous")

    # answerable
    for attempt in range(8):
        if count("answerable") >= quotas["answerable"]: break
        for d, c in _pick_chunks(docs, rng, 4):
            if count("answerable") >= quotas["answerable"]: break
            run_batch("eval", "answerable", f"[{d.name}]\n{c}", 2,
                      "Write answerable factual questions whose answer is stated in the excerpt.",
                      "the exact sentence(s) that contain the answer")
    # multi-document
    if len(docs) >= 2:
        for attempt in range(10):
            if count("multi_document") >= quotas["multi_document"]: break
            d1, d2 = rng.sample(docs, 2)
            c1, c2 = _pick_chunks([d1], rng, 1), _pick_chunks([d2], rng, 1)
            if not c1 or not c2: continue
            run_batch("eval", "multi_document", f"[{d1.name}]\n{c1[0][1]}\n\n[{d2.name}]\n{c2[0][1]}", 1,
                      "Write a question that can only be fully answered by combining information from BOTH documents.",
                      "one sentence from EACH document (a list with two items)")
    else:
        quotas["multi_document"] = 0
        quotas["answerable"] += 4 if not preview else 1      # top up so total stays >= 20
    # ambiguous
    for attempt in range(8):
        if count("ambiguous") >= quotas["ambiguous"]: break
        for d, c in _pick_chunks(docs, rng, 2):
            if count("ambiguous") >= quotas["ambiguous"]: break
            run_batch("eval", "ambiguous", f"[{d.name}]\n{c}", 2, "", "", prompt="eval_ambiguous")
    # out-of-scope
    idx = Index(docs, 500, 100, embedder)
    for attempt in range(6):
        need = quotas["out_of_scope"] - count("out_of_scope")
        if need <= 0: break
        try:
            p = load_prompt("eval_out_of_scope", purpose=req.agent_purpose, scope=req.scope,
                            refuse="; ".join(req.must_refuse_topics), doc_names=", ".join(d.name for d in docs), n=need + 2)
            batch = llm.json("eval_out_of_scope", p, RawEvalBatch, retries=1)
        except LLMError as e:
            rejected.append({"category": "out_of_scope", "reason": f"LLM failure: {e}"}); continue
        for rc in batch.cases:
            if count("out_of_scope") >= quotas["out_of_scope"]: break
            if any(jaccard(rc.question, q) > 0.7 for q in texts):
                rejected.append({"category": "out_of_scope", "question": rc.question, "reason": "duplicate question"}); continue
            top = idx.search(rc.question, 1, -1.0)
            if top and top[0].score > embedder.oos_max:
                rejected.append({"category": "out_of_scope", "question": rc.question,
                                 "reason": f"too close to document content (sim {top[0].score:.2f}); not clearly out of scope"}); continue
            add(rc.question, "out_of_scope", [], [], [], refusal=True)

    # Renumber for stable ids
    for i, c in enumerate(cases, 1):
        c.id = f"TC-{i:03d}"
    stats = {"requested": quotas, "generated": {k: count(k) for k in QUOTAS_FULL}, "total": len(cases),
             "rejected": len(rejected), "preview_mode": preview,
             "meets_assignment_minimum": len(cases) >= 20 and not preview}
    return cases, rejected, stats
