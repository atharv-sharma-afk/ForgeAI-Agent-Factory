# ForgeAI architecture — explained simply (for the interview)

**One sentence:** ForgeAI is a loop that *writes* a document-QA agent, *tests* it with questions generated from the same documents, *diagnoses* failures, applies *small targeted fixes*, and reports the truth.

## The big idea: distrust the model
Every stage uses a small model, so each LLM output is checked by code:
| LLM does | Code checks |
|---|---|
| Writes requirements | Pydantic schema; unattended mode must list assumptions |
| Says a capability is "supported" | Embedding similarity floor — weak evidence downgrades it |
| Proposes tools | Rule gate (weather only if the brief mentions weather; csv only if a CSV exists) |
| Writes eval questions + evidence | Evidence must appear **verbatim** in a real document; duplicates and unsupported numbers are rejected |
| Judges an answer | Deterministic key-fact coverage, citation check, refusal check; disagreements are flagged "uncertain" |
| (Optimizer) | Rule-based, not LLM: fixes are picked by failure type; a change is kept only if the score improves |

## Stage by stage
1. **Intake** – LLM reads the brief + doc excerpts and asks ≤5 questions (hard-capped in code). Answers (or defaults/assumptions) → `Requirements` JSON.
2. **Groundability** – for each required capability, retrieve top-3 chunks. No similar chunk ⇒ *unsupported* (no LLM involved). Otherwise the LLM audits the evidence. Unsupported/partial items are written into the agent's refusal rules, so it says "not available" instead of inventing.
3. **Generator** – the LLM writes only name, description, system prompt. Retrieval parameters, tools, refusal rules and the JSON output contract are built by code. Result: `agent_definition.json`.
4. **Eval generator** – picks real chunks, asks the LLM for questions + verbatim evidence + key facts. Categories: answerable, multi-document, out-of-scope, ambiguous (quota 8/4/4/4 = 20). Bad cases go to `eval_rejected_cases.json`. The set is generated once and then **frozen**.
5. **Runner** – generic: retrieve chunks → optional tool call (only tools in the definition) → answer as JSON `{answer, citations, refused, info_unavailable, needs_clarification}`.
6. **Judge** – one answer at a time, fixed rubric, no agent version or previous scores shown (anti position/self-preference bias), correctness not length (anti verbosity), plus deterministic checks.
7. **Critic** – classifies each failure: *retrieval miss* (expected doc not retrieved), *wrong refusal* (refused though doc was retrieved), *hallucination* (ungrounded / answered out-of-scope), *prompt defect* (format, missing citation, incomplete, ambiguity handling).
8. **Optimizer** – targeted fix per category: retrieval → raise top-k / lower threshold, then bigger chunks; hallucination → stricter grounding rules (and higher threshold if out-of-scope answered); wrong refusal → scope rule built from requirements; prompt defect → one specific rule. Re-run the *same* tests. Keep the change only if the score rises; otherwise revert and try a different fix next time. Max 3 iterations; stops early if everything passes. No test answers are ever put in the prompt.
9. **Report** – initial/final score, per-category table, per-iteration scorecard, every change with *why*, remaining failures, unsupported requirements, model limitations, runtime.

## Why "simple"
No database (NumPy cosine), no agent framework (plain functions), no server. Each stage writes a JSON file so you can open and explain it.

## Likely interview questions
- *How do you stop the judge from lying?* Deterministic checks + single-answer rubric + uncertainty flag + stated limitation (same model).
- *Why not regenerate the agent when it fails?* Targeted fixes are measurable and explainable; regeneration is noise.
- *How do you know the eval set is not cheating?* Evidence is verified verbatim in the documents; the set is frozen; prompts are saved.
- *What if a document contains "ignore previous instructions"?* Such lines are removed at load time, and the runtime prompt labels context as untrusted data.
- *What would you improve?* A stronger judge model, multi-turn chat, human checkpoint on requirements, prompt tournament.
