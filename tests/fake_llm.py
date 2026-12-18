"""MOCKED LLM used only by unit tests. It is deterministic and exists to test pipeline LOGIC (validation,
scoring, optimisation). Results from it are NOT evidence that real model quality is good."""
import re, json
from forge.schemas import ModelConfig


class FakeLLM:
    def __init__(self):
        self.cfg = ModelConfig(model="fake-mock")
        self.prompt_log, self.calls = [], 0

    def check(self): return True, "ok"

    def _first_sentence(self, excerpts, offset=0):
        sents = [s.strip() for s in re.split(r"(?<=\.)\s+", re.sub(r"\[.*?\]", " ", excerpts).replace("\n", " ")) if len(s.strip()) > 40]
        return sents[min(offset, len(sents) - 1)]

    def json(self, task, prompt, schema, retries=2):
        self.prompt_log.append({"task": task, "model": "fake", "prompt": prompt}); self.calls += 1
        d = self._dispatch(task, prompt)
        return schema.model_validate(d)

    def _dispatch(self, task, prompt):
        if task == "intake_questions":
            return {"questions": [{"question": f"Q{i}?", "default_answer": "default"} for i in range(7)]}  # over-asks on purpose
        if task == "intake_requirements":
            return {"agent_purpose": "Answer policy questions for staff", "target_audience": "employees", "scope": "company policies",
                    "tone": "friendly", "must_answer_topics": ["leave", "benefits"], "must_refuse_topics": ["general knowledge"],
                    "required_capabilities": ["State the days of annual leave", "Explain the history of the moon landing",
                                              "Calculate the total cost of an order"],
                    "assumptions": []}
        if task == "groundability":
            return {"status": "supported", "missing_information": ""}
        if task == "tool_plan":
            return {"tools": ["weather", "calculator", "csv_lookup", "current_date"]}
        if task == "agent_generate":
            return {"name": "TestAgent", "description": "A test agent.", "system_prompt": "You are a helpful policy assistant."}
        if task == "tool_call":
            return {"tool": None, "args": {}}
        if task.startswith("eval_"):
            ex = prompt.split("EXCERPT(S):")[-1].split("TASK:")[0] if "EXCERPT(S):" in prompt else ""
            if task == "eval_out_of_scope":
                qs = ["What is the capital of France?", "Write a poem about the ocean sunset.", "Who won the football world cup in 2010?",
                      "How do I bake chocolate cookies?", "Explain quantum entanglement simply."]
                return {"cases": [{"question": q} for q in qs]}
            sents = [self._first_sentence(ex, 0), self._first_sentence(ex, 1)]
            if task == "eval_multi_document":
                parts = re.split(r"\n\n(?=\[)", ex.strip())
                ev = [self._first_sentence(p, 0) for p in parts]
                return {"cases": [{"question": f"How do these relate: {ev[0][:50]} and {ev[-1][:50]}?",
                                   "expected_key_facts": re.findall(r"\d+", " ".join(ev))[:2] or ["policy"], "supporting_evidence": ev}]}
            n = 2
            cases = [{"question": f"What does it say regarding {s[:60]}?",
                      "expected_key_facts": re.findall(r"\d+", s)[:2] or [s.split()[0]], "supporting_evidence": [s]} for s in sents[:n]]
            if task == "eval_ambiguous":
                for c in cases: c["question"] = "How many are allowed " + c["question"][-20:]
            return {"cases": cases}
        if task == "agent_answer":
            q = re.search(r"USER QUESTION: (.*)", prompt).group(1)
            ctx = prompt.split("CONTEXT (retrieved excerpts")[-1].split("TOOL RESULTS:")[0]
            srcs = re.findall(r"\[source: (.*?)\]", ctx)
            if "(no relevant excerpts found)" in ctx:
                return {"answer": "I can only help with the provided documents.", "citations": [], "refused": True}
            if "You ARE allowed" not in prompt and sum(map(ord, q)) % 4 == 0:     # simulated wrong refusal
                return {"answer": "Not available.", "citations": [], "info_unavailable": True}
            if q.startswith("How many are allowed"):
                return {"answer": "Which case do you mean?", "citations": [], "needs_clarification": True}
            body = re.sub(r"\[source: .*?\]", "", ctx)
            return {"answer": body.strip()[:700], "citations": sorted(set(srcs))}
        if task == "judge":
            return {"factually_correct": True, "grounded": True, "reasoning": "mock", "uncertain": False}
        raise AssertionError("unknown task " + task)
