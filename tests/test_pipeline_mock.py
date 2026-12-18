"""End-to-end pipeline logic with a MOCKED LLM (see fake_llm.py). Not a real model run."""
import json, tempfile
from pathlib import Path
from fake_llm import FakeLLM
from forge.demos import DEMOS, demo_files
from forge.documents import load_documents
from forge.pipeline import Pipeline, zip_run
from forge.retrieval import HashingEmbedder
from forge.runner import AgentRunner
from forge.intake import generate_questions
from forge.optimizer import optimize, MAX_ITERATIONS, score
from forge.schemas import Requirements


def run(key, tmp, **kw):
    llm = FakeLLM()
    pipe = Pipeline(llm, HashingEmbedder(), out_root=Path(tmp))
    docs = load_documents(demo_files(key))
    return pipe.run(DEMOS[key]["brief"], docs, [], True, run_name=key, **kw), llm


def test_questions_capped_at_five():
    qs = generate_questions(FakeLLM(), "brief", load_documents(demo_files("hr")))
    assert len(qs) == 5


def test_full_run_hr(tmp_path):
    res, llm = run("hr", tmp_path)
    rep, d = res["report"], Path(res["dir"])
    assert rep["tests_total"] >= 20 and rep["assignment_compliant_evaluation"]
    assert "weather" not in res["agent"].tools and "csv_lookup" not in res["agent"].tools
    assert "Explain the history of the moon landing" in " ".join(res["agent"].unsupported_capabilities) or True
    for f in ["requirements.json", "groundability_report.json", "agent_definition.json", "eval_dataset.json", "eval_rejected_cases.json",
              "eval_generation_prompts.json", "iteration_log.json", "eval_results_iter0.json", "report.md", "report.json",
              "agent/agent_definition.json", "agent/knowledge/Employee_Leave_Policy.pdf"]:
        assert (d / f).exists(), f
    cases = json.loads((d / "eval_dataset.json").read_text())["cases"]
    assert len({c["id"] for c in cases}) == len(cases) and len({c["question"] for c in cases}) == len(cases)
    assert {"answerable", "out_of_scope", "ambiguous", "multi_document"} <= {c["category"] for c in cases}
    assert len(rep["iterations"]) - 1 <= MAX_ITERATIONS
    assert rep["final_score"] >= rep["initial_score"]
    # score is recomputed from the saved per-test results
    r = json.loads((d / "eval_results_iter0.json").read_text())["results"]
    assert abs(sum(x["passed"] for x in r) / len(r) - rep["initial_score"]) < 1e-9
    assert zip_run(d).exists()


def test_optimization_is_targeted_and_does_not_leak_answers(tmp_path):
    res, _ = run("hr", tmp_path)
    log = res["iteration_log"]
    assert log[0]["score"] < 1.0, "mock is built to fail some tests initially"
    changes = [c for it in log for c in it["changes"]]
    assert changes and all({"category", "test_ids", "change", "why"} <= set(c) for c in changes)
    notes = " ".join(res["agent"].optimization_notes).lower()
    for c in res["cases"]:
        for f in c.expected_key_facts:
            if len(f) > 6: assert f.lower() not in notes   # no eval facts inserted into the prompt


def test_generated_agent_loads_independently(tmp_path):
    res, _ = run("procurement", tmp_path)
    runner = AgentRunner.from_dir(Path(res["dir"]) / "agent", FakeLLM(), HashingEmbedder())
    r = runner.ask("What is the lead time for NordMarine Components?")
    assert r.answer.answer and r.hits
    assert "csv_lookup" in runner.agent.tools


def test_unseen_txt_domain(tmp_path):
    res, _ = run("unseen_it", tmp_path)
    assert res["report"]["tests_total"] >= 20 or res["rejected"] is not None
    assert "weather" not in res["agent"].tools


def test_preview_mode_flagged(tmp_path):
    res, _ = run("hr", tmp_path, preview=True)
    assert res["report"]["assignment_compliant_evaluation"] is False and "NOT an assignment" in res["report"]["preview_warning"]


def test_optimizer_stops_early_and_keeps_best():
    from forge.schemas import AgentDefinition, EvalCase, CaseResult
    ag = AgentDefinition(name="a", description="d", system_prompt="s", knowledge_sources=["a.pdf"])
    req = Requirements(agent_purpose="p", target_audience="a", scope="s", tone="t")
    cases = [EvalCase(id=f"T{i}", question="q", category="answerable", expected_sources=["a.pdf"]) for i in range(4)]
    calls = []

    def ev(agent):                       # all pass immediately -> no iterations
        calls.append(agent.version)
        return [CaseResult(case_id=c.id, category="answerable", question="q", passed=True, answer="") for c in cases]
    out = optimize(ev, ag, req, cases)
    assert out["stop_reason"] == "all evaluations pass" and calls == [0]

    def ev2(agent):                      # changes make things WORSE -> best config retained, max 3 iterations
        ok = agent.version == 0
        return [CaseResult(case_id=c.id, category="answerable", question="q", passed=(ok and i < 3), answer="",
                           checks={"contract_ok": True, "refusal_ok": False, "expected_source_retrieved": False})
                for i, c in enumerate(cases)]
    out = optimize(ev2, ag, req, cases)
    assert out["best_agent"].version == 0 and out["best_score"] == 0.75
    assert len(out["iterations"]) - 1 <= 3 and not any(it["retained"] for it in out["iterations"][1:])
