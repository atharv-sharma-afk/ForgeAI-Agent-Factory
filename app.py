"""ForgeAI - Streamlit UI. Run:  streamlit run app.py"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from forge.demos import DEMOS, demo_files
from forge.documents import load_document, load_documents, DocumentError
from forge.llm import OllamaLLM, LLMError
from forge.pipeline import Pipeline, STAGES, ARTIFACTS, zip_run
from forge.retrieval import get_embedder
from forge.runner import AgentRunner
from forge.schemas import ModelConfig

st.set_page_config(page_title="ForgeAI", page_icon="🛠️", layout="wide")
st.markdown("""<style>
.stApp{background:#f7f9fc} h1,h2,h3{color:#1f3a5f} div[data-testid="stMetric"]{background:#fff;border:1px solid #dbe4f0;
border-radius:10px;padding:12px} .stButton>button[kind="primary"]{background:#1f6feb;border:none}
</style>""", unsafe_allow_html=True)
ICON = {"pending": "⚪", "running": "🔵", "completed": "✅", "failed": "❌"}

S = st.session_state
for k, v in {"brief": "", "brief_widget": "", "docs": [], "doc_label": "", "questions": None, "status": {k: "pending" for k, _ in STAGES},
             "outputs": {}, "result": None, "chat": [], "runner": None, "runner_key": None, "msg": ""}.items():
    S.setdefault(k, v)


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def embedder():
    return get_embedder()


def load_demo(key):
    try:
        S.docs = load_documents(demo_files(key)); S.brief = DEMOS[key]["brief"]; S.doc_label = DEMOS[key]["title"]
        S.brief_widget = S.brief; S.questions = None
    except DocumentError as e:
        st.error(str(e))


st.title("🛠️ ForgeAI — The Agent That Builds Agents")
st.caption("Brief + documents → requirements → groundability → agent → tests → judge → optimizer → report → runnable agent")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["1 · Build Agent", "2 · Factory Pipeline", "3 · Evaluation Dashboard", "4 · Test Your Agent", "5 · Reports & Artifacts"])

# ---------------------------------------------------------------- 1 BUILD
with tab1:
    if embedder().name.startswith("hashing"):
        st.warning("sentence-transformers is not installed/available: using the weak hashing fallback embedder. "
                   "Run `pip install sentence-transformers` for real runs.")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Brief and documents")
        b1, b2, b3 = st.columns(3)
        if b1.button("Load HR demo"): load_demo("hr")
        if b2.button("Load procurement demo"): load_demo("procurement")
        if b3.button("Load unseen-IT demo"): load_demo("unseen_it")
        S.brief = st.text_area("Brief (one paragraph)", height=130, key="brief_widget")
        up = st.file_uploader("Upload documents (PDF, CSV, TXT)", type=["pdf", "csv", "txt"], accept_multiple_files=True)
        if up:
            try:
                S.docs = [load_document(name=f.name, data=f.getvalue()) for f in up]; S.doc_label = "uploaded files"
            except DocumentError as e:
                st.error(str(e)); S.docs = []
        if S.docs:
            st.success(f"{len(S.docs)} document(s) ready ({S.doc_label}): " + ", ".join(d.name for d in S.docs))
            for d in S.docs:
                for w in d.warnings: st.warning(f"{d.name}: {w}")
    with c2:
        st.subheader("Model configuration")
        model = st.selectbox("Ollama model", ["qwen2.5:3b", "qwen2.5:7b"], help="3B is fast; 7B is more accurate but slower.")
        custom = st.text_input("…or custom model tag", "")
        timeout = st.number_input("Request timeout (s)", 30, 900, 180)
        unattended = st.checkbox("Unattended mode (no questions; assumptions are documented)", value=False)
        preview = st.checkbox("Quick preview (8 cases) — NOT assignment-compliant", value=False)
        cfg = ModelConfig(model=custom.strip() or model, timeout_s=int(timeout))

    def make_pipeline():
        llm = OllamaLLM(cfg)
        def cb(stage, status, output=None):
            if status == "running" and isinstance(output, str):
                S.msg = f"{stage}: {output}"; prog.info(S.msg); return
            S.status[stage] = status
            if output is not None: S.outputs[stage] = output
            prog.info(" | ".join(f"{ICON[S.status[k]]} {n}" for k, n in STAGES))
        return Pipeline(llm, embedder(), progress=cb), llm

    def run_factory(answers):
        S.status = {k: "pending" for k, _ in STAGES}; S.outputs = {}
        pipe, llm = make_pipeline()
        try:
            pipe.check_ready()
            S.result = pipe.run(S.brief, S.docs, answers, unattended, preview, run_name="ui")
            S.questions = None; S.runner = None
            prog.success("Factory finished. See the Dashboard, Test Your Agent and Reports tabs.")
        except (LLMError, ValueError, RuntimeError) as e:
            prog.error(f"Factory stopped: {e}")

    prog = st.empty()
    if st.button("🚀 Build Agent", type="primary", disabled=not (S.brief.strip() and S.docs)):
        if unattended:
            run_factory([])
        else:
            pipe, _ = make_pipeline()
            try:
                pipe.check_ready()
                with st.spinner("Interviewer is reading your documents…"):
                    S.questions = pipe.get_questions(S.brief, S.docs)
            except (LLMError, ValueError) as e:
                st.error(str(e))
    if S.questions is not None:
        st.subheader("Clarifying questions (max 5)")
        st.caption("Leave the default to accept it.")
        with st.form("qa"):
            ans = [st.text_input(q.question, value=q.default_answer, key=f"q{i}") for i, q in enumerate(S.questions)]
            go = st.form_submit_button("Continue with these answers", type="primary")
        if go:
            run_factory([{"question": q.question, "answer": a or q.default_answer} for q, a in zip(S.questions, ans)])

# ---------------------------------------------------------------- 2 PIPELINE
with tab2:
    st.subheader("Factory pipeline")
    for key, name in STAGES:
        st.markdown(f"**{ICON[S.status[key]]} {name}** — {S.status[key]}")
        if key in S.outputs:
            with st.expander(f"Output: {name}"):
                out = S.outputs[key]
                if key == "report": st.markdown(__import__("forge.pipeline", fromlist=["x"]).report_markdown(out))
                else: st.json(out, expanded=False)

# ---------------------------------------------------------------- 3 DASHBOARD
with tab3:
    r = S.result
    if not r: st.info("Run the factory to see results.")
    else:
        rep = r["report"]
        if rep["preview_warning"]: st.warning(rep["preview_warning"])
        m = st.columns(4)
        m[0].metric("Initial score", f"{rep['initial_score']:.0%}")
        m[1].metric("Final score", f"{rep['final_score']:.0%}", f"{(rep['final_score'] - rep['initial_score']) * 100:+.0f} pts")
        m[2].metric("Tests passed", rep["tests_passed"]); m[3].metric("Tests failed", rep["tests_failed"])
        st.caption(f"Stopped because: {rep['stop_reason']} · best iteration: {rep['best_iteration']} · uncertain judgments: {rep['uncertain_judgments']}")
        a, b = st.columns(2)
        a.markdown("**Score by iteration**")
        a.line_chart(pd.DataFrame({"score": [i["score"] for i in rep["iterations"]]}, index=[f"iter {i['iteration']}" for i in rep["iterations"]]))
        b.markdown("**Failure categories (initial run)**")
        fc = rep["failure_categories_initial"]
        if fc: b.bar_chart(pd.Series({k: len(v) for k, v in fc.items()}))
        else: b.write("No failures in the initial run.")
        it_no = st.selectbox("Results of iteration", [i["iteration"] for i in rep["iterations"]], index=rep["best_iteration"])
        results = r["optimization"]["iterations"][it_no]["results"]
        st.dataframe(pd.DataFrame([{"id": x.case_id, "category": x.category, "passed": x.passed, "failure": x.failure_category or "",
                                    "uncertain": x.uncertain, "question": x.question, "explanation": x.explanation} for x in results]),
                     width="stretch", hide_index=True)
        st.markdown("**Category performance (final)**")
        st.dataframe(pd.DataFrame(rep["category_performance_final"]).T, width="stretch")
        st.markdown("**Optimization history**")
        for it in rep["iterations"]:
            if it["iteration"] == 0: continue
            with st.expander(f"Iteration {it['iteration']}: {it['score']:.0%} — {it['note']}"):
                for ch in it["changes"]: st.markdown(f"- `{ch['category']}` {ch['test_ids']}: {ch['change']}  \n  *{ch['why']}*")
        st.markdown("**Remaining failures**")
        if not rep["remaining_failures"]: st.write("None on this run (small generated set — not a proof of correctness).")
        for f in rep["remaining_failures"]: st.markdown(f"- **{f['id']}** ({f['failure_type']}): {f['question']}  \n  {f['explanation']}")

# ---------------------------------------------------------------- 4 CHAT
with tab4:
    st.subheader("Test your agent")
    dirs = sorted([p.parent for p in ARTIFACTS.glob("*/agent/agent_definition.json")], reverse=True)
    opts = {p.parent.name: str(p) for p in dirs}
    if not opts: st.info("No generated agents yet.")
    else:
        names = list(opts)
        default = names.index(Path(S.result["dir"]).name) if S.result and Path(S.result["dir"]).name in names else 0
        pick = st.selectbox("Agent (loaded from artifacts/<run>/agent)", names, index=default)
        if S.runner_key != (pick, cfg.model):
            try:
                S.runner = AgentRunner.from_dir(Path(opts[pick]), OllamaLLM(cfg), embedder()); S.runner_key = (pick, cfg.model); S.chat = []
            except Exception as e:
                st.error(f"Could not load agent: {e}"); S.runner = None
        if S.runner:
            ag = S.runner.agent
            st.caption(f"**{ag.name}** — {ag.description} · tools: {ag.tools or 'none'} · top_k={ag.retrieval.top_k}, threshold={ag.retrieval.similarity_threshold}")
            for m in S.chat:
                with st.chat_message(m["role"]):
                    st.write(m["content"])
                    if m.get("meta"):
                        mt = m["meta"]
                        st.caption("Sources: " + (", ".join(mt["citations"]) or "none") + (" · refused" if mt["refused"] else ""))
                        if mt["tools"]: st.json(mt["tools"], expanded=False)
                        with st.expander("Retrieved excerpts"):
                            for h in mt["hits"]: st.markdown(f"**{h['source']}** (similarity {h['score']:.2f})\n\n> {h['text'][:500]}")
            q = st.chat_input("Ask the agent a question")
            if q:
                S.chat.append({"role": "user", "content": q})
                try:
                    with st.spinner("Thinking…"):
                        resp = S.runner.ask(q)
                    S.chat.append({"role": "assistant", "content": resp.answer.answer, "meta": {
                        "citations": resp.answer.citations, "refused": resp.answer.refused or resp.answer.info_unavailable,
                        "tools": resp.tool_calls, "hits": [{"source": h.source, "score": h.score, "text": h.text} for h in resp.hits]}})
                except LLMError as e:
                    S.chat.append({"role": "assistant", "content": f"Error: {e}"})
                st.rerun()

# ---------------------------------------------------------------- 5 REPORTS
with tab5:
    st.subheader("Reports and artifacts")
    runs = sorted([p for p in ARTIFACTS.iterdir() if p.is_dir()], reverse=True) if ARTIFACTS.exists() else []
    if not runs: st.info("No runs yet.")
    else:
        names = [p.name for p in runs]
        pick = st.selectbox("Run", names, key="runpick")
        d = ARTIFACTS / pick
        files = ["requirements.json", "groundability_report.json", "agent_definition.json", "eval_dataset.json",
                 "eval_rejected_cases.json", "eval_generation_prompts.json", "iteration_log.json", "report.md", "report.json"]
        files += sorted(f.name for f in d.glob("eval_results_iter*.json"))
        for f in files:
            if (d / f).exists():
                with st.expander(f):
                    txt = (d / f).read_text(encoding="utf-8")
                    st.markdown(txt) if f.endswith(".md") else st.code(txt[:20000], language="json")
                    st.download_button(f"Download {f}", txt, file_name=f, key=f"dl_{pick}_{f}")
        z = zip_run(d)
        st.download_button("⬇ Download complete run (ZIP)", z.read_bytes(), file_name=z.name, key=f"zip_{pick}")
