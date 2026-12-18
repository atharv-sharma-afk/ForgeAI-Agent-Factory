"""ForgeAI command line.
  python cli.py check
  python cli.py demo hr|procurement|unseen_it [--preview] [--model qwen2.5:7b]
  python cli.py build --brief "..." --docs a.pdf b.csv [--unattended] [--preview]
  python cli.py chat artifacts/<run_id>/agent
"""
import argparse, sys
from pathlib import Path
from forge.demos import DEMOS, demo_files
from forge.documents import load_documents
from forge.llm import OllamaLLM, LLMError
from forge.pipeline import Pipeline, report_markdown
from forge.retrieval import get_embedder
from forge.runner import AgentRunner
from forge.schemas import ModelConfig


def progress(stage, status, output=None):
    if status in ("running",) and isinstance(output, str):
        print(f"   ... {output}", end="\r")
    elif status != "running":
        print(f"[{status.upper():9}] {stage}")


def do_build(args, brief, files, run_name):
    llm = OllamaLLM(ModelConfig(model=args.model, timeout_s=args.timeout))
    pipe = Pipeline(llm, get_embedder(), progress=progress)
    try:
        pipe.check_ready()
        docs = load_documents(files)
        answers, unattended = [], args.unattended
        if not unattended:
            qs = pipe.get_questions(brief, docs)
            print(f"\nThe interviewer has {len(qs)} question(s). Press Enter to accept the default.\n")
            for q in qs:
                a = input(f"Q: {q.question}\n   [default: {q.default_answer}] > ").strip()
                answers.append({"question": q.question, "answer": a or q.default_answer})
        res = pipe.run(brief, docs, answers, unattended, args.preview, run_name)
    except (LLMError, ValueError) as e:
        print("\nERROR:", e); sys.exit(1)
    print("\n" + report_markdown(res["report"]))
    print("Artifacts saved in:", res["dir"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "demo"):
        p = sub.add_parser(name)
        if name == "demo": p.add_argument("which", choices=list(DEMOS))
        else:
            p.add_argument("--brief", required=True); p.add_argument("--docs", nargs="+", required=True)
        p.add_argument("--model", default="qwen2.5:3b"); p.add_argument("--timeout", type=int, default=180)
        p.add_argument("--unattended", action="store_true"); p.add_argument("--preview", action="store_true",
                                                                          help="8 cases only; NOT assignment-compliant")
    sub.add_parser("check").add_argument("--model", default="qwen2.5:3b")
    c = sub.add_parser("chat"); c.add_argument("agent_dir"); c.add_argument("--model", default="qwen2.5:3b")
    args = ap.parse_args()
    if args.cmd == "check":
        ok, msg = OllamaLLM(ModelConfig(model=args.model)).check(); print("OK" if ok else "NOT READY:", msg); sys.exit(0 if ok else 1)
    if args.cmd == "demo":
        do_build(args, DEMOS[args.which]["brief"], demo_files(args.which), args.which)
    elif args.cmd == "build":
        do_build(args, args.brief, args.docs, "custom")
    elif args.cmd == "chat":
        llm = OllamaLLM(ModelConfig(model=args.model))
        runner = AgentRunner.from_dir(args.agent_dir, llm, get_embedder())
        print(f"Chatting with {runner.agent.name} (tools: {runner.agent.tools}). Empty line to quit.")
        while (q := input("\nYou: ").strip()):
            r = runner.ask(q)
            print("Agent:", r.answer.answer, "\nSources:", r.answer.citations, "| tools:", [t['tool'] for t in r.tool_calls])


if __name__ == "__main__":
    main()
