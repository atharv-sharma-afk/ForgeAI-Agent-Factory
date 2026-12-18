# Demo video script (4–6 minutes)

**Before recording:** Ollama running, `qwen2.5:3b` pulled, `python -m pytest -q` green, app started (`run_app_windows.bat`).
Do a dry run first. For a smooth video, **pre-run both demos with the CLI** (`python cli.py demo hr --unattended`, same for procurement) so
their artifacts exist, then record a *Quick preview* live run for the build and use the pre-run artifacts to show full results.

| Time | Click / do | Say |
|---|---|---|
| 0:00 | Show the app title | "ForgeAI turns a one-paragraph brief and documents into a tested agent, with an honest quality report." |
| 0:20 | Tab 1 → **Load HR demo**. Point at brief + 3 PDFs | "Three HR policy PDFs and a one-line brief. Everything below runs the same pipeline for any documents." |
| 0:40 | Choose model `qwen2.5:3b`, tick **Quick preview** (note: labelled not assignment-compliant) → **Build Agent** | "Local Qwen via Ollama, no paid API." |
| 1:00 | Answer/accept the ≤5 clarifying questions → Continue | "The interviewer asked questions specific to these documents. Unattended mode would document assumptions instead." |
| 1:30 | Tab 2 → expand **Requirements** and **Groundability** | "Each requirement is graded supported / partial / unsupported with evidence. Unsupported ones are blocked from becoming hallucinated abilities." |
| 2:00 | Expand **Agent generation** → show `tools` and tool selection reasons | "Only relevant tools attached — no weather tool for HR; the procurement demo gets CSV lookup and calculator." |
| 2:20 | Expand **Evaluation generation** | "Questions are generated from the documents; evidence is verified word-for-word; bad cases are rejected." |
| 2:50 | Tab 3 (open a pre-run full HR result via Reports tab if needed) | "Initial vs final score, per-test pass/fail with explanations." |
| 3:20 | Optimization history expander + failure chart | "Each failure is classified; the fix is targeted, e.g. top-k up for retrieval misses; kept only if the score improves." |
| 3:50 | Remaining failures list | "We show what still fails. A perfect score on a small generated set would be suspicious." |
| 4:10 | Tab 4 → ask an HR question, then an off-topic question | Show citations + retrieved excerpts; "Out-of-scope is refused." |
| 4:50 | Pick the procurement agent → "Total for 3 Ball valve 2 inch plus 2 Bilge pump 24V?" | Show the *tools used* panel (CSV lookup + calculator). |
| 5:20 | Tab 5 → download ZIP | "Every artifact is saved: requirements, definition, eval set, logs, report." |
| 5:40 | Close | "Limitations: same small model judges itself; mitigated with deterministic checks and reported." |
