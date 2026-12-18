# artifacts/

Every factory run writes a folder `artifacts/<timestamp>_<name>/` here (requirements, groundability report, agent definitions,
generated eval set + prompts, per-iteration results, iteration log, report.md/json, and a runnable `agent/` folder).

**This folder ships EMPTY on purpose.** The artifacts of the two demonstration runs must come from the *real* local model
(assignment rule: never fabricate results), so you generate them on your machine:

    python cli.py demo hr --unattended
    python cli.py demo procurement --unattended

Then commit the new folders in this directory.
