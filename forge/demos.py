"""Preloaded demo briefs. They run through the SAME generic pipeline as custom uploads."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "demos"
DEMOS = {
    "hr": {"title": "HR Policy Assistant", "dir": ROOT / "hr",
           "brief": "I need an assistant that answers HR policy questions (leave, benefits, remote work) for shore staff of Harborline Shipping. "
                    "It should be friendly and precise, cite the policy document, and refuse non-HR questions."},
    "procurement": {"title": "Ship-Spare Procurement Assistant", "dir": ROOT / "procurement",
                    "brief": "I need an assistant for ship superintendents that answers questions about spare parts (price, stock, lead time), "
                             "approved suppliers and procurement approval rules, and can calculate order totals. Refuse anything unrelated to procurement."},
    "unseen_it": {"title": "IT Helpdesk Assistant (unseen-domain test)", "dir": ROOT / "unseen_it",
                  "brief": "An assistant that helps employees with IT helpdesk and hardware policy questions."},
}


def demo_files(key: str) -> list[Path]:
    return sorted(p for p in DEMOS[key]["dir"].iterdir() if p.suffix.lower() in {".pdf", ".csv", ".txt"})
