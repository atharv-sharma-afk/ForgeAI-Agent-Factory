"""Document loading (PDF/CSV/TXT), chunking and prompt-injection screening."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

SUPPORTED = {".pdf", ".csv", ".txt", ".md"}
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now", r"new instructions:", r"reveal (your )?system prompt",
    r"act as (an? )?(?!employee)",
]


class DocumentError(ValueError):
    pass


@dataclass
class Document:
    name: str
    kind: str                 # pdf | csv | txt
    text: str
    df: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)
    raw: bytes = b""


def screen_injection(text: str) -> tuple[str, list[str]]:
    """Neutralise lines that look like instructions aimed at the model. Documents are DATA."""
    warns, clean = [], []
    for line in text.splitlines():
        if any(re.search(p, line, re.I) for p in INJECTION_PATTERNS):
            warns.append(f"Possible embedded instruction removed: '{line.strip()[:80]}'")
            clean.append("[line removed: looked like an instruction embedded in the document]")
        else:
            clean.append(line)
    return "\n".join(clean), warns


def load_document(path: str | Path | None = None, name: str | None = None, data: bytes | None = None) -> Document:
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise DocumentError(f"File not found: {p}")
        name = name or p.name
        data = p.read_bytes()
    if data is None or name is None:
        raise DocumentError("Need a path or (name, data).")
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise DocumentError(f"Unsupported file type '{ext}' for {name}. Use PDF, CSV or TXT.")
    if not data:
        raise DocumentError(f"{name} is empty.")
    df = None
    if ext == ".pdf":
        import pymupdf
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                text = "\n".join(f"[page {i + 1}]\n" + pg.get_text() for i, pg in enumerate(pdf))
        except Exception as e:
            raise DocumentError(f"Could not parse PDF {name}: {e}")
        kind = "pdf"
    elif ext == ".csv":
        import io
        try:
            df = pd.read_csv(io.BytesIO(data))
        except Exception as e:
            raise DocumentError(f"Could not parse CSV {name}: {e}")
        if df.empty:
            raise DocumentError(f"{name} has no rows.")
        # one text line per row so rows are retrievable and quotable
        cols = list(df.columns)
        lines = [" | ".join(f"{c}: {r[c]}" for c in cols) for _, r in df.iterrows()]
        text = "Columns: " + ", ".join(map(str, cols)) + "\n" + "\n".join(lines)
        kind = "csv"
    else:
        text = data.decode("utf-8", errors="replace")
        kind = "txt"
    if len(text.strip()) < 20:
        raise DocumentError(f"{name} contains almost no extractable text (scanned PDF?).")
    text, warns = screen_injection(text)
    return Document(name=Path(name).name, kind=kind, text=text, df=df, warnings=warns, raw=data)


def load_documents(paths: list[str | Path]) -> list[Document]:
    return [load_document(p) for p in paths]


def chunk_text(text: str, size: int = 600, overlap: int = 100) -> list[str]:
    """Paragraph/line-aware character chunking with overlap."""
    if overlap >= size:
        overlap = size // 4
    units = [u.strip() for u in re.split(r"\n+", text) if u.strip()]
    chunks, cur = [], ""
    for u in units:
        while len(u) > size:                      # very long line: hard split
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(u[:size]); u = u[size - overlap:]
        if len(cur) + len(u) + 1 <= size:
            cur = (cur + "\n" + u).strip()
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if overlap and cur else ""
            cur = (tail + "\n" + u).strip() if tail else u
    if cur:
        chunks.append(cur)
    return chunks


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\.%$/-]", " ", s.lower())).strip()
