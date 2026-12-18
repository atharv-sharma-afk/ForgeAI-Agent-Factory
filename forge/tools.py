"""Tool registry: CSV lookup, safe calculator, current date, Open-Meteo weather.
Every tool validates its arguments (Pydantic) and never raises - it returns {ok, result|error}."""
from __future__ import annotations
import ast, operator, datetime as dt
from typing import Callable
import pandas as pd
import requests
from pydantic import BaseModel, Field, ValidationError, field_validator
from .documents import Document


# ---------------- safe calculator (AST walk, no eval) ----------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv}


def safe_eval(expr: str) -> float:
    if len(expr) > 200:
        raise ValueError("expression too long")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](l, r)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError(f"unsupported syntax: {type(n).__name__}")
    return ev(ast.parse(expr.replace(",", "").replace("$", "").strip(), mode="eval"))


class CalcArgs(BaseModel):
    expression: str = Field(min_length=1)


class CsvArgs(BaseModel):
    file: str | None = None
    column: str | None = None       # column to filter on (optional)
    value: str                      # text to look for
    limit: int = Field(default=5, ge=1, le=20)

    @field_validator("value")
    @classmethod
    def _v(cls, v):
        if not v.strip():
            raise ValueError("value must not be empty")
        return v.strip()


class DateArgs(BaseModel):
    pass


class WeatherArgs(BaseModel):
    city: str = Field(min_length=2, max_length=80)


def _calc(a: CalcArgs, ctx):
    r = safe_eval(a.expression)
    return {"expression": a.expression, "value": round(r, 6) if isinstance(r, float) else r}


def _date(a: DateArgs, ctx):
    t = dt.date.today()
    return {"today": t.isoformat(), "weekday": t.strftime("%A")}


def _csv(a: CsvArgs, ctx):
    docs: list[Document] = [d for d in ctx.get("docs", []) if d.df is not None]
    if a.file:
        docs = [d for d in docs if d.name == a.file] or docs
    if not docs:
        raise ValueError("no CSV document available")
    d = docs[0]
    df: pd.DataFrame = d.df
    if a.column:
        cols = [c for c in df.columns if str(c).lower() == a.column.lower()]
        if not cols:
            raise ValueError(f"unknown column '{a.column}'. Columns: {list(df.columns)}")
        mask = df[cols[0]].astype(str).str.contains(a.value, case=False, regex=False)
    else:
        mask = df.astype(str).apply(lambda col: col.str.contains(a.value, case=False, regex=False)).any(axis=1)
    rows = df[mask].head(a.limit)
    return {"file": d.name, "matches": int(mask.sum()), "rows": rows.to_dict(orient="records")}


def _weather(a: WeatherArgs, ctx):
    g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                     params={"name": a.city, "count": 1}, timeout=10).json()
    if not g.get("results"):
        raise ValueError(f"city '{a.city}' not found")
    c = g["results"][0]
    w = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": c["latitude"], "longitude": c["longitude"],
                             "current": "temperature_2m,wind_speed_10m,weather_code"}, timeout=10).json()
    cur = w.get("current", {})
    return {"city": c["name"], "country": c.get("country", ""), "temperature_c": cur.get("temperature_2m"),
            "wind_kmh": cur.get("wind_speed_10m"), "weather_code": cur.get("weather_code")}


TOOLS: dict[str, dict] = {
    "csv_lookup": {"fn": _csv, "args": CsvArgs,
                   "doc": 'Find rows in an uploaded CSV. args: {"file": optional csv name, "column": optional column, "value": text to find}'},
    "calculator": {"fn": _calc, "args": CalcArgs,
                   "doc": 'Evaluate arithmetic. args: {"expression": "12*45.5 + 100"}'},
    "current_date": {"fn": _date, "args": DateArgs, "doc": "Get today's date. args: {}"},
    "weather": {"fn": _weather, "args": WeatherArgs,
                "doc": 'Current weather via Open-Meteo. args: {"city": "Mumbai"}'},
}


def run_tool(name: str, args: dict, ctx: dict) -> dict:
    spec = TOOLS.get(name)
    if not spec:
        return {"ok": False, "tool": name, "error": f"unknown tool '{name}'"}
    try:
        parsed = spec["args"].model_validate(args or {})
    except ValidationError as e:
        return {"ok": False, "tool": name, "error": "invalid arguments: " + str(e.errors()[0]["msg"])}
    try:
        return {"ok": True, "tool": name, "args": parsed.model_dump(), "result": spec["fn"](parsed, ctx)}
    except Exception as e:  # tools must fail safely
        return {"ok": False, "tool": name, "error": f"{e.__class__.__name__}: {e}"}


# ---------------- dynamic tool selection ----------------
_KW = {
    "weather": ["weather", "forecast", "temperature", "rain", "climate", "wind"],
    "current_date": ["date", "today", "deadline", "days until", "how many days", "current day", "expire", "due"],
    "calculator": ["calculate", "calculation", "total", "cost", "price", "quote", "sum", "budget", "estimate",
                   "compute", "multiply", "percentage", "discount", "arithmetic"],
}


def select_tools(requirement_text: str, docs: list[Document], proposed: list[str] | None = None) -> tuple[list[str], dict]:
    """Deterministic relevance gate. The LLM may *propose* tools, but each must pass a rule."""
    text = requirement_text.lower()
    has_csv = any(d.df is not None for d in docs)
    reasons, chosen = {}, []
    for t in TOOLS:
        if t == "csv_lookup":
            ok, why = has_csv, "a CSV document was uploaded" if has_csv else "no CSV uploaded"
        else:
            hit = [k for k in _KW[t] if k in text]
            ok, why = bool(hit), (f"requirements mention {hit[:3]}" if hit else "no requirement mentions it")
        if ok and (proposed is None or t in proposed or t == "csv_lookup"):
            chosen.append(t)
            reasons[t] = "selected: " + why
        else:
            reasons[t] = "excluded: " + (why if not ok else "not proposed by planner")
    return chosen, reasons
