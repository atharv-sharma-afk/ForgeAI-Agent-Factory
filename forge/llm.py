"""LLM access: Ollama client with timeouts, JSON validation and limited retries.

Prompts live in prompts/*.txt. Every prompt sent is recorded in `llm.prompt_log`
so it can be saved as an artifact (assignment: 'save generation prompts').
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
from typing import Type, TypeVar
import requests
from pydantic import BaseModel, ValidationError
from .schemas import ModelConfig

T = TypeVar("T", bound=BaseModel)
PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


class LLMError(RuntimeError):
    pass


def load_prompt(name: str, **kw) -> str:
    text = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    for k, v in kw.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def extract_json(text: str):
    """Pull the first JSON object/array out of a model reply (handles ```json fences)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        s, e = text.find(opener), text.rfind(closer)
        if s != -1 and e > s:
            try:
                return json.loads(text[s:e + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON found in model output")


class OllamaLLM:
    def __init__(self, cfg: ModelConfig | None = None):
        self.cfg = cfg or ModelConfig()
        self.prompt_log: list[dict] = []
        self.calls = 0

    # ---- health -------------------------------------------------------
    def check(self) -> tuple[bool, str]:
        try:
            r = requests.get(self.cfg.base_url + "/api/tags", timeout=5)
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
            if not any(n == self.cfg.model or n.startswith(self.cfg.model) for n in names):
                return False, (f"Ollama is running but model '{self.cfg.model}' is not installed. "
                               f"Run: ollama pull {self.cfg.model}")
            return True, "ok"
        except requests.RequestException as e:
            return False, (f"Cannot reach Ollama at {self.cfg.base_url} ({e.__class__.__name__}). "
                           "Install Ollama and run 'ollama serve' (see README).")

    # ---- raw text -----------------------------------------------------
    def text(self, task: str, prompt: str, json_mode: bool = False, temperature: float | None = None) -> str:
        body = {"model": self.cfg.model, "prompt": prompt, "stream": False,
                "options": {"temperature": self.cfg.temperature if temperature is None else temperature,
                            "num_ctx": 4096}}
        if json_mode:
            body["format"] = "json"
        self.prompt_log.append({"task": task, "model": self.cfg.model, "prompt": prompt})
        self.calls += 1
        try:
            r = requests.post(self.cfg.base_url + "/api/generate", json=body, timeout=self.cfg.timeout_s)
            r.raise_for_status()
            return r.json()["response"]
        except requests.Timeout:
            raise LLMError(f"Ollama timed out after {self.cfg.timeout_s}s on task '{task}'.")
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed on task '{task}': {e}")

    # ---- validated JSON -------------------------------------------------
    def json(self, task: str, prompt: str, schema: Type[T], retries: int = 2) -> T:
        last = ""
        for attempt in range(retries + 1):
            p = prompt if attempt == 0 else (
                prompt + f"\n\nYour previous reply was invalid ({last}). Reply with ONLY valid JSON matching the schema.")
            raw = self.text(task, p, json_mode=True)
            try:
                return schema.model_validate(extract_json(raw))
            except (ValueError, ValidationError) as e:
                last = str(e)[:200].replace("\n", " ")
        raise LLMError(f"Task '{task}': model returned invalid JSON after {retries + 1} attempts ({last}).")
