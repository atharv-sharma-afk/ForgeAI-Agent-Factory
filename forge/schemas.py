"""Pydantic schemas = the 'contracts' between pipeline stages."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


class ClarifyingQuestion(BaseModel):
    question: str
    default_answer: str = ""


class QuestionList(BaseModel):
    questions: list[ClarifyingQuestion] = Field(default_factory=list)


class Requirements(BaseModel):
    agent_purpose: str
    target_audience: str
    scope: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    expected_output_format: str = "Short answer followed by source citations"
    required_capabilities: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class GroundingItem(BaseModel):
    capability: str
    status: Literal["supported", "partially_supported", "unsupported"]
    best_similarity: float = 0.0
    evidence: list[dict] = Field(default_factory=list)  # {source, excerpt, score}
    missing_information: str = ""
    method: str = ""


class GroundabilityReport(BaseModel):
    items: list[GroundingItem]

    @property
    def unsupported(self) -> list[str]:
        return [i.capability for i in self.items if i.status == "unsupported"]

    @property
    def partial(self) -> list[str]:
        return [i.capability for i in self.items if i.status == "partially_supported"]


class ModelConfig(BaseModel):
    provider: str = "ollama"
    model: str = "qwen2.5:3b"
    temperature: float = 0.1
    base_url: str = "http://localhost:11434"
    timeout_s: int = 180


class RetrievalConfig(BaseModel):
    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k: int = 4
    similarity_threshold: float = 0.30


class AgentDraft(BaseModel):
    """What the LLM writes. Everything else in AgentDefinition is assembled deterministically."""
    name: str
    description: str
    system_prompt: str


class AgentDefinition(BaseModel):
    name: str
    description: str
    system_prompt: str
    knowledge_sources: list[str]
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(default_factory=list)
    refusal_rules: list[str] = Field(default_factory=list)
    output_contract: dict = Field(default_factory=dict)
    model: ModelConfig = Field(default_factory=ModelConfig)
    version: int = 0
    unsupported_capabilities: list[str] = Field(default_factory=list)
    optimization_notes: list[str] = Field(default_factory=list)


class AgentAnswer(BaseModel):
    """Output contract every agent must follow."""
    answer: str
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    info_unavailable: bool = False
    needs_clarification: bool = False


class EvalCase(BaseModel):
    id: str
    question: str
    category: Literal["answerable", "out_of_scope", "ambiguous", "multi_document"]
    expected_key_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    expected_refusal: bool = False
    expected_clarification: bool = False


class RawEvalCase(BaseModel):
    question: str
    expected_key_facts: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)


class RawEvalBatch(BaseModel):
    cases: list[RawEvalCase] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    factually_correct: bool
    grounded: bool
    reasoning: str
    evidence_quote: str = ""
    uncertain: bool = False


class CaseResult(BaseModel):
    case_id: str
    category: str
    question: str
    passed: bool
    answer: str
    citations: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    refused: bool = False
    checks: dict = Field(default_factory=dict)
    explanation: str = ""
    uncertain: bool = False
    failure_category: Optional[str] = None
