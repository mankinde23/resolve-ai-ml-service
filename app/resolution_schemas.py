from pydantic import BaseModel, Field


class TroubleshootingStep(BaseModel):
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=5, max_length=1000)
    risk: str = Field(max_length=300)
    requires_approval: bool = False


class ResolutionDraft(BaseModel):
    summary: str = Field(min_length=5, max_length=1000)
    probable_causes: list[str] = Field(max_length=5)
    troubleshooting_steps: list[TroubleshootingStep] = Field(
        min_length=1,
        max_length=8,
    )
    missing_information: list[str] = Field(max_length=8)
    escalation_recommended: bool
    escalation_reason: str = Field(max_length=500)


class EvidenceSource(BaseModel):
    source_id: str
    title: str
    excerpt: str
    similarity: float


class ResolutionResponse(BaseModel):
    request_id: str
    predicted_category: str
    confidence: float | None
    severity: str
    priority: str
    action: str
    requires_human_review: bool

    recommendation: ResolutionDraft
    evidence: list[EvidenceSource]

    grounded: bool
    workflow_version: str
    model_name: str
    embedding_model: str
    retrieval_count: int
    latency_ms: int
    classifier_model_version: str