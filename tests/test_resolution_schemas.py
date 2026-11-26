import pytest
from pydantic import ValidationError

from app.resolution_schemas import (
    ResolutionDraft,
    ResolutionResponse,
)


def test_resolution_draft_accepts_valid_output():
    draft = ResolutionDraft(
        summary="Payment processing is unavailable.",
        probable_causes=["Payment provider outage"],
        troubleshooting_steps=[
            {
                "title": "Check provider status",
                "description": "Review the provider's service status.",
                "risk": "Read-only check.",
                "requires_approval": False,
            }
        ],
        missing_information=["Affected transaction references"],
        escalation_recommended=True,
        escalation_reason="Potential production payment outage.",
    )

    assert len(draft.troubleshooting_steps) == 1
    assert draft.escalation_recommended is True


def test_resolution_draft_rejects_empty_steps():
    with pytest.raises(ValidationError):
        ResolutionDraft(
            summary="Payment issue",
            probable_causes=[],
            troubleshooting_steps=[],
            missing_information=[],
            escalation_recommended=False,
            escalation_reason="",
        )