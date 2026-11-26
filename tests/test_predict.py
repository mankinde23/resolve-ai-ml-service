"""Tests for the prediction endpoint."""

"""Tests for the Resolve AI prediction and health endpoints."""

from fastapi.testclient import TestClient

from app import main
from app.model import classifier


client = TestClient(main.app)


def mock_severity():
    return {
        "severity": "low",
        "reason": "No urgent indicators detected.",
        "needs_more_information": False,
    }


def mock_triage():
    return {
        "predicted_category": "Account",
        "confidence": 0.91,
        "action": "auto_route",
        "priority": "normal",
        "requires_human_review": False,
        "reason": "Prediction confidence meets the routing threshold.",
    }


def test_health_endpoint_reports_model_status(monkeypatch):
    monkeypatch.setattr(classifier, "model", object())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"] == main.MODEL_VERSION


def test_health_endpoint_reports_model_not_ready(monkeypatch):
    monkeypatch.setattr(classifier, "model", None)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "not_ready"
    assert response.json()["model_loaded"] is False


def test_predict_returns_complete_prediction(monkeypatch):
    monkeypatch.setattr(
        classifier,
        "predict",
        lambda text: {
            "predicted_category": "Account",
            "confidence": 0.91,
        },
    )
    monkeypatch.setattr(main, "assess_severity", lambda text: mock_severity())
    monkeypatch.setattr(
        main,
        "decide_triage",
        lambda prediction, threshold, severity_result: mock_triage(),
    )

    response = client.post(
        "/predict",
        json={"text": "I cannot reset my account password."},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["predicted_category"] == "Account"
    assert body["model_version"] == main.MODEL_VERSION
    assert body["confidence"] == 0.91
    assert body["action"] == "auto_route"
    assert body["priority"] == "normal"
    assert body["requires_human_review"] is False
    assert body["severity"] == "low"
    assert body["severity_reason"] == "No urgent indicators detected."
    assert body["needs_more_information"] is False


def test_predict_rejects_empty_text():
    response = client.post("/predict", json={"text": ""})

    assert response.status_code == 422


def test_predict_rejects_whitespace_only_text():
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422


def test_predict_rejects_missing_text():
    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_rejects_text_exceeding_maximum_length():
    response = client.post(
        "/predict",
        json={"text": "a" * 10_001},
    )

    assert response.status_code == 422


def test_predict_returns_503_when_model_is_not_ready(monkeypatch):
    def raise_not_ready(text):
        raise RuntimeError("The model has not been loaded.")

    monkeypatch.setattr(classifier, "predict", raise_not_ready)

    response = client.post(
        "/predict",
        json={"text": "I cannot access my account."},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Prediction service is not ready."


def test_predict_returns_generic_500_on_unexpected_error(monkeypatch):
    def raise_unexpected_error(text):
        raise ValueError("Internal implementation detail")

    monkeypatch.setattr(classifier, "predict", raise_unexpected_error)

    response = client.post(
        "/predict",
        json={"text": "I cannot access my account."},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed."
    assert "Internal implementation detail" not in response.text

def test_predict_preserves_incoming_request_id(monkeypatch):
    monkeypatch.setattr(
        classifier,
        "predict",
        lambda text: {
            "predicted_category": "Account",
            "confidence": 0.91,
        },
    )
    monkeypatch.setattr(main, "assess_severity", lambda text: mock_severity())
    monkeypatch.setattr(
        main,
        "decide_triage",
        lambda prediction, threshold, severity_result: mock_triage(),
    )

    response = client.post(
        "/predict",
        headers={"X-Request-ID": "resolve-test-123"},
        json={"text": "I cannot access my account."},
    )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "resolve-test-123"


def test_invalid_request_id_is_replaced():
    response = client.get(
        "/health",
        headers={"X-Request-ID": "invalid request id with spaces"},
    )

    assert response.status_code == 200

    generated_id = response.headers["x-request-id"]

    assert generated_id
    assert " " not in generated_id
    assert generated_id != "invalid request id with spaces"