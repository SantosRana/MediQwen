# tests/unit/test_api_server.py
"""
Deterministic unit tests for app/api_server.py:
- FastAPI app/server alias and GET /health endpoint
- Form helper sanitization (_clean) and temp file cleanup (_safe_unlink)
- Upload staging validation (_stage_upload): allowed suffixes, 415 unsupported type,
  413 >10MB size limit with cleanup, and 400 corrupt image payload with cleanup
- POST /chat request validation (422 missing/empty query without image, 413 >4000 chars)
- POST /chat initial_state assembly (whitespace stripping, optional scope/risk uppercasing,
  image-only turns, and temp file lifecycle during/after graph invocation)
- POST /chat response schema, risk_badge logic, and 500 internal error handling
"""

from datetime import datetime
import io
import os
from typing import Any, Dict, List
from PIL import Image
import pytest
from fastapi.testclient import TestClient

import app.api_server as api_mod


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _make_png_bytes(
    color: tuple[int, int, int] = (220, 80, 80),
    size: tuple[int, int] = (32, 32),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(
    color: tuple[int, int, int] = (80, 140, 220),
    size: tuple[int, int] = (32, 32),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


class RecordingGraph:
    """Fake compiled LangGraph app capturing initial_state and returning canned output."""

    def __init__(self, output: Dict[str, Any] | None = None, raise_exc: Exception | None = None):
        self.output = output or {}
        self.raise_exc = raise_exc
        self.calls: List[Dict[str, Any]] = []
        self.image_existed_during_invoke: List[bool] = []

    def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(dict(state))
        img_path = state.get("image_path")
        self.image_existed_during_invoke.append(bool(img_path and os.path.exists(img_path)))
        if self.raise_exc is not None:
            raise self.raise_exc
        return dict(self.output)


@pytest.fixture
def client():
    return TestClient(api_mod.server)


# ---------------------------------------------------------------------------
# 1. App Exports, Health Endpoint & Internal Helpers
# ---------------------------------------------------------------------------

def test_app_and_server_aliases_match():
    assert api_mod.app is api_mod.server


def test_health_check_returns_healthy_iso_timestamp(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    parsed_ts = datetime.fromisoformat(body["timestamp"])
    assert parsed_ts.tzinfo is not None


def test_clean_and_safe_unlink_helpers(tmp_path):
    assert api_mod._clean(None) is None
    assert api_mod._clean("") is None
    assert api_mod._clean("   \t\n  ") is None
    assert api_mod._clean("  urticaria  ") == "urticaria"

    victim = tmp_path / "temp_upload.png"
    victim.write_bytes(b"123")
    assert victim.exists()
    api_mod._safe_unlink(str(victim))
    assert not victim.exists()

    # Nonexistent / None paths must be no-ops
    api_mod._safe_unlink(str(victim))
    api_mod._safe_unlink(None)


# ---------------------------------------------------------------------------
# 2. Request Validation (422, 413, 415, 400)
# ---------------------------------------------------------------------------

def test_chat_rejects_missing_user_query_field(client):
    resp = client.post("/chat", data={})
    assert resp.status_code == 422


def test_chat_rejects_empty_query_without_image(client):
    resp = client.post("/chat", data={"user_query": "   \n\t  "})
    assert resp.status_code == 422
    assert "Query cannot be empty" in resp.json()["detail"]


def test_chat_rejects_query_exceeding_max_chars(client):
    oversized = "a" * (api_mod.MAX_QUERY_CHARS + 1)
    resp = client.post("/chat", data={"user_query": oversized})
    assert resp.status_code == 413
    assert str(api_mod.MAX_QUERY_CHARS) in resp.json()["detail"]


def test_chat_rejects_unsupported_image_extension_415(client):
    resp = client.post(
        "/chat",
        data={"user_query": "Examine this"},
        files={"image_file": ("animation.gif", b"GIF89a...", "image/gif")},
    )
    assert resp.status_code == 415
    assert "Unsupported image type" in resp.json()["detail"]


def test_chat_rejects_corrupt_image_bytes_400_and_cleans_temp_file(client, monkeypatch):
    unlinked_paths: List[str] = []
    orig_unlink = api_mod._safe_unlink

    def _spy_unlink(path):
        if path:
            unlinked_paths.append(path)
        orig_unlink(path)

    monkeypatch.setattr(api_mod, "_safe_unlink", _spy_unlink)

    resp = client.post(
        "/chat",
        data={"user_query": "Examine this"},
        files={"image_file": ("broken.png", b"not-a-valid-png-stream", "image/png")},
    )
    assert resp.status_code == 400
    assert "not a valid image" in resp.json()["detail"]
    assert len(unlinked_paths) == 1
    assert not os.path.exists(unlinked_paths[0])


def test_chat_rejects_oversized_image_413_and_cleans_temp_file(client, monkeypatch):
    monkeypatch.setattr(api_mod, "MAX_UPLOAD_BYTES", 64)
    unlinked_paths: List[str] = []
    orig_unlink = api_mod._safe_unlink

    def _spy_unlink(path):
        if path:
            unlinked_paths.append(path)
        orig_unlink(path)

    monkeypatch.setattr(api_mod, "_safe_unlink", _spy_unlink)

    oversized_png = _make_png_bytes(size=(128, 128))
    assert len(oversized_png) > 64

    resp = client.post(
        "/chat",
        data={"user_query": "Examine this"},
        files={"image_file": ("large.png", oversized_png, "image/png")},
    )
    assert resp.status_code == 413
    assert "exceeds" in resp.json()["detail"]
    assert len(unlinked_paths) == 1
    assert not os.path.exists(unlinked_paths[0])


# ---------------------------------------------------------------------------
# 3. Initial State Assembly & Multi-Turn Context Forwarding
# ---------------------------------------------------------------------------

def test_chat_first_turn_state_assembly_and_response_schema(client, monkeypatch):
    fake_graph = RecordingGraph(
        output={
            "agent_response": "Angina is chest discomfort caused by reduced blood flow to the heart.",
            "dialog_state": "clinical",
            "clinical_subject": "angina",
            "suggested_subject": None,
            "pending_query": None,
            "ambiguous_subject": False,
            "followup_pending": False,
            "scope": "MEDICAL",
            "context_sources": ["NHS - Angina"],
            "evidence_status": "SUFFICIENT",
            "evidence_reason": "ok",
            "active_skill": "evidence_synthesis",
            "risk_level": "EDUCATIONAL",
            "show_risk_badge": True,
            "routing_trace": ["dialogue_manager", "scope", "risk", "retrieval", "generation"],
        }
    )
    monkeypatch.setattr(api_mod, "clinical_graph_app", fake_graph)

    resp = client.post(
        "/chat",
        data={
            "user_query": "What is angina?",
            "is_online": "false",
            "clinical_subject": "   ",
            "suggested_subject": "",
            "pending_query": "  ",
            "scope": "   ",
            "risk_level": "",
        },
    )
    assert resp.status_code == 200
    assert len(fake_graph.calls) == 1

    sent_state = fake_graph.calls[0]
    assert sent_state["user_query"] == "What is angina?"
    assert sent_state["is_online"] is False
    assert sent_state["is_safe"] is True
    assert sent_state["dialog_state"] == "chat"
    assert sent_state["clinical_subject"] is None
    assert sent_state["suggested_subject"] is None
    assert sent_state["pending_query"] is None
    assert sent_state["image_path"] is None
    # Empty scope/risk must not be seeded on first turn
    assert "scope" not in sent_state
    assert "risk_level" not in sent_state

    body = resp.json()
    assert body["agent_response"].startswith("Angina is chest discomfort")
    assert body["dialog_state"] == "clinical"
    assert body["clinical_subject"] == "angina"
    assert body["scope"] == "MEDICAL"
    assert body["context_sources"] == ["NHS - Angina"]
    assert body["evidence_status"] == "SUFFICIENT"
    assert body["evidence_reason"] == "ok"
    assert body["active_skill"] == "evidence_synthesis"
    assert body["risk_level"] == "EDUCATIONAL"
    assert body["risk_badge"] is True
    assert isinstance(body["total_graph_latency_ms"], float)
    assert body["total_graph_latency_ms"] >= 0.0
    assert body["routing_trace"] == ["dialogue_manager", "scope", "risk", "retrieval", "generation"]


def test_chat_roundtrips_conversational_context_and_uppercases_prior_scope_risk(client, monkeypatch):
    fake_graph = RecordingGraph(
        output={
            "agent_response": "Did you mean urticaria?",
            "dialog_state": "clinical",
            "clinical_subject": None,
            "suggested_subject": "urticaria",
            "pending_query": "urticaria symptoms",
            "ambiguous_subject": True,
            "followup_pending": True,
            "scope": "MEDICAL",
            "risk_level": None,
            "show_risk_badge": True,
        }
    )
    monkeypatch.setattr(api_mod, "clinical_graph_app", fake_graph)

    resp = client.post(
        "/chat",
        data={
            "user_query": "yes",
            "clinical_subject": "  urticaria  ",
            "suggested_subject": " urticaria ",
            "pending_query": " urticaria symptoms ",
            "ambiguous_subject": "true",
            "dialog_state": "clinical",
            "followup_pending": "true",
            "scope": " nutrition ",
            "risk_level": " medium ",
        },
    )
    assert resp.status_code == 200
    sent_state = fake_graph.calls[0]
    assert sent_state["clinical_subject"] == "urticaria"
    assert sent_state["suggested_subject"] == "urticaria"
    assert sent_state["pending_query"] == "urticaria symptoms"
    assert sent_state["ambiguous_subject"] is True
    assert sent_state["followup_pending"] is True
    assert sent_state["scope"] == "NUTRITION"
    assert sent_state["risk_level"] == "MEDIUM"

    # When output risk_level is None, risk_badge must be False even if show_risk_badge=True
    body = resp.json()
    assert body["risk_level"] is None
    assert body["risk_badge"] is False
    assert body["active_skill"] == "none"


def test_chat_risk_badge_respects_show_risk_badge_false(client, monkeypatch):
    fake_graph = RecordingGraph(
        output={
            "agent_response": "You're welcome!",
            "dialog_state": "chat",
            "scope": "CASUAL",
            "risk_level": "LOW",
            "show_risk_badge": False,
        }
    )
    monkeypatch.setattr(api_mod, "clinical_graph_app", fake_graph)

    resp = client.post("/chat", data={"user_query": "Thanks!"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["risk_level"] == "LOW"
    assert body["risk_badge"] is False


# ---------------------------------------------------------------------------
# 4. Multimodal Image Upload & Temp File Lifecycle
# ---------------------------------------------------------------------------

def test_chat_accepts_image_only_query_stages_temp_file_and_unlinks_after(client, monkeypatch):
    fake_graph = RecordingGraph(
        output={
            "agent_response": "Visual observation of localized erythema.",
            "dialog_state": "multimodal_triage",
            "scope": "MULTIMODAL",
            "risk_level": "LOW",
            "show_risk_badge": True,
            "active_skill": "multimodal_triage",
        }
    )
    monkeypatch.setattr(api_mod, "clinical_graph_app", fake_graph)

    jpeg_bytes = _make_jpeg_bytes()
    resp = client.post(
        "/chat",
        data={"user_query": "   "},  # whitespace allowed when valid image is attached
        files={"image_file": ("rash_photo.JPEG", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    assert len(fake_graph.calls) == 1

    staged_path = fake_graph.calls[0]["image_path"]
    assert staged_path is not None
    assert staged_path.endswith(".jpeg")
    # File existed while graph.invoke() ran, and was unlinked immediately after
    assert fake_graph.image_existed_during_invoke == [True]
    assert not os.path.exists(staged_path)


# ---------------------------------------------------------------------------
# 5. Internal Graph Exception Handling & Guaranteed Temp Cleanup
# ---------------------------------------------------------------------------

def test_chat_returns_500_on_graph_crash_and_cleans_staged_image(client, monkeypatch):
    fake_graph = RecordingGraph(raise_exc=RuntimeError("Ollama connection refused"))
    monkeypatch.setattr(api_mod, "clinical_graph_app", fake_graph)

    png_bytes = _make_png_bytes()
    resp = client.post(
        "/chat",
        data={"user_query": "What is this rash?"},
        files={"image_file": ("skin.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "Internal server error (ref " in detail

    # Temp file must still be removed by finally block despite graph exception
    staged_path = fake_graph.calls[0]["image_path"]
    assert staged_path is not None
    assert not os.path.exists(staged_path)