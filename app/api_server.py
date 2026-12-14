# app/api_server.py
from datetime import datetime, timezone
import logging
import os
import sys
import tempfile
import time
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

load_dotenv()

# Configure root logging BEFORE importing the graph so module-level
# component initialization and all node logger.info() calls stream to stdout.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
for _noisy_logger in ("primp", "ddgs", "httpx", "httpcore"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)
logger = logging.getLogger("api_server")

# Enforce clean workspace paths
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import compiled graph app after logging is configured
from agent.graph import build_graph

clinical_graph_app = build_graph()
server = FastAPI(title="MediQwen Clinical Backend Engine")
app = server  # alias: both `uvicorn app.api_server:app` and `uvicorn app.api_server:server` work

# NOTE: no CORS middleware on purpose. The Streamlit UI calls this API server-side with `requests`,
# so browsers never call it directly. A wildcard CORS policy on an unauthenticated local medical
# API would let any web page the user visits POST to http://127.0.0.1:8000/chat.

MAX_QUERY_CHARS = 4000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _clean(value: Optional[str]) -> Optional[str]:
    """Strip a form string; empty/whitespace-only becomes None."""
    value = (value or "").strip()
    return value or None


def _safe_unlink(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError as cleanup_err:
            logger.warning("⚠️ Temp cleanup warning: %s", cleanup_err)


def _stage_upload(image_file: UploadFile) -> str:
    """Validate (extension, size, decodable image) and persist an upload to a temp file."""
    suffix = os.path.splitext(image_file.filename or "")[1].lower() or ".png"
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(status_code=415, detail="Unsupported image type. Use PNG or JPEG.")

    path: Optional[str] = None
    written = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_buffer:
            path = temp_buffer.name
            while chunk := image_file.file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                    )
                temp_buffer.write(chunk)
        with Image.open(path) as img:  # reject files that are not decodable images
            img.verify()
    except HTTPException:
        _safe_unlink(path)
        raise
    except Exception:
        _safe_unlink(path)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    return path


@server.post("/chat")
def handle_clinical_query(
    user_query: str = Form(...),
    is_online: bool = Form(True),
    image_file: Optional[UploadFile] = File(None),
    # --- conversational state round-tripped by the client (see streamlit_interface.py) ---
    clinical_subject: Optional[str] = Form(None),
    suggested_subject: Optional[str] = Form(None),
    pending_query: Optional[str] = Form(None),
    ambiguous_subject: bool = Form(False),
    dialog_state: Optional[str] = Form("chat"),
    followup_pending: bool = Form(False),
    scope: Optional[str] = Form(None),          # previous turn's scope (needed for NUTRITION follow-ups)
    risk_level: Optional[str] = Form(None),     # previous turn's risk (needed for the history floor)
):
    temp_img_path = None

    try:
        if len(user_query) > MAX_QUERY_CHARS:
            raise HTTPException(
                status_code=413, detail=f"Query exceeds {MAX_QUERY_CHARS} characters."
            )

        has_image = bool(image_file and image_file.filename)
        if not user_query.strip() and not has_image:
            raise HTTPException(
                status_code=422, detail="Query cannot be empty unless an image is attached."
            )

        # 1. Persist uploaded image to a validated temp path for Node 3 (run_multimodal_processing)
        if has_image:
            temp_img_path = _stage_upload(image_file)
            logger.info("📎 Staged uploaded image | filename=%s", image_file.filename)

        # 2. Assemble graph state with active conversational context
        initial_state = {
            "user_query": user_query,
            "is_online": is_online,
            "is_safe": True,
            "dialog_state": dialog_state or "chat",
            "clinical_subject": _clean(clinical_subject),
            "suggested_subject": _clean(suggested_subject),
            "pending_query": _clean(pending_query),
            "ambiguous_subject": ambiguous_subject,
            "followup_pending": followup_pending,
            "image_path": temp_img_path,
            "retrieved_context": [],
            "context_sources": [],
            "routing_trace": [],
        }
        # Only seed prior-turn scope/risk when the client has them (first turn has neither).
        if _clean(scope):
            initial_state["scope"] = _clean(scope).upper()
        if _clean(risk_level):
            initial_state["risk_level"] = _clean(risk_level).upper()

        # 3. Invoke LangGraph pipeline
        started = time.perf_counter()
        output_state = clinical_graph_app.invoke(initial_state)
        total_ms = round((time.perf_counter() - started) * 1000, 1)

        out_risk = output_state.get("risk_level")
        show_badge = bool(output_state.get("show_risk_badge", True)) and bool(out_risk)
        active_skill = output_state.get("active_skill", "none")

        logger.info(
            "Turn complete | state=%s | skill=%s | subject=%r | evidence=%s (%s) | sources=%s | %.0f ms | trace=%s",
            output_state.get("dialog_state"),
            active_skill,
            output_state.get("clinical_subject"),
            output_state.get("evidence_status"),
            output_state.get("evidence_reason"),
            output_state.get("context_sources", []),
            total_ms,
            " -> ".join(output_state.get("routing_trace", [])),
        )

        # 4. Return updated dialogue state and telemetry to client
        return {
            "agent_response": output_state.get("agent_response", ""),
            "dialog_state": output_state.get("dialog_state", "chat"),
            "clinical_subject": output_state.get("clinical_subject"),
            "suggested_subject": output_state.get("suggested_subject"),
            "pending_query": output_state.get("pending_query"),
            "ambiguous_subject": bool(output_state.get("ambiguous_subject", False)),
            "followup_pending": bool(output_state.get("followup_pending", False)),
            "scope": output_state.get("scope"),
            "context_sources": output_state.get("context_sources", []),
            "evidence_status": output_state.get("evidence_status"),
            "evidence_reason": output_state.get("evidence_reason"),
            "active_skill": active_skill,
            "risk_level": out_risk,          # real level or None; never a display sentinel
            "risk_badge": show_badge,
            "total_graph_latency_ms": total_ms,
            "routing_trace": output_state.get("routing_trace", []),
        }

    except HTTPException:
        raise
    except Exception as exc:
        error_id = uuid.uuid4().hex[:8]
        logger.exception("❌ Backend Execution Crash [ref=%s]: %s", error_id, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error (ref {error_id}). See the server log for details.",
        )

    finally:
        _safe_unlink(temp_img_path)


@server.get("/health")
def health_check():
    """Ultra-lightweight status check route."""
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(server, host="127.0.0.1", port=8000)