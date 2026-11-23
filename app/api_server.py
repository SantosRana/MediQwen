# app/api_server.py
from datetime import datetime, timezone
import logging
import os
import shutil
import sys
import tempfile
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

# Configure root logging BEFORE importing the graph so module-level
# component initialization and all node logger.info() calls stream to stdout.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
logger = logging.getLogger("api_server")

# Enforce clean workspace paths
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import compiled graph app after logging is configured
from src.agent.graph import app as clinical_graph_app

server = FastAPI(title="MediQwen Clinical Backend Engine")
server.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@server.post("/chat")
def handle_clinical_query(
    user_query: str = Form(...),
    is_online: str = Form("True"),
    modality: Optional[str] = Form("general"),
    image_file: Optional[UploadFile] = File(None),
    clinical_subject: Optional[str] = Form(None),
    suggested_subject: Optional[str] = Form(None),
    pending_query: Optional[str] = Form(None),
    dialog_state: Optional[str] = Form("chat"),
    followup_pending: Optional[str] = Form("False"),
):
    temp_img_path = None

    try:
        # 1. Parse stringified booleans and clean subject inputs
        online_bool = str(is_online).lower() in {"true", "1", "yes"}
        followup_pending_bool = str(followup_pending).lower() in {"true", "1", "yes"}
        clean_subject = (
            clinical_subject.strip()
            if clinical_subject and clinical_subject.strip()
            else None
        )
        clean_suggested = (
            suggested_subject.strip()
            if suggested_subject and suggested_subject.strip()
            else None
        )
        clean_pending_query = (
            pending_query.strip()
            if pending_query and pending_query.strip()
            else None
        )

        # 2. Persist uploaded image to a temporary path for Node 3 (run_multimodal_processing)
        if image_file and image_file.filename:
            suffix = os.path.splitext(image_file.filename)[1] or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_buffer:
                shutil.copyfileobj(image_file.file, temp_buffer)
                temp_img_path = temp_buffer.name
            logger.info(
                "📎 Staged uploaded image | filename=%s | modality=%s",
                image_file.filename,
                modality,
            )

        # 3. Assemble graph state with active conversational context
        initial_state = {
            "user_query": user_query,
            "is_online": online_bool,
            "is_safe": True,
            "dialog_state": dialog_state or "chat",
            "clinical_subject": clean_subject,
            "suggested_subject": clean_suggested,
            "pending_query": clean_pending_query,
            "followup_pending": followup_pending_bool,
            "image_path": temp_img_path,
            "retrieved_context": [],
            "context_sources": [],
            "routing_trace": [],
        }

        # 4. Invoke LangGraph pipeline
        output_state = clinical_graph_app.invoke(initial_state)
        show_badge = output_state.get("show_risk_badge", True)
        active_skill = output_state.get("active_skill", "none")

        logger.info(
            "Turn complete | state=%s | skill=%s | subject=%r | evidence=%s (%s) | sources=%s | trace=%s",
            output_state.get("dialog_state"),
            active_skill,
            output_state.get("clinical_subject"),
            output_state.get("evidence_status"),
            output_state.get("evidence_reason"),
            output_state.get("context_sources", []),
            " -> ".join(output_state.get("routing_trace", [])),
        )

        # 5. Return updated dialogue state and telemetry to client
        return {
            "agent_response": output_state.get("agent_response", ""),
            "dialog_state": output_state.get("dialog_state", "chat"),
            "clinical_subject": output_state.get("clinical_subject"),
            "suggested_subject": output_state.get("suggested_subject"),
            "pending_query": output_state.get("pending_query"),
            "followup_pending": output_state.get("followup_pending", False),
            "context_sources": output_state.get("context_sources", []),
            "evidence_status": output_state.get("evidence_status"),
            "evidence_reason": output_state.get("evidence_reason"),
            "active_skill": active_skill,
            "risk_level": (
                output_state.get("risk_level", "low")
                if show_badge
                else "unrated/nutrition"
            ),
            "risk_badge": show_badge,
            "routing_trace": output_state.get("routing_trace", []),
        }

    except Exception as exc:
        logger.exception("❌ Backend Execution Crash: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    finally:
        if temp_img_path and os.path.exists(temp_img_path):
            try:
                os.unlink(temp_img_path)
            except Exception as cleanup_err:
                logger.warning("⚠️ Temp cleanup warning: %s", cleanup_err)


@server.get("/health")
@server.options("/health")
def health_check():
    """Ultra-lightweight status check route."""
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(server, host="127.0.0.1", port=8000, timeout_keep_alive=300)