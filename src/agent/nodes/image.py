# src/agent/nodes/image.py
"""
Multimodal image preprocessing and Stage-1 tentative visual subject extraction nodes.
"""

import json
from pathlib import Path
import re
import time
from typing import Any, Dict

import requests

from agent.nodes._shared import get_image_processor, logger
from agent.state import AgentState
from config.settings import (
    MODEL_ID,
    OLLAMA_CHAT_URL,
    OLLAMA_VISUAL_MAX_TOKENS,
    OLLAMA_VISUAL_TIMEOUT,
)
from tools.multimodal_intent import should_retrieve_multimodal


def run_multimodal_processing(state: AgentState) -> Dict[str, Any]:
    """Node 3: Base64 image payload for Turn 1 visual triage."""
    logger.info("=== [Node: Multimodal Processing] ===")
    start_time = time.perf_counter()

    # Strictly check process_image authorization flag from Dialogue Manager
    if not state.get("process_image", False):
        logger.info("⏩ Skipping image preprocessing (Turn 2+ or text-only turn).")
        return {
            "processed_image_payload": None,
        }

    image_path = state.get("image_path")
    if not image_path or not Path(image_path).exists():
        return {
            "is_safe": False,
            "dialog_state": "blocked",
            "processed_image_payload": None,
            "agent_response": "I couldn't locate the attached image file. Please re-upload a valid medical image.",
        }

    try:
        proc_result = get_image_processor().process(image_path)
        image_payload = proc_result.image_base64 if proc_result else None

        if not image_payload or not str(image_payload).strip():
            raise ValueError("Image processor returned an empty payload.")

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info("⏱️ Image Preprocessing Complete | Latency: %.2f ms", elapsed_ms)

        return {
            "image_path": image_path,
            "processed_image_payload": image_payload,
        }

    except Exception as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.error("❌ Image preprocessing failed after %.2f ms: %s", elapsed_ms, e)
        return {
            "is_safe": False,
            "dialog_state": "blocked",
            "processed_image_payload": None,
            "agent_response": "I couldn't process the attached image. Please re-upload a supported image file.",
        }


def run_visual_subject_extraction(state: AgentState) -> Dict[str, Any]:
    """
    Stage 1 Visual Subject Extraction:
    - Validates whether the image is medical (refuses directly only when confidently non-medical).
    - Records the visible medical finding in tentative_subject without overwriting it.
    - Delegates retrieval decision and subject priority to should_retrieve_multimodal().
    """
    logger.info("=== [Node: Visual Subject Extraction (Stage 1)] ===")

    if (
        state.get("dialog_state") != "multimodal_triage"
        or not state.get("processed_image_payload")
    ):
        logger.info("⏩ Skipping visual subject extraction (non-guidance turn or missing payload).")
        return {}

    user_query = state.get("user_query", "").strip()
    live_subject = state.get("clinical_subject")
    scope = state.get("scope") or "MULTIMODAL"

    image_payload = state["processed_image_payload"]
    clean_base64 = (
        str(image_payload).split("base64,", 1)[-1]
        if "base64," in str(image_payload)
        else str(image_payload)
    )

    prompt = """
Analyze the image cautiously to identify a tentative visible finding
relevant to the user's clinical question.

Rules:
1. Do not provide a confirmed diagnosis.
2. If the image is clearly non-medical (e.g., car, landscape, building, object), return "non_medical".
3. If a possible medical finding cannot be identified reliably, return "uncertain".
4. If a clear clinical or dermatological finding is visible, summarize it in 1-3 words (e.g., "acne vulgaris", "skin rash", "erythema" or "visible swelling").
5. Do not infer a disease solely from an image.
6. Return only a valid JSON object in this format:
{
  "tentative_subject": "short finding, uncertain, or non_medical",
  "confidence": "high, medium, or low"
}
"""

    payload = {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You cautiously describe visible image findings. "
                    "Never claim a confirmed diagnosis. "
                    "Return valid JSON only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
                "images": [clean_base64],
            },
        ],
        "think": False,
        "options": {
            "temperature": 0.1,
            "num_predict": OLLAMA_VISUAL_MAX_TOKENS,
        },
        "stream": False,
    }

    start = time.perf_counter()

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json=payload,
            timeout=OLLAMA_VISUAL_TIMEOUT,
        )
        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "").strip()
        if not raw:
            raise ValueError("Empty response from visual model.")

        cleaned = re.sub(
            r"\A```(?:json)?\s*|\s*```\Z",
            "",
            raw,
            flags=re.IGNORECASE,
        ).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                raise ValueError("No valid JSON object structure found in model output.")
            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise ValueError("Parsed model response is not a valid JSON dictionary.")

        subject = parsed.get("tentative_subject")
        confidence = str(parsed.get("confidence", "low")).lower().strip()

        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("Field 'tentative_subject' is missing or empty in JSON.")

        if confidence not in {"high", "medium", "low"}:
            confidence = "low"

        subject = subject.strip().lower()
        latency_ms = (time.perf_counter() - start) * 1000

        # Case A: Confidently Non-Medical Image -> Direct Safe Refusal
        if subject in {"non_medical", "non-medical", "not_medical"} and confidence in {"high", "medium"}:
            logger.info(
                "🚫 Confident non-medical image detected (confidence=%s, %.1f ms). Halting retrieval.",
                confidence,
                latency_ms,
            )

            non_medical_refusal = (
                "The uploaded image doesn't appear to show a health-related subject that I can assess clinically. "
                "Please upload a relevant medical image, such as a skin concern or visible injury, so I can assist with cautious observations.\n\n"
                "You can also ask a general medical question without an image."
            )

            return {
                "tentative_subject": None,
                "subject_confidence": confidence,
                "clinical_subject": None,
                "followup_pending": False,
                "image_validation_status": "non_medical",
                "requires_retrieval": False,
                "agent_response": non_medical_refusal,
                "visual_extraction_latency_ms": round(latency_ms, 1),
            }

        # Case B: Uncertain Visual Finding (or low-confidence non_medical) -> Keep image for Stage 2;
        # retrieve only if current query / live context supplies an explicit hypothesis
        if subject in {"uncertain", "none", "non_medical", "non-medical", "not_medical"}:
            should_retrieve, retrieval_subject, intent = should_retrieve_multimodal(
                user_query=user_query,
                visual_subject=None,
                live_subject=live_subject,
                scope=scope,
            )
            logger.info(
                "⚠️ Uncertain visual finding (%.1f ms) | retrieval_subject=%s | retrieval=%s",
                latency_ms,
                retrieval_subject,
                should_retrieve,
            )
            return {
                "tentative_subject": None,
                "subject_confidence": "low",
                "clinical_subject": retrieval_subject,
                "query_intent": intent,
                "image_validation_status": "uncertain",
                "requires_retrieval": should_retrieve,
                "visual_extraction_latency_ms": round(latency_ms, 1),
            }

        # Case C: Valid Medical Finding -> Keep visual observation in tentative_subject,
        # prioritize explicit user hypothesis over visual finding for retrieval
        should_retrieve, retrieval_subject, intent = should_retrieve_multimodal(
            user_query=user_query,
            visual_subject=subject,
            live_subject=live_subject,
            scope=scope,
        )

        logger.info(
            "✅ Stage 1 Visual Extraction Complete | visual='%s' | retrieval_subject='%s' | retrieval=%s | confidence='%s' | latency=%.1f ms",
            subject,
            retrieval_subject,
            should_retrieve,
            confidence,
            latency_ms,
        )

        return {
            "tentative_subject": subject,
            "subject_confidence": confidence,
            "clinical_subject": retrieval_subject,
            "query_intent": intent,
            "image_validation_status": "medical",
            "requires_retrieval": should_retrieve,
            "visual_extraction_latency_ms": round(latency_ms, 1),
        }

    except (
        requests.RequestException,
        ValueError,
        TypeError,
        AttributeError,
    ) as err:
        latency_ms = (time.perf_counter() - start) * 1000
        should_retrieve, retrieval_subject, intent = should_retrieve_multimodal(
            user_query=user_query,
            visual_subject=None,
            live_subject=live_subject,
            scope=scope,
        )
        logger.warning("⚠️ Visual extraction failed safely after %.1f ms: %s", latency_ms, err)

        return {
            "tentative_subject": None,
            "subject_confidence": "low",
            "clinical_subject": retrieval_subject,
            "query_intent": intent,
            "image_validation_status": "uncertain",
            "requires_retrieval": should_retrieve,
            "visual_extraction_latency_ms": round(latency_ms, 1),
        }