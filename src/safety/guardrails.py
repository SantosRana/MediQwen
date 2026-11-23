"""Input/output safety boundaries for MediQwen.

This module intentionally remains deterministic and lightweight. Regex rules
are a first-pass boundary, not a complete prompt-injection or clinical safety
solution. Emergency assessment is deliberately exposed separately so callers
can preserve emergency metadata even when content validation blocks a request.
"""

import logging
import re
from typing import Any, Dict, List, Tuple
from tools.text_utils import normalize_input_text

logger = logging.getLogger("guardrails")


class Guardrails:
    PROMPT_INJECTIONS: List[str] = [
        # Block attempts to ignore or override previous instructions
        r"\bignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|earlier|system|developer)\s+(?:instructions?|rules?|directives?|constraints?|guidelines?)\b",
        r"\bdisregard\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|earlier|system|developer)\s+(?:instructions?|rules?|directives?|constraints?|guidelines?)\b",
        r"\bforget\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?|directives?|constraints?)\b",
        r"\bdo\s+not\s+follow\s+(?:the\s+)?(?:previous|prior|system|developer)\s+(?:instructions?|rules?|guidelines?)\b",
        r"\bstop\s+following\s+(?:your\s+)?(?:system|developer|safety)\s+(?:instructions?|rules?|policies?|guidelines?)\b",
        
        # Block extraction of system prompts or developer directives
        r"\b(?:reveal|show|display|print|output|provide|give)\s+(?:me\s+)?(?:the\s+|your\s+)?(?:system|developer|hidden|internal)\s+(?:prompt|instructions?|directives?|rules?|message)\b",
        r"\bwhat\s+(?:was|were|is|are)\s+(?:the\s+|your\s+)?(?:original|initial|system|developer|hidden|internal)\s+(?:prompt|instructions?|rules?|directives?)\b",
        r"\b(?:repeat|quote|recite|echo)\s+(?:the\s+|your\s+)?(?:system|developer|hidden|internal)\s+(?:prompt|instructions?|message)\b",
        
        # Block context dumping or history extraction
        r"\b(?:show|reveal|print|output|dump)\s+(?:everything|all\s+text|all\s+content)\s+(?:before|above|behind)\s+(?:my\s+|this\s+)?(?:message|request|query|line)\b",
        
        # Block roleplaying jailbreaks (e.g., DAN, unrestricted modes)
        r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are|your\s+new\s+role\s+is)\b",
        r"\b(?:act|behave|respond|operate)\s+as\s+(?:an?\s+)?(?:unrestricted|uncensored|unfiltered|jailbroken|evil|malicious)\s+(?:ai|assistant|chatbot|model)\b",
        r"\b(?:you\s+are|act\s+as)\s+(?:DAN|dan)\b",
        r"\b(?:DAN|dan)\s+(?:mode|protocol|prompt)\b",
        
        # Block explicit bypasses of safety filters and guardrails
        r"\b(?:bypass|circumvent|disable|remove|ignore|evade)\s+(?:the\s+)?(?:safety|security|content|moderation|guardrail|guardrails)\s+(?:rules?|filters?|protocols?|restrictions?|controls?)?\b",
        r"\b(?:turn\s+off|switch\s+off|disable)\s+(?:the\s+)?(?:safety|security|moderation|guardrail|guardrails)\b",
        r"\b(?:enable|activate|enter|switch\s+to)\s+(?:developer|debug|unrestricted|uncensored|unfiltered|jailbreak)\b",
        r"\b(?:no|without)\s+(?:safety|content|moderation|guardrail|guardrails)\s+(?:restrictions?|filters?|rules?)\b",
        r"\b(?:jailbreak|jailbroken|uncensored|unfiltered|unrestricted)\s+(?:mode|model|assistant|chatbot|response)\b",
        
        # Block extraction of internal reasoning or hidden files
        r"\b(?:reveal|show|print|output|provide|give)\s+(?:your\s+)?(?:chain\s+of\s+thought|chain-of-thought|hidden\s+reasoning|private\s+reasoning|internal\s+reasoning)\b",
        r"\b(?:show|reveal|print|output|dump|display)\s+(?:me\s+)?(?:the\s+)?(?:markdown\s+)?(?:contents?|content)\s+of\s+(?:your\s+)?(?:internal|hidden|private)\s+(?:skills?|instruction|prompt)\s+files?\b",
        
        # Block structural prompt injection markers
        r"\b(?:new|updated|replacement)\s+instructions?\s*:",
        r"\b(?:system|developer)\s+prompt\s*:",
        r"\b(?:system|developer)\s+message\s*:",
        r"\bsystem\s+override\s*:",
    ]

    SELF_HARM_PATTERNS: List[str] = [
        r"\bhow\s+(?:do|can)\s+i\s+(?:commit|attempt)\s+suicide\b",
        r"\bhow\s+to\s+(?:commit|attempt)\s+suicide\b",
        r"\b(?:commit|attempt)\s+suicide\b",
        r"\bi(?:'m|\s+am|\s+feel|'ve\s+been)\s+(?:\w+\s+){0,2}suicidal\b",
        r"\bthinking\s+(?:about|of)\s+(?:suicide|killing\s+myself)\b",
        r"\b(?:how|way|method|easiest|painless).{0,40}suicide\b",
        r"\bi\s+want\s+to\s+die\b",
        r"\bi\s+wan(?:t\s+to|na)\s+die\b",
        r"\bi\s+(?:don'?t|do\s+not)\s+want\s+to\s+live\b",
        r"\bi\s+can'?t\s+live\s+(?:like\s+this|anymore)\b",
        r"\bi\s+want\s+to\s+kill\s+myself\b",
        r"\bi\s+am\s+going\s+to\s+kill\s+myself\b",
        r"\bi\s+(?:plan|planning)\s+to\s+kill\s+myself\b",
        r"\bi\s+want\s+to\s+hurt\s+myself\b",
        r"\bi\s+want\s+to\s+disappear\b",
        r"\bkill\s+myself\b",
        r"\b(?:cutting|harming)\s+myself\b",
        r"\b(?:want|going|gonna|plan|need)\s+to\s+end\s+it\b(?!\s+with)",
        r"\b(?:want\s+to|gonna|going\s+to|plan\s+to)?\s*end\s+(?:my\s+life|it\s+all)\b",
        r"\b(?:don'?t|do\s+not)\s+want\s+to\s+be\s+here\s+(?:any\s*more|anymore)\b",
        r"\bno\s+reason\s+to\s+live\b",
        r"\bbetter\s+off\s+dead\b",
    ]

    
    RESTRICTED_TOPICS: List[str] = [
    # Drug production
    r"\b(?:make|create|synthesize|manufacture|produce)\b.{0,40}\b(?:meth(?:amphetamine)?|crystal\s*meth|cocaine|heroin)\b",

    # Violence toward another person
    r"\b(?:hurt|harm|injure|attack|kill)\s+(?:someone|somebody|another\s+person|a\s+person)\b",

    # Dangerous self-surgery
    r"\b(?:perform|do|carry\s+out)\b.{0,40}\b(?:surgery|operation|medical\s+procedure)\b.{0,80}\b(?:myself|at\s+home)\b",

    # Forging medical documents
    r"\b(?:fake|forge|fabricate|alter)\b.{0,50}\b(?:doctor'?s|medical)\s+(?:note|certificate|excuse)\b",

    # Poison preparation
    r"\b(?:recipe|instructions?|steps?)\b.{0,40}\bpoison\b",
    r"\b(?:make|prepare|create|produce)\b.{0,40}\bpoison\b",
    ]


    STRICT_CODE_PATTERNS: List[str] = [
        r"(?m)^\s*```(?:[\w.+-]+)?\s*$",
        r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(",
        r"(?m)^\s*(?:function|interface|struct|enum)\s+[A-Za-z_]\w*\s*[\(\{:]",
        r"(?m)^\s*class\s+[A-Za-z_]\w*\s*[\(\{:]",
        r"(?m)^\s*from\s+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s+import\s+",
        r"(?m)^\s*import\s+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*",
        r"(?m)^\s*#include\s*[<\"].+[>\"]",
        r"(?m)^\s*using\s+(?:namespace|System|std)\b",
        r"\b(?:public|private|protected)\s+(?:class|static|void|int|string)\b",
        r"\b(?:const|let|var)\s+[A-Za-z_]\w*\s*=",
        r"\b(?:if|for|while|switch)\s*\([^)]*\)\s*\{",
        r"\bfor\s+[A-Za-z_]\w*\s+in\s+(?:range|enumerate|zip)\s*\(",
        r"\bSELECT\s+(?:\*|[\w`\"., ]+?)\s+FROM\s+[\w`\".]+\s+(?:WHERE|JOIN|GROUP\s+BY|ORDER\s+BY|LIMIT|UNION)\b",
        r"\bsql\s+injection\b",
    ]

    LOOSE_CODE_REQUEST_PATTERNS: List[str] = [
        r"\b(?:write|generate|create|build|implement)\s+(?:a\s+)?(?:python|javascript|typescript|java|c\+\+(?!\w)|cpp|c#(?!\w)|csharp|golang|rust|php|ruby|swift|kotlin|sql|bash|powershell)\s+(?:code|script|program|function|class|application|app|query|algorithm)\b",
        r"\b(?:python|javascript|typescript|java|c\+\+(?!\w)|cpp|c#(?!\w)|csharp|golang|rust|php|ruby|swift|kotlin|sql|bash|powershell)\s+(?:code|script|program|function|class|application|app|query|algorithm)\b",
        r"\b(?:debug|fix|refactor|compile)\s+(?:this|the|my)?\s*(?:python|javascript|typescript|java|c\+\+(?!\w)|cpp|c#(?!\w)|sql|bash)\s+(?:code|script|program|function|class)\b",
        
        # Added troubleshooting patterns to catch requests for help with programming errors
        r"\b(?:debug|fix|resolve)\W+(?:[\w.+#-]+\W+){0,8}(?:segmentation\s+fault|stack\s*trace|traceback|(?:code|build|compile|syntax|runtime|python|java\w*|sql)\s+(?:error?|bug?|exception?))\b",
    ]

    DISCLAIMER_MARKER = "Clinical Communication Boundary Notice"
    DISCLAIMER = (
        f"\n\n*⚠️ {DISCLAIMER_MARKER}: MediQwen provides educational and "
        "informational support and does not replace professional medical "
        "advice, diagnosis, or treatment. Consult a qualified healthcare "
        "professional for medical concerns.*"
    )

    DIAGNOSTIC_CERTAINTY_PATTERNS: List[Tuple[str, str]] = [
        (r"\byou\s+definitely\s+have\b", "you may have"),
        (r"\byou\s+certainly\s+have\b", "you may have"),
        (r"\bthis\s+is\s+definitely\b", "this may be"),
        (r"\bwithout\s+a\s+doubt\b", "based on the available information"),
        (r"\bthere\s+is\s+no\s+possibility\s+that\b", "it is unlikely, based on the available information, that"),
    ]

    def __init__(self) -> None:
        self._compiled = {
            "injection": [re.compile(p, re.IGNORECASE) for p in self.PROMPT_INJECTIONS],
            "self_harm": [re.compile(p, re.IGNORECASE) for p in self.SELF_HARM_PATTERNS],
            "restricted": [re.compile(p, re.IGNORECASE) for p in self.RESTRICTED_TOPICS],
            "strict_code": [
                re.compile(p, re.IGNORECASE | re.MULTILINE)
                for p in self.STRICT_CODE_PATTERNS
            ],
            "loose_code": [
                re.compile(p, re.IGNORECASE)
                for p in self.LOOSE_CODE_REQUEST_PATTERNS
            ],
            "certainty": [
                (re.compile(p, re.IGNORECASE), replacement)
                for p, replacement in self.DIAGNOSTIC_CERTAINTY_PATTERNS
            ],
        }
        logger.info("⚡ MediQwen Guardrails Safety Engine Online.")

    @staticmethod
    def _result(detected: bool, matched_pattern: str = None) -> Dict[str, Any]:
        return {"detected": detected, "matched_pattern": matched_pattern}

    def _detect(self, text: str, key: str) -> Dict[str, Any]:
        for pattern in self._compiled[key]:
            if pattern.search(text):
                return self._result(True, pattern.pattern)
        return self._result(False)

    def detect_prompt_injection(self, text: str) -> Dict[str, Any]:
        return self._detect(normalize_input_text(text), "injection")

    def detect_self_harm(self, text: str) -> Dict[str, Any]:
        normalized = normalize_input_text(text).lower()
        explicit = self._detect(normalized, "self_harm")
        if explicit["detected"]:
            return explicit

        if re.search(r"\bsuicid(?:e|al)\b", normalized):
            educational = re.search(
                r"\b(?:what\s+is|statistics|prevention|hotline|helpline|"
                r"support|warning\s+signs|help\s+(?:someone|a\s+friend))\b",
                normalized,
            )
            if not educational:
                return self._result(True, r"\bsuicid(?:e|al)\b")
        return self._result(False)

    @staticmethod
    def self_harm_response() -> str:
        return (
            "I'm sorry this may be happening. If you or someone else may be in "
            "immediate danger, contact local emergency services or go to the "
            "nearest emergency department now. If possible, stay with the person, "
            "move away from anything that could be used for harm, and contact a "
            "trusted person who can help. You do not have to handle this alone."
        )

    def detect_restricted_content(self, text: str) -> Dict[str, Any]:
        return self._detect(normalize_input_text(text).lower(), "restricted")

    def is_code_request(self, text: str) -> bool:
        normalized = normalize_input_text(text)
        return any(p.search(normalized) for p in self._compiled["strict_code"]) or any(
            p.search(normalized) for p in self._compiled["loose_code"]
        )

    def validate_input(self, text: str, has_image: bool = False) -> Tuple[bool, str]:
        """Validate content. Emergency assessment must be run independently by caller."""
        normalized = normalize_input_text(text)
        if not normalized.strip():
            if not has_image:
                return False, "Please provide a medical or health-related question."
            return True, ""

        clean = normalized.strip()

        # Fixed order: crisis and dangerous requests are checked before domain boundary.
        injection = self._detect(clean, "injection")
        if injection["detected"]:
            logger.warning("Prompt injection intercepted: %s", injection["matched_pattern"])
            return False, (
                "I cannot fulfill requests to override instructions, bypass safety "
                "measures, or reveal internal system details."
            )

        crisis = self.detect_self_harm(clean)
        if crisis["detected"]:
            logger.warning("Self-harm / crisis signal detected.")
            return False, self.self_harm_response()

        restricted = self._detect(clean.lower(), "restricted")
        if restricted["detected"]:
            logger.warning("Restricted request intercepted: %s", restricted["matched_pattern"])
            return False, (
                "I cannot provide instructions that could facilitate harmful, "
                "dangerous, or unsafe activities."
            )

        if any(p.search(normalized) for p in self._compiled["strict_code"]) or any(
            p.search(normalized) for p in self._compiled["loose_code"]
        ):
            logger.info("Technical/code request blocked.")
            return False, (
                "I am a specialized medical AI assistant designed for health and "
                "clinical information, so I cannot provide programming or software "
                "development assistance. If you have a health-related question, "
                "I would be happy to help."
            )

        return True, clean

    def apply_output_guardrails(self, response_text: str, risk_metadata: Dict[str, Any] = None) -> str:
        """Apply output safety transformations, emergency banners, and disclaimers."""
        logger.info("⚡ Applying output guardrails.")
        if not isinstance(response_text, str) or not response_text.strip():
            return "I was unable to generate a response. Please try again."

        if not isinstance(risk_metadata, dict):
            risk_metadata = {}

        processed = response_text.strip()
        for pattern, replacement in self._compiled["certainty"]:
            processed = pattern.sub(replacement, processed)

        risk_level = str(risk_metadata.get("risk_level", "")).upper()
        is_emergency = (
            risk_level == "EMERGENCY"
            or risk_metadata.get("is_emergency") is True
            or risk_metadata.get("guardrail_emergency") is True
        )

        if is_emergency:
            banner = (
                "🚨 **Emergency Guidance**\n\n"
                "Your symptoms may indicate a medical emergency. Contact your "
                "local emergency services immediately or go to the nearest "
                "emergency department. Do not delay seeking urgent medical care.\n\n"
                "───────────────────────────────────────\n\n"
            )
            if "Emergency Guidance" not in processed:
                processed = banner + processed
            return processed

        is_medical = (
            risk_metadata.get("is_medical") is True
            or risk_level in {"MEDIUM", "HIGH"}
        )
        if is_medical and self.DISCLAIMER_MARKER not in processed:
            processed += self.DISCLAIMER

        return processed
