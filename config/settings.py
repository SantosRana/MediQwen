from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, Optional, Pattern, Tuple

# ---------------------------------------------------------------------------
# Paths & Storage
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT  # backward-compatible alias
SKILLS_DIR = PROJECT_ROOT / "config" / "skills"

CHROMA_PERSIST_DIR = str(PROJECT_ROOT / "chroma_db")
CHROMA_COLLECTION_NAME = "medical_kb"

# ---------------------------------------------------------------------------
# Model, Embeddings & Ollama Runtime Configuration
# ---------------------------------------------------------------------------
MODEL_ID = "mediqwen:latest"  # Direct Ollama /api/chat model naming
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

DEVICE = "auto"  # auto, cuda, cpu, mps
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

OLLAMA_CONNECT_TIMEOUT = 10
OLLAMA_VISUAL_READ_TIMEOUT = 360
OLLAMA_GENERATION_READ_TIMEOUT = 600
OLLAMA_VISUAL_TIMEOUT: Tuple[int, int] = (
    OLLAMA_CONNECT_TIMEOUT,
    OLLAMA_VISUAL_READ_TIMEOUT,
)
OLLAMA_GENERATION_TIMEOUT: Tuple[int, int] = (
    OLLAMA_CONNECT_TIMEOUT,
    OLLAMA_GENERATION_READ_TIMEOUT,
)

OLLAMA_NUM_CTX = 4096
OLLAMA_VISUAL_MAX_TOKENS = 128
OLLAMA_DEFAULT_MAX_TOKENS = 512
OLLAMA_EXTENDED_MAX_TOKENS = 768  # multimodal triage & emergency escalations

# ---------------------------------------------------------------------------
# Retrieval, Evidence & Web Cache Thresholds
# ---------------------------------------------------------------------------
EVIDENCE_FILTER_ENABLED: bool = True

LOCAL_RETRIEVAL_K = 8
LOCAL_FINAL_TOP_K = 3
LOCAL_SCORE_THRESHOLD = 0.55

WEB_SEARCH_MAX_RESULTS = 4
WEB_EVIDENCE_KEEP_K = 4
WEB_FALLBACK_TOP_K = 3
MIN_CHUNK_CHARS = 120
MAX_CONTEXT_CHARS = 6500

# Single source of truth for trusted web domains, authority scores, and scopes.
TRUSTED_WEB_SOURCES: Dict[str, Dict[str, Any]] = {
    "nhs.uk": {"name": "NHS", "score": 10, "domains": ("clinical", "nutrition")},
    "who.int": {"name": "WHO", "score": 10, "domains": ("clinical",)},
    "medlineplus.gov": {"name": "MedlinePlus (NIH)", "score": 10, "domains": ("clinical", "nutrition")},
    "cdc.gov": {"name": "CDC", "score": 10, "domains": ("clinical",)},
    "ods.od.nih.gov": {"name": "NIH Office of Dietary Supplements", "score": 10, "domains": ("nutrition",)},
    "nutrition.gov": {"name": "USDA Nutrition.gov", "score": 9, "domains": ("nutrition",)},
    "mayoclinic.org": {"name": "Mayo Clinic", "score": 9, "domains": ("clinical", "nutrition")},
    "hsph.harvard.edu": {"name": "Harvard T.H. Chan School of Public Health", "score": 9, "domains": ("nutrition",)},
}

# ---------------------------------------------------------------------------
# Regex Search Tokens & Filler Normalizers
# ---------------------------------------------------------------------------
TOKEN_REGEX = re.compile(r"\b\w+\b")

STRUCTURAL_PHRASES: Tuple[Pattern[str], ...] = (
    re.compile(r"\bwhat (are|is) (the|its)?\b", re.IGNORECASE),
    re.compile(r"\bhow (can|do) i (treat|manage|prevent)\b", re.IGNORECASE),
    re.compile(r"\btell me about\b", re.IGNORECASE),
)

QUERY_FILLERS: Tuple[Pattern[str], ...] = (
    re.compile(r"\bplease\b", re.IGNORECASE),
    re.compile(r"\bcan you\b", re.IGNORECASE),
    re.compile(r"\bcould you\b", re.IGNORECASE),
)

PRONOUN_RE = re.compile(
    r"\b(?:it|its|this|that|they|them|these|those)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Intent Keywords for Web Search Scoping
ALLERGY_KEYWORDS: FrozenSet[str] = frozenset({
    # Allergy terminology
    "allergy", "allergies", "allergic", "allergen", "allergens",
    "hypersensitivity", "sensitization", "sensitisation",

    # Urticaria and skin reactions
    "hive", "hives", "urticaria",
    "rash", "rashes", "itch", "itching", "itchy",
    "pruritus", "wheal", "wheals",
    "eczema", "dermatitis",
    "angioedema", "swelling", "swollen",
    "redness", "inflammation",

    # Severe allergic reactions
    "anaphylaxis", "anaphylactic",
    "anaphylactoid", "histamine",
    "antihistamine", "antihistamines",

    # Common allergy triggers
    "pollen", "dust", "mold", "mould",
    "pet", "dander", "latex",
    "peanut", "peanuts", "shellfish",
    "seafood", "insect", "insects",
    "stings", "venom",

    # Other allergy-related conditions
    "hay fever",
})

NUTRITION_KEYWORDS: FrozenSet[str] = frozenset({
    # General nutrition
    "diet", "diets", "dietary",
    "food", "foods", "nutrition", "nutritional",
    "nutrient", "nutrients",
    "meal", "meals", "eating", "eat",
    "intake", "consumption", "feeding",

    # Vitamins & minerals
    "vitamin", "vitamins",
    "multivitamin", "multivitamins",
    "folate", "folic acid",
    "mineral", "minerals",
    "magnesium", "calcium", "iron",
    "zinc", "potassium", "sodium",
    "selenium", "iodine", "phosphorus",

    # Macronutrients & specific nutrients
    "protein", "proteins",
    "carbohydrate", "carbohydrates",
    "carb", "carbs",
    "fat", "fats", "fatty acid", "fatty acids",
    "fiber", "fibers", "fibre", "fibres",
    "sugar", "sugars",
    "starch", "starches",
    "omega-3", "omega 3", "omega3",
    "omega-6", "omega 6", "omega6",
    "amino acid", "amino acids",
    "antioxidant", "antioxidants",
    "probiotic", "probiotics",
    "prebiotic", "prebiotics",

    # Dietary measurements & supplements
    "calorie", "calories",
    "kilocalorie", "kilocalories",
    "macronutrient", "macronutrients",
    "micronutrient", "micronutrients",
    "rda", "recommended daily allowance",
    "daily value", "daily intake",
    "supplement", "supplements",
    "supplementation", "deficiency",
    "deficiencies",

    # Dietary patterns
    "vegan", "vegetarian",
    "keto", "ketogenic",
    "pescatarian", "mediterranean",
    "gluten-free", "lactose-free",
})

# ---------------------------------------------------------------------------
# FSM & Clarification Expressions
# ---------------------------------------------------------------------------
AFFIRMATION_EXPRESSIONS: FrozenSet[str] = frozenset({
    "yes",
    "yeah",
    "yep",
    "sure",
    "ok",
    "okay",
    "please",
    "tell me more",
    "go ahead",
    "yes please",
    "sure thing",
    "please do",
    "why not",
    "absolutely",
    "go on",
    "sounds good",
    "carry on",
    "please continue",
    "continue",
    "i'm listening",
})

NEGATION_EXPRESSIONS: FrozenSet[str] = frozenset({
    "no",
    "nope",
    "nah",
    "not really",
    "no thanks",
    "no thank you",
    "incorrect",
    "wrong",
    "neither",
    "cancel",
})

# Brief conversational acknowledgments that preserve an active clinical state
# and subject without triggering retrieval; broader casual turns close the
# clinical episode and clear clinical_subject.
CASUAL_ACK_RE = re.compile(
    r"^(?:thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|"
    r"thank\s+you(?:\s+(?:so\s+much|very\s+much))?|"
    r"got\s+it|okay|ok|alright|cool|understood|i\s+see|"
    r"(?:that\s+)?makes\s+sense|sounds\s+good|nice\s+to\s+meet(?:\s+you)?|"
    r"how(?:'s|\s+is)\s+it\s+going)[!.,\s]*$",
    re.IGNORECASE,
)

# Continuation patterns for explicit generic sameness anchoring on multimodal turns.
# Specific subject continuation (e.g., "image of my <existing_subject>") is built
# dynamically in run_dialogue_manager so a new subject clears stale state.
CONTINUATION_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"\b(same|previous)\s+(condition|rash|symptom|lesion|spot)\b", re.IGNORECASE),
    re.compile(
        r"\b(image|photo|picture)\s+of\s+my\s+(?:condition|rash|symptom|lesion|spot|issue|problem)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdoes\s+this\s+look\s+(similar|like\s+the\s+same)\b", re.IGNORECASE),
    re.compile(r"\b(another|additional)\s+(image|photo|picture)\s+of\s+the\s+same\b", re.IGNORECASE),
)

# ---------------------------------------------------------------------------
# Merged Stopwords, Non-Topic Terms & Scaffold Words
# ---------------------------------------------------------------------------
STOPWORDS: FrozenSet[str] = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "yours",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "should", "would",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "up", "about",
    "into", "over", "after", "this", "that", "these", "those",
})

# Whole-string metadata labels excluded during KB candidate extraction
GENERIC_METADATA_LABELS: FrozenSet[str] = frozenset({
    "general health",
    "general medicine",
})

# Token-level non-entity words, container nouns, predicate modifiers & stopwords
NON_TOPIC_WORDS: FrozenSet[str] = STOPWORDS | frozenset({
    "unknown",
    "overview",
    "notes",
    # Container / filler nouns
    "option", "options",
    "way", "ways",
    "method", "methods",
    "kind", "kinds",
    "thing", "things",
    "detail", "details",
    "advice", "help",
    "step", "steps",
    # Non-entity predicates, qualifiers & action verbs
    "much", "many", "more", "else", "other", "another",
    "work", "works", "working", "helps", "helping",
    "safe", "safety", "good", "bad", "better", "worse",
    "normal", "serious", "dangerous", "effective", "harmful",
    "take", "taking", "eat", "eating", "drink", "drinking",
    "use", "used", "using", "apply",
})

# Stopwords + conversational query starters & contraction fragments
SCAFFOLD_WORDS: FrozenSet[str] = STOPWORDS | frozenset({
    "what", "whats", "how", "when", "where", "which", "who", "why", "and", "or",
    "tell", "please", "any", "some", "there", "available", "know", "explain",
    "give", "list", "info", "information",
    # contraction fragments
    "s", "ve", "re", "ll", "d", "t", "m",
    "ive", "im", "dont", "isnt", "cant", "wont", "didnt", "doesnt", "thats", "theres",
})

# ---------------------------------------------------------------------------
# Precompiled Clinical Subject Patterns & Extraction Helpers
# ---------------------------------------------------------------------------
_RAW_MEDICAL_SUBJECT_PATTERNS: Tuple[str, ...] = (
    # --- Infectious / Zoonotic / Viral ---
    r"\b(rabies|hydrophobia)\b",
    r"\b(tetanus|lockjaw)\b",
    r"\b(sepsis|septicemia)\b",
    r"\b(tuberculosis|tb)\b",
    r"\b(malaria|dengue|zika|cholera|typhoid)\b",
    r"\b(measles|mumps|rubella|chickenpox|shingles|smallpox|mpox)\b",
    r"\b(covid(?:-?19)?|coronavirus|sars)\b",
    r"\b(common colds?|flus?|influenza)\b",
    r"\b(strep(?:tococcal)?\s*(?:throat)?)\b",
    r"\b(mono|mononucleosis)\b",

    # --- Dermatology ---
    r"\b(hives|urticaria)\b",
    r"\b(eczema|dermatitis)\b",
    r"\b(rash(?:es)?|lesion(?:s)?|welts?)\b",
    r"\b(blister(?:s)?|burn(?:s)?)\b",
    r"\b(ringworm|fungal infection|tinea)\b",
    r"\b(psoriasis|acne|rosacea)\b",
    r"\b(hair loss|alopecia)\b",
    r"\b(dandruff)\b",
    r"\b(warts?)\b",

    # --- Cardiovascular ---
    r"\b(angina|heart disease|hypertension|high blood pressure)\b",
    r"\b(chest pain|chest tightness|palpitations?)\b",
    r"\b(arrhythmia|irregular heartbeat)\b",
    r"\b(heart attack|myocardial infarction)\b",
    r"\b(high cholesterol)\b",

    # --- Neurological ---
    r"\b(migraines?|headaches?|strokes?)\b",
    r"\b(numbness|dizziness|fainting|syncope)\b",
    r"\b(seizures?|epilepsy)\b",
    r"\b(tremors?)\b",
    r"\b(vertigo)\b",
    r"\b(memory loss|dementia|alzheimer'?s|confusion)\b",

    # --- Respiratory ---
    r"\b(asthma|pneumonia|bronchitis)\b",
    r"\b(coughs?|coughing|wheezing|shortness of breath|dyspnea)\b",
    r"\b(sore throat)\b",
    r"\b(copd|emphysema)\b",

    # --- Gastrointestinal ---
    r"\b(stomach pain|abdominal pain|diarrhea|constipation)\b",
    r"\b(nausea|vomiting|heartburn|acid reflux|gerd)\b",
    r"\b(bloating)\b",
    r"\b(stomach ulcers?|peptic ulcers?)\b",
    r"\b(hemorrhoids?)\b",
    r"\b(ibs|irritable bowel syndrome|crohn'?s|ulcerative colitis)\b",

    # --- Musculoskeletal ---
    r"\b(arthritis|gout)\b",
    r"\b(joint pain|back pain|muscle strain|neck pain)\b",
    r"\b(sprains?|fractures?|broken bone(?:s)?)\b",
    r"\b(tendinitis|bursitis)\b",
    r"\b(osteoporosis)\b",

    # --- ENT ---
    r"\b(ear infections?|otitis(?:\s+media)?)\b",
    r"\b(tinnitus|ringing in ears?)\b",
    r"\b(hearing loss)\b",
    r"\b(sinusitis|sinus infections?)\b",

    # --- Endocrine / Metabolic / Autoimmune ---
    r"\b(diabetes|diabetic)\b",
    r"\b(hypothyroidism|hyperthyroidism|thyroid disorders?)\b",
    r"\b(obesity)\b",
    r"\b(lupus|rheumatoid arthritis)\b",

    # --- Mental Health ---
    r"\b(anxiety|panic attacks?)\b",
    r"\b(depression|depressive)\b",
    r"\b(insomnia|sleep apnea)\b",
    r"\b(ptsd|post-traumatic stress)\b",
    r"\b(bipolar disorder)\b",

    # --- Ophthalmologic ---
    r"\b(conjunctivitis|pink\s*eye)\b",
    r"\b(blurred vision|double vision|vision loss)\b",
    r"\b(cataracts?|glaucoma)\b",

    # --- Urological / Renal ---
    r"\b(kidney stones?|renal calculi)\b",
    r"\b(urinary tract infections?|uti|bladder infections?)\b",

    # --- Women's Health ---
    r"\b(menstrual cramps|dysmenorrhea)\b",
    r"\b(yeast infections?|vaginosis)\b",

    # --- Allergy / Immune ---
    r"\b(hay fever|seasonal allergies?)\b",
    r"\b(food allerg(?:y|ies))\b",
    r"\b(anaphylaxis|anaphylactic shock)\b",

    # --- Dental / Oral ---
    r"\b(toothaches?|dental pain)\b",
    r"\b(gum disease|gingivitis|periodontitis)\b",
    r"\b(cavit(?:y|ies))\b",

    # --- Hematological & Oncology ---
    # --- Hematological & Oncology ---
    r"\b("
    r"(?:iron|vitamin\s*b12|b12|folate|folic\s+acid)[\s-]+deficiency\s+an(?:e|ae)mia"
    r"|(?:sickle\s+cell|pernicious|aplastic|hemolytic|megaloblastic)\s+an(?:e|ae)mia"
    r"|an(?:e|ae)mia"
    r")\b",
    r"\b(blood clots?|deep vein thrombosis|dvt)\b",
    r"\b(cancers?|tumors?|leukemia|lymphoma)\b",

    # --- Broad Presentation Fallbacks ---
    r"\b(fevers?|infections?|allergic reactions?|inflammation)\b",
    r"\b(fatigue|weight loss|weight gain)\b",
)

MEDICAL_SUBJECT_PATTERNS: Tuple[Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE) for p in _RAW_MEDICAL_SUBJECT_PATTERNS
)

# True clinical synonym groups for bidirectional subject matching in evidence validation.
# Keep distinct conditions (e.g., angina vs. hypertension, IBS vs. Crohn's) separate.
SUBJECT_ALIAS_GROUPS: Tuple[Tuple[str, ...], ...] = (
    # --- Existing groups ---
    ("tuberculosis", "tb"),
    ("heart attack", "myocardial infarction"),
    ("flu", "influenza"),
    ("ibs", "irritable bowel syndrome"),
    ("hives", "urticaria"),
    ("hypertension", "high blood pressure"),
    ("gerd", "acid reflux", "heartburn"),
    ("uti", "urinary tract infection"),
    ("dvt", "deep vein thrombosis"),
    ("ptsd", "post-traumatic stress", "post-traumatic stress disorder"),
    ("pink eye", "conjunctivitis"),
    ("mono", "mononucleosis"),
    ("shingles", "herpes zoster"),
    ("chickenpox", "varicella"),

    # --- Dermatology & Visual Triage ---
    ("eczema", "atopic dermatitis"),
    ("ringworm", "tinea", "tinea corporis"),
    ("athlete's foot", "tinea pedis"),
    ("jock itch", "tinea cruris"),
    ("acne", "acne vulgaris"),
    ("cold sore", "cold sores", "fever blister", "herpes labialis"),
    ("canker sore", "canker sores", "aphthous ulcer", "aphthous ulcers"),
    ("warts", "wart", "verruca", "verrucae"),
    ("boil", "boils", "furuncle"),
    ("stye", "hordeolum"),
    ("dandruff", "seborrheic dermatitis"),
    ("vitiligo", "leukoderma"),
    ("alopecia", "hair loss"),

    # --- Infectious & General Clinical ---
    ("mpox", "monkeypox"),
    ("strep throat", "streptococcal pharyngitis"),
    ("ear infection", "otitis media"),
    ("whooping cough", "pertussis"),
    ("lockjaw", "tetanus"),
    ("hydrophobia", "rabies"),
    
    # --- Additional Clinical Synonym Groups ---
    ("copd", "chronic obstructive pulmonary disease"),
    ("pneumonia", "lung infection"),
    ("asthma", "bronchial asthma"),
    ("stroke", "cerebrovascular accident"),
    ("epilepsy", "seizure disorder"),
    ("anemia", "anaemia"),
    ("osteoporosis", "porous bone disease"),
    ("appendicitis", "inflammation of the appendix"),
    ("cellulitis", "bacterial skin infection"),
    ("oral thrush", "oral candidiasis", "mouth candidiasis"),
)

SUBJECT_ALIASES: Dict[str, Tuple[str, ...]] = {
    term: tuple(alias for alias in group if alias != term)
    for group in SUBJECT_ALIAS_GROUPS
    for term in group
}


def are_subject_aliases(subject_a: Optional[str], subject_b: Optional[str]) -> bool:
    """True when two clinical subject strings are identical or in the same SUBJECT_ALIAS_GROUPS entry."""
    a = (subject_a or "").strip().lower()
    b = (subject_b or "").strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True
    return b in SUBJECT_ALIASES.get(a, ())

def match_medical_subject(text: str) -> Optional[str]:
    """Return the earliest medical subject match (breaking ties by longest span)."""
    best_match: Optional[re.Match[str]] = None
    best_key: Optional[Tuple[int, int]] = None

    for pattern in MEDICAL_SUBJECT_PATTERNS:
        match = pattern.search(text)
        if match:
            span_text = match.group(1).strip()
            # Earliest start index wins; longest span breaks ties at the same start.
            key = (match.start(1), -len(span_text))
            if best_key is None or key < best_key:
                best_key = key
                best_match = match

    return best_match.group(1).strip() if best_match else None


# Subject-Bearing Intents (Filtered subset explicitly tied to noun phrases)
SUBJECT_EXTRACTION_INTENTS: Tuple[str, ...] = (
    "treatment",
    "treatment options",
    "recommended treatment",
    "management options",
    "medication options",
    "how to cure",
    "symptoms",
    "symptom",
    "warning signs",
    "signs",
    "sign",
    "causes",
    "cause",
    "prevention",
    "preventive measures",
    "diagnosis",
    "complications",
    "side effects",
    "risks",
    "guidelines",
    "clinical guidelines",
    "recommendations",
    "clinical recommendations",
    "management guidelines",
    "function",
    "functions",
    "role",
    "roles",
    "importance",
    "benefits",
    "uses",
    "deficiency",
)

_subject_intent_block = "|".join(
    re.escape(intent) for intent in SUBJECT_EXTRACTION_INTENTS
)

DYNAMIC_SUBJECT_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(
        rf"\b(?:{_subject_intent_block})\s+"
        r"(?:of|for|about|on)\s+"
        r"([^?.!,]+?)(?:\s+\b(?:and|but|or)\b|[?.!,]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow\s+is\s+([^?.!,]+?)\s+"
        r"(?:treated|managed|diagnosed|prevented)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+is\s+([^?.!,]+?)(?:\s+\b(?:and|but|or)\b|[?.!,]|$)",
        re.IGNORECASE,
    ),
)
