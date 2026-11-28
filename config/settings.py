from pathlib import Path
import re


# Model Configuration
MODEL_ID = "mediqwen:latest"  # Direct Ollama /api/chat model naming

# Device & Storage
DEVICE = "auto"  # auto, cuda, cpu, mps
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
CHROMA_COLLECTION_NAME = "medical_kb"

# Embeddings
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

# Safety Controls
ENABLE_SAFETY_CHECKS = True
EVIDENCE_FILTER_ENABLED: bool = True

# Regex Search Tokens & Filler Normalizers
TOKEN_REGEX = re.compile(r"\b\w+\b")

STRUCTURAL_PHRASES = [
    re.compile(r"\bwhat (are|is) (the|its)?\b", re.IGNORECASE),
    re.compile(r"\bhow (can|do) i (treat|manage|prevent)\b", re.IGNORECASE),
    re.compile(r"\btell me about\b", re.IGNORECASE),
]

QUERY_FILLERS = [
    re.compile(r"\bplease\b", re.IGNORECASE),
    re.compile(r"\bcan you\b", re.IGNORECASE),
    re.compile(r"\bcould you\b", re.IGNORECASE),
]


# Intent Keywords for Web Search Scoping

ALLERGY_KEYWORDS = {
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
    "hay fever", "allergic rhinitis",
    "food allergy", "contact allergy",
    "drug allergy", "seasonal allergy",
}


NUTRITION_KEYWORDS = {
    # General nutrition
    "diet", "diets", "dietary",
    "food", "foods", "nutrition", "nutritional",
    "nutrient", "nutrients",
    "meal", "meals", "eating", "eat",
    "intake", "consumption", "feeding",

    # Vitamins
    "vitamin", "vitamins",
    "multivitamin", "multivitamins",
    "vitamin a", "vitamin b", "vitamin c",
    "vitamin d", "vitamin e", "vitamin k",
    "folate", "folic acid",

    # Minerals
    "mineral", "minerals",
    "magnesium", "calcium", "iron",
    "zinc", "potassium", "sodium",
    "selenium", "iodine", "phosphorus",

    # Macronutrients
    "protein", "proteins",
    "carbohydrate", "carbohydrates",
    "carb", "carbs",
    "fat", "fats", "fatty acid", "fatty acids",
    "fiber", "fibers", "fibre", "fibres",
    "sugar", "sugars",
    "starch", "starches",

    # Specific nutrients
    "omega-3", "omega 3", "omega3",
    "omega-6", "omega 6", "omega6",
    "amino acid", "amino acids",
    "antioxidant", "antioxidants",
    "probiotic", "probiotics",
    "prebiotic", "prebiotics",

    # Dietary measurements
    "calorie", "calories",
    "kilocalorie", "kilocalories",
    "macronutrient", "macronutrients",
    "micronutrient", "micronutrients",
    "rda", "recommended daily allowance",
    "daily value", "daily intake",

    # Supplements
    "supplement", "supplements",
    "supplementation", "deficiency",
    "deficiencies",

    # Dietary patterns
    "vegan", "vegetarian",
    "keto", "ketogenic",
    "pescatarian", "mediterranean",
    "gluten-free", "lactose-free",
    "low-carb", "low-fat",
    "high-protein",
}


# FSM & Intent Keywords (Used in run_dialogue_manager)
AFFIRMATION_EXPRESSIONS = {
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
    
}

NEGATION_EXPRESSIONS = {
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
}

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

GENERIC_CONDITION_LABELS = frozenset({
    "general health",
    "general medicine",
    "unknown",
    "overview",
    "notes",
})

NON_TOPIC_WORDS = frozenset({
    "option", "options",
    "way", "ways",
    "method", "methods",
    "kind", "kinds",
    "thing", "things",
    "detail", "details",
    "info", "information",
    "advice", "help",
    "step", "steps",
})

NON_ENTITY_PREDICATE_WORDS = frozenset({
    "much", "many", "more", "else", "other", "another",
    "work", "works", "working", "help", "helps", "helping",
    "safe", "safety", "good", "bad", "better", "worse",
    "normal", "serious", "dangerous", "effective", "harmful",
    "take", "taking", "eat", "eating", "drink", "drinking",
    "use", "used", "using", "apply",
})

PRONOUN_RE = re.compile(
    r"\b(?:it|its|this|that|they|them|these|those)\b",
    re.IGNORECASE,
)

DOMAIN_USAGE_CUE_RE = re.compile(
    r"\b(?:work(?:s|ing)?|help(?:s|ing)?|safe(?:ty)?|take|taking|eat|eating|"
    r"drink|drinking|apply|using|good for|bad for|harmful|effective)\b",
    re.IGNORECASE,
)

# Continuation Patterns (Used in run_dialogue_manager for sameness anchoring)
CONTINUATION_PATTERNS = [
    r"\b(same|previous)\s+(condition|rash|symptom|lesion|spot)\b",
    r"\b(image|photo|picture)\s+of\s+my\s+(?:condition|[a-zA-Z\s]+)\b",
    r"\bdoes\s+this\s+look\s+(similar|like\s+the\s+same)\b",
    r"\b(another|additional)\s+(image|photo|picture)\s+of\s+the\s+same\b",
]

# Trusted Web Domain Scoring for Fallback Search
TRUSTED_WEB_SOURCES = {
    "nhs.uk": {"name": "NHS", "score": 10},
    "who.int": {"name": "WHO", "score": 10},
    "medlineplus.gov": {"name": "MedlinePlus (NIH)", "score": 10},
    "cdc.gov": {"name": "CDC", "score": 10},
    "ods.od.nih.gov": {"name": "NIH Office of Dietary Supplements", "score": 10},
    "nutrition.gov": {"name": "USDA Nutrition.gov", "score": 9},
    "mayoclinic.org": {"name": "Mayo Clinic", "score": 9},
    "hsph.harvard.edu": {"name": "Harvard T.H. Chan School of Public Health", "score": 9},
}

# Regex subject extractor with dynamic term fallback for multimodal turns
MEDICAL_SUBJECT_PATTERNS = [
    # --- Infectious / Zoonotic / Viral (Fixes Rabies & Common Pathogens) ---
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
    r"\b(anemia)\b",
    r"\b(blood clots?|deep vein thrombosis|dvt)\b",
    r"\b(cancers?|tumors?|leukemia|lymphoma)\b",

    # --- Broad Presentation Fallbacks ---
    r"\b(fevers?|infections?|allergic reactions?|inflammation)\b",
    r"\b(fatigue|weight loss|weight gain)\b",
]

# Subject-Bearing Intents (Filtered subset explicitly tied to noun phrases)
SUBJECT_EXTRACTION_INTENTS = (
    "treatment",
    "treatment options",
    "recommended treatment",
    "management options",
    "medication options",
    "how to cure",
    "symptoms",
    "warning signs",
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

# Compile dynamic regex patterns using ONLY subject-bearing intents
_subject_intent_block = "|".join(re.escape(intent) for intent in SUBJECT_EXTRACTION_INTENTS)

DYNAMIC_SUBJECT_PATTERNS = [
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
        r"\bwhat\s+is\s+([^?.!,]+)",
        re.IGNORECASE,
    ),
]

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "yours", 
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their", 
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", 
    "have", "has", "had", "do", "does", "did", "can", "could", "should", "would",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "up", "about", 
    "into", "over", "after", "this", "that", "these", "those"
}

# Expanded Scaffold Set: Combined stop words + conversational query starters
_SCAFFOLD_WORDS = STOPWORDS | {
    "what", "whats", "how", "when", "where", "which", "who", "why", "and", "or",
    "tell", "please", "any", "some", "there", "available", "know", "explain",
    "give", "list", "info", "information",
    # contraction fragments
    "s", "ve", "re", "ll", "d", "t", "m",
    "ive", "im", "dont", "isnt", "cant", "wont", "didnt", "doesnt", "thats", "theres",
}