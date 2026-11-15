from dataclasses import dataclass, field
from typing import List, Optional

from rag.evidence_validator import (
    INSUFFICIENT,
    PARTIAL,
    SUFFICIENT,
    validate_evidence,
)


@dataclass
class FakeDoc:
    page_content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class FakeIntent:
    intents: List[str] = field(default_factory=list)
    subject: Optional[str] = None
    user_query: str = ""
    clean_query: str = ""

    def __post_init__(self):
        if not self.user_query and self.clean_query:
            self.user_query = self.clean_query
        elif not self.clean_query and self.user_query:
            self.clean_query = self.user_query

def test_empty_candidates_returns_insufficient():
    kept, status, reason = validate_evidence([], FakeIntent(intents=["treatment"], subject="urticaria"))
    assert kept == []
    assert status == INSUFFICIENT
    assert reason == "no_candidates"


def test_wrong_condition_is_dropped_as_subject_mismatch():
    docs = [
        FakeDoc(
            page_content="Eczema is treated with topical corticosteroids and emollients.",
            metadata={"condition": "Eczema", "title": "Eczema", "section_header": "Treatment"},
        )
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["treatment"], subject="urticaria")
    )
    assert kept == []
    assert status == INSUFFICIENT
    assert reason == "subject_mismatch"


def test_multi_word_condition_partial_overlap_does_not_reach_sufficient():
    # "heart failure" shares "heart" with "heart attack", so it must stay rank-1 (PARTIAL), not rank-2
    docs = [
        FakeDoc(
            page_content="Heart failure treatment includes ACE inhibitors and diuretics.",
            metadata={"condition": "Heart Failure", "title": "Heart Failure", "section_header": "Treatment"},
        )
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["treatment"], subject="heart attack")
    )
    assert len(kept) == 1
    assert status == PARTIAL
    assert reason == "subject_unverified"


def test_promotes_matching_intent_chunk_beyond_top_3_to_sufficient():
    docs = [
        FakeDoc("Urticaria causes itchy wheals.", {"condition": "Urticaria", "section_header": "Symptoms"}),
        FakeDoc("Urticaria may be triggered by foods.", {"condition": "Urticaria", "section_header": "Causes"}),
        FakeDoc("Urticaria is diagnosed clinically.", {"condition": "Urticaria", "section_header": "Diagnosis"}),
        FakeDoc("Second-generation antihistamines treat urticaria.", {"condition": "Urticaria", "section_header": "Treatment"}),
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["treatment"], subject="urticaria"), keep=3
    )
    assert status == SUFFICIENT
    assert reason == "ok"
    assert len(kept) == 3
    assert kept[0].metadata["section_header"] == "Treatment"


def test_partial_when_one_requested_intent_is_missing():
    docs = [
        FakeDoc("Urticaria causes itchy wheals.", {"condition": "Urticaria", "section_header": "Symptoms"}),
        FakeDoc("Urticaria triggers include medications.", {"condition": "Urticaria", "section_header": "Causes"}),
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["causes", "treatment"], subject="urticaria")
    )
    assert status == PARTIAL
    assert reason == "no_evidence_for:treatment"
    assert len(kept) == 2


def test_body_only_alias_or_web_chunk_returns_partial_subject_unverified():
    docs = [
        FakeDoc(
            page_content="Hives (urticaria) are managed with non-sedating antihistamines.",
            metadata={"condition": "General Health", "title": "Skin Conditions", "section_header": "Management"},
        )
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["treatment"], subject="urticaria")
    )
    assert len(kept) == 1
    assert status == PARTIAL
    assert reason == "subject_unverified"


def test_no_subject_query_resolves_to_subject_unverified_when_docs_exist():
    docs = [
        FakeDoc(
            page_content="Common side effects include drowsiness and dry mouth.",
            metadata={"condition": "Antihistamines", "section_header": "Side Effects"},
        )
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["side_effects"], subject=None, clean_query="what are the side effects")
    )
    assert len(kept) == 1
    assert status == PARTIAL
    assert reason == "subject_unverified"
    
def test_definition_query_promotes_overview_to_sufficient():
    docs = [
        FakeDoc("Hypertension treatments include ACE inhibitors.", {"condition": "Hypertension", "section_header": "Treatments"}),
        FakeDoc("Hypertension prevention includes low salt intake.", {"condition": "Hypertension", "section_header": "Prevention"}),
        FakeDoc("Hypertension symptoms are often silent.", {"condition": "Hypertension", "section_header": "Symptoms"}),
        FakeDoc("High blood pressure (hypertension) is persistent elevated arterial pressure.", {"condition": "Hypertension", "section_header": "Overview"}),
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=[], subject="hypertension"), keep=3
    )
    assert status == SUFFICIENT
    assert reason == "ok"
    assert kept[0].metadata["section_header"] == "Overview"


def test_prognosis_intent_matches_outlook_and_duration():
    docs = [
        FakeDoc("Most cases resolve within 1 to 2 weeks.", {"condition": "Bronchitis", "section_header": "Duration"}),
    ]
    kept, status, reason = validate_evidence(
        docs, FakeIntent(intents=["prognosis"], subject="bronchitis")
    )
    assert status == SUFFICIENT
    assert reason == "ok"
    assert len(kept) == 1