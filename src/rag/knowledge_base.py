"""
Medical knowledge-base builder for MediQwen.

Parses Markdown with flat front matter, creates reproducible source-aware
chunk IDs, injects parent document context into chunk bodies, enforces
strict character bounds with prefix accounting, handles trailing character-bounded
overlap, retains all non-empty content chunks, replaces previously parsed chunks 
for the same source, and validates metadata before ChromaDB ingestion.
"""

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union


@dataclass
class MedicalChunk:
    chunk_id: str
    text: str
    raw_text: str  # Preserved original text for audit/display
    metadata: Dict[str, Any]


class MedicalKnowledgeBaseBuilder:
    FRONT_MATTER_RE = re.compile(
        r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)",
        re.DOTALL | re.MULTILINE,
    )
    H1_RE = re.compile(r"^[ \t]*#[ \t]+(.+?)[ \t]*$", re.MULTILINE)
    H2_SPLIT_RE = re.compile(r"(?=^##[ \t]+)", re.MULTILINE)
    HEADING_RE = re.compile(
        r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE
    )

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        min_chunk_chars: int = 80,
        max_chunk_chars: int = 1800,
        chunk_overlap: int = 150,
        skip_headers: Optional[Set[str]] = None,
    ) -> None:
        # Constructor Validation
        if min_chunk_chars <= 0:
            raise ValueError(f"min_chunk_chars must be positive, got {min_chunk_chars}")
        if max_chunk_chars <= min_chunk_chars:
            raise ValueError(
                f"max_chunk_chars ({max_chunk_chars}) must be greater than min_chunk_chars ({min_chunk_chars})"
            )
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
        if chunk_overlap >= max_chunk_chars:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than max_chunk_chars ({max_chunk_chars})"
            )

        self.root_dir = Path(root_dir).resolve() if root_dir else None
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        self.skip_headers = {
            self._slug(h)
            for h in (skip_headers if skip_headers is not None else {"notes"})
        }
        self.chunks: List[MedicalChunk] = []
        self._source_chunk_ids: Dict[str, Set[str]] = {}

    @staticmethod
    def _parse_scalar(value: str) -> Any:
        """Parse a small, flat subset of YAML scalar values."""
        value = value.strip()
        if not value:
            return ""

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            return value[1:-1]

        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if lowered in {"null", "none", "~"}:
            return None

        if re.fullmatch(r"[+-]?\d+", value):
            try:
                return int(value)
            except ValueError:
                return value

        if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", value):
            try:
                number = float(value)
                return number if math.isfinite(number) else value
            except ValueError:
                return value

        if value.startswith(("[", "{", "|", ">")):
            raise ValueError(
                f"Unsupported front-matter value {value!r}; use a flat scalar or a YAML parser."
            )
        return value

    def _parse_front_matter(self, content: str) -> Tuple[Dict[str, Any], str]:
        """Extract flat front matter; fail clearly on malformed opening blocks."""
        if not content.startswith("---"):
            return {}, content

        match = self.FRONT_MATTER_RE.match(content)
        if not match:
            first_line = content.splitlines()[0] if content.splitlines() else ""
            if first_line.strip() == "---":
                raise ValueError("Front matter opening delimiter has no valid closing delimiter.")
            return {}, content

        metadata: Dict[str, Any] = {}
        for line_number, line in enumerate(match.group(1).splitlines(), start=2):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            if stripped.startswith("```"):
                raise ValueError(
                    f"Unexpected code fence in front matter "
                    f"at line {line_number}: {line!r}")
                
            if ":" not in line:
                raise ValueError(f"Invalid front-matter line {line_number}: {line!r}")

            key, raw_value = line.split(":", 1)
            key = key.strip()
            if not key:
                raise ValueError(f"Empty front-matter key on line {line_number}.")
            if key in metadata:
                raise ValueError(f"Duplicate front-matter key: {key!r}")
            metadata[key] = self._parse_scalar(raw_value)

        return metadata, content[match.end():]

    def _source_key(self, file_path: Path) -> str:
        resolved = file_path.resolve()
        if self.root_dir:
            try:
                return resolved.relative_to(self.root_dir).as_posix()
            except ValueError:
                pass
        return resolved.as_posix()

    @staticmethod
    def _slug(value: str) -> str:
        return re.sub(r"\s+", " ", value.strip().lower())

    def _make_chunk_id(self, source_key: str, section_path: str, occurrence: int, part: int = 0) -> str:
        """Create stable IDs; source paths, occurrences, and sub-parts disambiguate."""
        seed = f"{source_key}::{self._slug(section_path)}::{occurrence}"
        if part:
            seed += f"::part{part}"
        seed = seed.casefold()
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
        return f"chunk_{digest}"

    @staticmethod
    def _clean_metadata_value(value: Any, key: str) -> Any:
        """Restrict Chroma metadata to portable scalar types."""
        if value is None:
            return ""
        if isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"Metadata field {key!r} must be finite.")
            return value
        raise ValueError(
            f"Metadata field {key!r} has unsupported type {type(value).__name__}; use a scalar value."
        )

    def _get_trailing_overlap(self, text: str) -> str:
        """Extract up to chunk_overlap trailing characters at a word boundary."""
        if not text or self.chunk_overlap <= 0:
            return ""
        if len(text) <= self.chunk_overlap:
            return text

        candidate = text[-self.chunk_overlap:]
        # Find first whitespace to avoid cutting mid-word
        space_idx = candidate.find(" ")
        if space_idx != -1 and space_idx < len(candidate) - 1:
            return candidate[space_idx + 1:]
        return candidate

    def _split_text_bounded(self, text: str, max_limit: int) -> List[str]:
        """
        Splits text with fallback layers (double-newline -> single-newline -> 
        sentences -> word boundaries -> character force-split) ensuring no 
        sub-chunk ever exceeds max_limit, even with overlap.
        """
        if max_limit <= 0:
            raise ValueError(f"max_limit must be greater than 0, got {max_limit}")

        if len(text) <= max_limit:
            return [text]

        # Pass 1: split on double paragraph breaks
        segments = text.split("\n\n")
        
        # Pass 2: split single newlines if double newlines didn't break it down
        if len(segments) == 1:
            segments = text.split("\n")
            
        # Pass 3: split on sentence boundaries
        if len(segments) == 1:
            segments = re.split(r"(?<=[.!?])\s+", text)

        # Pass 4: word-boundary + character force-split for segments exceeding max_limit
        refined_segments: List[str] = []
        for seg in segments:
            if len(seg) <= max_limit:
                refined_segments.append(seg)
            else:
                words = seg.split(" ")
                curr_words: List[str] = []
                curr_len = 0
                for w in words:
                    # Handle individual words longer than max_limit
                    if len(w) > max_limit:
                        if curr_words:
                            refined_segments.append(" ".join(curr_words))
                            curr_words = []
                            curr_len = 0
                        # Hard-slice long word into chunks of max_limit
                        for i in range(0, len(w), max_limit):
                            refined_segments.append(w[i : i + max_limit])
                        continue

                    w_len = len(w) + (1 if curr_words else 0)
                    if curr_len + w_len > max_limit and curr_words:
                        refined_segments.append(" ".join(curr_words))
                        curr_words = [w]
                        curr_len = len(w)
                    else:
                        curr_words.append(w)
                        curr_len += w_len

                if curr_words:
                    refined_segments.append(" ".join(curr_words))

        # Assemble segments into chunk payloads up to max_limit with hard overlap bounds
        chunks: List[str] = []
        current_str = ""

        for seg in refined_segments:
            seg = seg.strip()
            if not seg:
                continue

            if not current_str:
                current_str = seg
            elif len(current_str) + 2 + len(seg) <= max_limit:
                current_str += "\n\n" + seg
            else:
                chunks.append(current_str)
                overlap = self._get_trailing_overlap(current_str)
                
                # Verify overlap + seg fits strictly within max_limit; drop overlap if it causes overflow
                if overlap and (len(overlap) + 2 + len(seg) <= max_limit):
                    current_str = overlap + "\n\n" + seg
                else:
                    current_str = seg

        if current_str:
            chunks.append(current_str)

        return chunks

    def _build_chunks(self, path: Path, content: str) -> Tuple[str, List[MedicalChunk]]:
        """Parse file text into context-injected, length-bounded chunks."""
        file_metadata, clean_content = self._parse_front_matter(content)
        
        condition = file_metadata.setdefault("condition", path.stem.replace("_", " ").title())
        file_metadata.setdefault("source", "local_file")
        file_metadata.setdefault("category", "General Medicine")
        
        source_key = self._source_key(path)
        file_metadata["source_path"] = source_key

        title_match = self.H1_RE.search(clean_content)
        if title_match:
            document_title = title_match.group(1).strip()
            file_metadata.setdefault("title", document_title)
            clean_content = clean_content[:title_match.start()] + clean_content[title_match.end():]
        else:
            document_title = str(file_metadata.get("title", condition))

        sections = self.H2_SPLIT_RE.split(clean_content)
        new_chunks: List[MedicalChunk] = []
        heading_occurrences: Dict[str, int] = {}

        for section in sections:
            raw_section_text = section.strip()
            if not raw_section_text:
                continue

            heading_match = self.HEADING_RE.match(raw_section_text)
            section_header = heading_match.group(1).strip() if heading_match else "Overview"
            if self._slug(section_header) in self.skip_headers:
                continue

            # Optional cleanup: strip duplicate first heading line since context_prefix injects it
            if heading_match:
                raw_section_text = raw_section_text[heading_match.end():].strip()
                if not raw_section_text:
                    continue
                
            occurrence_key = self._slug(section_header)
            heading_occurrences[occurrence_key] = heading_occurrences.get(occurrence_key, 0) + 1

            # CONTEXT INJECTION: Prepend document title and section header into chunk text
            context_prefix = f"### Document: {document_title}\n### Section: {section_header}\n\n"
            
            # C. PREFIX ACCOUNTING: Subtract prefix length from max_chunk_chars for body splitting
            body_limit = self.max_chunk_chars - len(context_prefix)
            if body_limit <= 0:
                raise ValueError(
                    f"Context prefix ({len(context_prefix)} chars) exceeds or equals "
                    f"max_chunk_chars ({self.max_chunk_chars}). Increase max_chunk_chars."
                )

            # A & B. Split raw body with hard bounds and word-boundary overlaps
            sub_texts = self._split_text_bounded(raw_section_text, body_limit)

            for sub_idx, raw_piece in enumerate(sub_texts):
                raw_body = raw_piece.strip()
                
                # 3. SHORT CONTENT RETENTION: Preserve all non-empty chunks
                if not raw_body:
                    continue

                subtext = f"{context_prefix}{raw_body}"

                chunk_metadata = dict(file_metadata)
                chunk_metadata["section_header"] = section_header
                chunk_metadata["char_count"] = len(subtext)
                chunk_metadata["word_count"] = len(subtext.split())
                chunk_metadata["has_bullet_points"] = bool(re.search(r"^\s*[-*•]\s+", subtext, re.M))

                safe_metadata = {
                    key: self._clean_metadata_value(value, key)
                    for key, value in chunk_metadata.items()
                }

                chunk_id = self._make_chunk_id(
                    source_key,
                    f"{document_title} > {section_header}",
                    heading_occurrences[occurrence_key],
                    sub_idx,
                )

                new_chunks.append(
                    MedicalChunk(
                        chunk_id=chunk_id,
                        text=subtext,          # Context-injected text for embedding
                        raw_text=raw_body,     # Original text preserved for display/audit
                        metadata=safe_metadata,
                    )
                )

        return source_key, new_chunks

    def parse_markdown(
        self, file_path: Union[str, Path], *, strict: bool = True
    ) -> List[MedicalChunk]:
        """Parse one Markdown file and replace its previously tracked chunks."""
        path = Path(file_path)
        if not path.exists():
            message = f"Medical knowledge source not found: {path}"
            if strict:
                raise FileNotFoundError(message)
            print(f"WARNING: {message}")
            return []
        if not path.is_file():
            message = f"Medical knowledge source is not a file: {path}"
            if strict:
                raise ValueError(message)
            print(f"WARNING: {message}")
            return []

        content = path.read_text(encoding="utf-8-sig")

        try:
            source_key, new_chunks = self._build_chunks(path, content)
        except ValueError as exc:
            err_msg = f"Failed to parse {path}: {exc}"
            if strict:
                raise ValueError(err_msg) from exc
            print(f"WARNING: skipping {path}: {err_msg}")
            return []

        old_ids = self._source_chunk_ids.get(source_key, set())
        self.chunks = [chunk for chunk in self.chunks if chunk.chunk_id not in old_ids]
        self.chunks.extend(new_chunks)
        self._source_chunk_ids[source_key] = {chunk.chunk_id for chunk in new_chunks}
        return new_chunks

    def parse_many(
        self, file_paths: List[Union[str, Path]], *, strict: bool = True
    ) -> List[MedicalChunk]:
        """Parse multiple sources, failing fast by default if one source is invalid."""
        parsed: List[MedicalChunk] = []
        for file_path in file_paths:
            parsed.extend(self.parse_markdown(file_path, strict=strict))
        return parsed

    def get_all_formatted_chunks(self) -> List[Dict[str, Any]]:
        """Return dictionaries expected by MedicalVectorStore.add_documents()."""
        return [
            {
                "id": chunk.chunk_id,
                "content": chunk.text,
                "metadata": {**dict(chunk.metadata), "raw_text": chunk.raw_text},
            }
            for chunk in self.chunks
        ]

    def print_statistics(self) -> None:
        """Report chunk counts and missing curation metadata."""
        if not self.chunks:
            print("No chunks currently tracked in memory.")
            return

        print("\n" + "=" * 56)
        print("MEDIQWEN MEDICAL KNOWLEDGE BASE SUMMARY")
        print("=" * 56)
        print(f"Total chunks: {len(self.chunks)}")

        conditions = sorted({str(c.metadata.get("condition", "unknown")) for c in self.chunks})
        sources = sorted({str(c.metadata.get("source", "unknown")) for c in self.chunks})
        categories = sorted({str(c.metadata.get("category", "unknown")) for c in self.chunks})
        print(f"Unique conditions ({len(conditions)}): {', '.join(conditions)}")
        print(f"Sources ({len(sources)}): {', '.join(sources)}")
        print(f"Categories ({len(categories)}): {', '.join(categories)}")

        missing_trust = sorted({
            str(c.metadata.get("condition", "unknown"))
            for c in self.chunks
            if "trust_score" not in c.metadata or c.metadata["trust_score"] == ""
        })
        missing_reviewed = sorted({
            str(c.metadata.get("condition", "unknown"))
            for c in self.chunks
            if "last_reviewed" not in c.metadata or c.metadata["last_reviewed"] == ""
        })

        if missing_trust:
            print(f"Missing trust_score for {len(missing_trust)} condition(s): {', '.join(missing_trust)}")
        if missing_reviewed:
            print(f"Missing last_reviewed for {len(missing_reviewed)} condition(s): {', '.join(missing_reviewed)}")
        if not missing_trust and not missing_reviewed:
            print("All chunks have trust_score and last_reviewed metadata.")
        print("=" * 56)