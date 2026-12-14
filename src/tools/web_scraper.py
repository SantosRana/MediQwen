# src/tools/web_scraper.py

import hashlib
import logging
import re
from typing import Any, Dict, FrozenSet, List, Tuple
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from ddgs import DDGS
import requests

from config.settings import TRUSTED_WEB_SOURCES
from tools.text_utils import is_allowed_domain, match_trusted_source

logger = logging.getLogger("medigemma_scraper")
logging.getLogger("primp").setLevel(logging.WARNING)


# Static-HTML exclusions for any trusted domains that require JS rendering
_NON_STATIC_DOMAINS: FrozenSet[str] = frozenset()

class MedicalWebScraper:
    """
    Scrapes safe, whitelisted institutional clinical and nutrition data live
    as a backup fallback whenever local database lookups fail.
    """

    NUTRITION_DOMAINS: Tuple[str, ...] = tuple(
        domain
        for domain, info in TRUSTED_WEB_SOURCES.items()
        if "nutrition" in info.get("domains", ())
        and domain not in _NON_STATIC_DOMAINS
    )

    CLINICAL_DOMAINS: Tuple[str, ...] = tuple(
        domain
        for domain, info in TRUSTED_WEB_SOURCES.items()
        if "clinical" in info.get("domains", ())
        and domain not in _NON_STATIC_DOMAINS
    )

    _ALL_TRUSTED_DOMAINS: FrozenSet[str] = frozenset(
        NUTRITION_DOMAINS + CLINICAL_DOMAINS
    )

    _NOISE_EXACT: FrozenSet[str] = frozenset({"source", "sources"})
    _NOISE_PREFIXES: Tuple[str, ...] = (
        "reference",
        "read this next",
        "related",
        "more on",
        "about the author",
        "further reading",
    )

    def __init__(self):
        self.session = requests.Session()
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }

    @classmethod
    def _is_noise(cls, header: str) -> bool:
        h = header.lower().strip(" :")
        return h in cls._NOISE_EXACT or h.startswith(cls._NOISE_PREFIXES)

    def fetch_whitelisted_urls(
        self,
        query: str,
        max_results: int = 2,
        domain_type: str = "clinical",
    ) -> List[str]:
        """
        Search trusted institutional domains independently.

        Strategy:
            1. Search individual trusted domains.
            2. Validate every returned URL.
            3. Deduplicate results.
            4. If necessary, perform one broad search and retain only URLs from trusted domains.
        """
        allowed_domains = (
            self.NUTRITION_DOMAINS
            if domain_type == "nutrition"
            else self.CLINICAL_DOMAINS
        )

        if not query or not query.strip():
            logger.warning("Empty web search query.")
            return []

        urls = []
        excluded_extensions = (".pdf", ".xml", ".jpg", ".jpeg", ".png", ".gif")

        try:
            with DDGS() as ddgs:
                # -------------------------------------------------
                # PASS 1: Individual trusted-domain searches (1 URL per domain first)
                # -------------------------------------------------
                overflow_urls = []
                for domain in allowed_domains:
                    if len(urls) >= max_results:
                        break

                    domain_query = f"site:{domain} {query}"
                    logger.debug("Searching trusted domain: %s", domain_query)

                    try:
                        results = list(
                            ddgs.text(
                                domain_query,
                                max_results=max(3, max_results * 2),
                            )
                        )

                        added_for_domain = 0
                        for result in results:
                            href = result.get("href", "").strip()

                            if not href.startswith(("https://", "http://")):
                                continue

                            if not is_allowed_domain(href, allowed_domains):
                                continue

                            clean_path = urlparse(href).path.lower()
                            if clean_path.endswith(excluded_extensions):
                                continue

                            if href in urls or href in overflow_urls:
                                continue

                            if added_for_domain == 0:
                                urls.append(href)
                                added_for_domain += 1
                            else:
                                overflow_urls.append(href)

                    except Exception as exc:
                        logger.warning("Search failed for %s: %s", domain, exc)
                        continue

                if len(urls) < max_results and overflow_urls:
                    for href in overflow_urls:
                        if href not in urls:
                            urls.append(href)
                        if len(urls) >= max_results:
                            break

                # -------------------------------------------------
                # PASS 2: Broad search fallback
                # -------------------------------------------------
                if not urls:
                    logger.info(
                        "Individual domain searches returned no results. Trying broad trusted-filtered search."
                    )

                    try:
                        results = list(
                            ddgs.text(
                                query,
                                max_results=10,
                            )
                        )

                        for result in results:
                            href = result.get("href", "").strip()

                            if not href.startswith(("https://", "http://")):
                                continue

                            if not is_allowed_domain(href, allowed_domains):
                                continue

                            clean_path = urlparse(href).path.lower()
                            if clean_path.endswith(excluded_extensions):
                                continue

                            if href not in urls:
                                urls.append(href)

                            if len(urls) >= max_results:
                                break

                    except Exception as exc:
                        logger.warning("Broad DDGS fallback failed: %s", exc)

        except Exception:
            logger.exception("DDGS initialization failed.")

        urls = list(dict.fromkeys(urls))[:max_results]
        logger.info("Final trusted URLs: %d | %s", len(urls), urls)
        return urls

    @classmethod
    def _extract_sections(cls, root) -> List[Tuple[str, List[str]]]:
        sections, header, units = [], "Overview", []
        for el in root.find_all(["h2", "h3", "p", "li"]):
            if el.name == "li" and el.find("p"):
                continue  # avoid double-counting nested <p> inside <li>
            text = el.get_text(" ", strip=True)
            if el.name in ("h2", "h3"):
                if units and not cls._is_noise(header):
                    sections.append((header, units))
                header, units = text, []
            elif len(text) > (15 if el.name == "li" else 40):
                units.append(text)
        if units and not cls._is_noise(header):
            sections.append((header, units))
        return sections

    def scrape_to_structured_markdown(self, url: str) -> List[Dict[str, Any]]:
        """
        Scrapes raw web pages, extracts clean prose, and builds structured,
        metadata-enriched chunks for RAG embedding.

        Includes post-redirect hostname verification and HTML Content-Type validation.
        """
        logger.debug("📄 Re-structuring text layers into unified MD format from: %s", url)
        try:
            response = self.session.get(
                url,
                headers=self.headers,
                timeout=(4, 10),
                allow_redirects=True,
            )
            if response.status_code == 403:
                logger.warning(
                    "Access denied (403) by source: %s. "
                    "Skipping this URL and continuing with other sources.",
                    url,
                )
                return []
            response.raise_for_status()

            # Guardrail 1: Post-redirect domain check
            if not is_allowed_domain(response.url, self._ALL_TRUSTED_DOMAINS):
                logger.warning("🚫 Rejected redirect to untrusted domain: %s", response.url)
                return []

            # Guardrail 2: Verify HTML Content-Type header before parsing
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" not in content_type:
                logger.warning("🚫 Non-HTML response rejected: %s (Type: %s)", response.url, content_type)
                return []

            soup = BeautifulSoup(response.text, "html.parser")
            raw_doc_title = soup.title.get_text(" ", strip=True) if soup.title else ""

            # Strip non-semantic elements before extracting H1 so header/nav logos are ignored
            for tag in soup(["script", "style", "nav", "header", "footer", "form", "aside", "iframe"]):
                tag.extract()

            content_root = soup.find("article") or soup.find("main") or soup
            page_h1 = content_root.find("h1") or soup.find("h1")
            title_text = page_h1.get_text(" ", strip=True) if page_h1 else ""
            if not title_text and raw_doc_title:
                title_text = re.split(r"\s[|\-–—]\s", raw_doc_title)[0].strip()

            # Shared host/subdomain metadata lookup using final redirected URL
            source_info = match_trusted_source(response.url)
            source_org = source_info["name"]
            trust_score = source_info["score"]
            condition = title_text.strip().lower()

            sections = self._extract_sections(content_root)
            if not sections:
                return []

            chunks_payload = []
            for header, units in sections:
                batch, size = [], 0
                for u in units + [None]:  # None = flush sentinel
                    if u is None or (size + len(u) > 600 and batch):
                        body = "\n".join(f"- {b}" for b in batch)
                        text = f"### Document: {title_text}\n### Section: {header}\n\n{body}"
                        chunks_payload.append({
                            "id": hashlib.sha256(f"{response.url}#{header}#{text}".encode()).hexdigest(),
                            "text": text,
                            "metadata": {
                                "source": source_org,
                                "url": response.url,
                                "trust_score": trust_score,
                                "content_type": "cached_web_fallback",
                                "condition": condition,
                                "title": title_text,
                                "section_header": header,
                            },
                        })
                        batch, size = [], 0
                    if u is not None:
                        batch.append(u)
                        size += len(u)

            return chunks_payload

        except requests.exceptions.HTTPError as exc:
            logger.warning("HTTP error while fetching %s: %s", url, exc)
            return []

        except requests.exceptions.RequestException as exc:
            logger.warning("Network error while fetching %s: %s", url, exc)
            return []

        except Exception as e:
            logger.error("❌ Structured markdown parsing failed for %s: %s", url, e)
            return []