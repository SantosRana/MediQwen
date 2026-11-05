# src/tools/web_scraper.py

import logging
import hashlib
from typing import List, Dict, Any
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from ddgs import DDGS
import requests

from config.settings import TRUSTED_WEB_SOURCES

logger = logging.getLogger("medigemma_scraper")


class MedicalWebScraper:
    """
    Scrapes safe, whitelisted institutional clinical and nutrition data live
    as a backup fallback whenever local database lookups fail.
    """

    # Domain groupings for domain-specific search routing
    NUTRITION_DOMAINS = ["healthline.com", "hsph.harvard.edu", "eatright.org", "webmd.com"]
    CLINICAL_DOMAINS = ["nhs.uk", "who.int", "mayoclinic.org"]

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

    def _is_allowed_domain(self, url: str, allowed_domains: List[str]) -> bool:
        """Validate the hostname against exact trusted domains and subdomains."""
        try:
            hostname = (urlparse(url).hostname or "").lower().rstrip(".")

            if not hostname:
                return False

            return any(
                hostname == domain or hostname.endswith(f".{domain}")
                for domain in allowed_domains
            )
        except Exception:
            return False

    def fetch_whitelisted_urls(
        self,
        query: str,
        max_results: int = 2,
        domain_type: str = "clinical"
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
                # PASS 1: Individual trusted-domain searches
                # -------------------------------------------------
                for domain in allowed_domains:
                    if len(urls) >= max_results:
                        break

                    domain_query = f"site:{domain} {query}"
                    logger.info("Searching trusted domain: %s", domain_query)

                    try:
                        results = list(
                            ddgs.text(
                                domain_query,
                                max_results=max(3, max_results * 2)
                            )
                        )

                        for result in results:
                            href = result.get("href", "").strip()

                            if not href.startswith(("https://", "http://")):
                                continue

                            if not self._is_allowed_domain(href, allowed_domains):
                                continue

                            clean_path = urlparse(href).path.lower()
                            if clean_path.endswith(excluded_extensions):
                                continue

                            if href not in urls:
                                urls.append(href)

                            if len(urls) >= max_results:
                                break

                    except Exception as exc:
                        logger.warning(
                            "Search failed for %s: %s",
                            domain,
                            exc
                        )
                        continue

                # -------------------------------------------------
                # PASS 2: Broad search fallback
                # -------------------------------------------------
                # Search without site restrictions, but never accept a URL outside the trusted domain list.
                if not urls:
                    logger.info(
                        "Individual domain searches returned no results. Trying broad trusted-filtered search."
                    )

                    try:
                        results = list(
                            ddgs.text(
                                query,
                                max_results=10
                            )
                        )

                        for result in results:
                            href = result.get("href", "").strip()

                            if not href.startswith(("https://", "http://")):
                                continue

                            if not self._is_allowed_domain(href, allowed_domains):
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

    def scrape_to_structured_markdown(self, url: str, query_condition: str) -> List[Dict[str, Any]]:
        """
        Scrapes raw web pages, extracts clean prose, and builds structured,
        metadata-enriched chunks for RAG embedding.
        
        Includes post-redirect hostname verification and HTML Content-Type validation.
        """
        logger.info("📄 Re-structuring text layers into unified MD format from: %s", url)
        try:
            # Execute GET with redirect tracking and timeouts
            response = self.session.get(
                url,
                headers=self.headers,
                timeout=(4, 10),
                allow_redirects=True
            )
            response.raise_for_status()

            # Guardrail 1: Post-redirect domain check
            all_trusted = self.NUTRITION_DOMAINS + self.CLINICAL_DOMAINS
            if not self._is_allowed_domain(response.url, all_trusted):
                logger.warning("🚫 Rejected redirect to untrusted domain: %s", response.url)
                return []

            # Guardrail 2: Verify HTML Content-Type header before parsing
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" not in content_type:
                logger.warning("🚫 Non-HTML response rejected: %s (Type: %s)", response.url, content_type)
                return []

            soup = BeautifulSoup(response.text, "html.parser")

            # Extract title
            page_title = soup.find("h1")
            title_text = page_title.get_text(strip=True) if page_title else query_condition.title()

            # Strip non-semantic elements
            for tag in soup(["script", "style", "nav", "header", "footer", "form", "aside", "iframe"]):
                tag.extract()

            # Collect meaningful paragraphs (> 40 chars)
            paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 40]
            if not paragraphs:
                return []

            # Dynamic domain metadata lookup via central settings using final redirected URL
            parsed_domain = urlparse(response.url).netloc.replace("www.", "")
            matched_key = next((d for d in TRUSTED_WEB_SOURCES if d in parsed_domain), "Trusted Source")
            source_info = TRUSTED_WEB_SOURCES.get(matched_key, {"name": "Trusted Source", "score": 7})

            source_org = source_info["name"]
            trust_score = source_info["score"]

            # Paragraph-aware chunking (preserves complete sentences)
            chunks_payload = []
            chunk_units = []
            current_len = 0

            for p in paragraphs:
                if current_len + len(p) > 600 and chunk_units:
                    chunk_body = "\n".join(chunk_units)
                    semantic_text = f"Context: {query_condition.upper()} guidance from {source_org}.\n{chunk_body}"

                    chunk_id = hashlib.sha256(semantic_text.encode("utf-8")).hexdigest()

                    chunks_payload.append({
                        "id": chunk_id,
                        "text": semantic_text,
                        "metadata": {
                            "source": source_org,
                            "url": response.url,
                            "trust_score": trust_score,
                            "content_type": "cached_web_fallback",
                            "condition": query_condition.lower()
                        }
                    })
                    chunk_units = []
                    current_len = 0

                chunk_units.append(f"- {p}")
                current_len += len(p)

            # Flush residual chunk
            if chunk_units:
                chunk_body = "\n".join(chunk_units)
                semantic_text = f"Context: {query_condition.upper()} guidance from {source_org}.\n{chunk_body}"
                chunk_id = hashlib.sha256(semantic_text.encode("utf-8")).hexdigest()
                chunks_payload.append({
                    "id": chunk_id,
                    "text": semantic_text,
                    "metadata": {
                        "source": source_org,
                        "url": response.url,
                        "trust_score": trust_score,
                        "content_type": "cached_web_fallback",
                        "condition": query_condition.lower()
                    }
                })

            return chunks_payload

        except Exception as e:
            logger.error("❌ Structured markdown parsing failed for %s: %s", url, e)
            return []