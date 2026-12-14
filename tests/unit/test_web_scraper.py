# tests/unit/test_web_scraper.py
"""
Deterministic unit tests for src/tools/web_scraper.py:
- Noise heading detection (_is_noise)
- Whitelisted URL search: per-domain diversity, overflow backfill, extension/scheme filtering,
  nutrition vs. clinical domain routing, and Pass 2 broad search fallback
- HTML-to-Markdown scraping: post-redirect domain guard, Content-Type filtering,
  non-semantic tag stripping, H1/<title> fallback, section extraction, and ~600-char chunking
"""

from types import SimpleNamespace
from typing import Dict, List
import pytest
import requests

import tools.web_scraper as scraper_mod
from tools.web_scraper import MedicalWebScraper


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------

class FakeDDGS:
    """Configurable DDGS context-manager replacement."""

    def __init__(self, responses_by_query: Dict[str, List[Dict[str, str]]], fail_queries=None):
        self.responses_by_query = responses_by_query
        self.fail_queries = set(fail_queries or ())
        self.seen_queries: List[str] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def text(self, query: str, max_results: int = 5):
        self.seen_queries.append(query)
        if query in self.fail_queries:
            raise RuntimeError(f"Simulated DDGS timeout for {query}")
        return list(self.responses_by_query.get(query, []))[:max_results]


def _make_http_response(
    url: str,
    text: str = "",
    status_code: int = 200,
    content_type: str = "text/html; charset=utf-8",
):
    def _raise_for_status():
        if status_code >= 400:
            err = requests.exceptions.HTTPError(f"HTTP {status_code}")
            err.response = SimpleNamespace(status_code=status_code)
            raise err

    return SimpleNamespace(
        url=url,
        text=text,
        status_code=status_code,
        headers={"Content-Type": content_type},
        raise_for_status=_raise_for_status,
    )


# ---------------------------------------------------------------------------
# 1. Noise Heading Filtering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "header,expected",
    [
        ("Source", True),
        ("Sources:", True),
        ("References", True),
        ("Read this next: More tips", True),
        ("Related articles", True),
        ("More on angina", True),
        ("About the author", True),
        ("Further reading", True),
        ("Symptoms", False),
        ("Treatment and management", False),
        ("Overview", False),
    ],
)
def test_is_noise_identifies_non_clinical_footer_headings(header, expected):
    assert MedicalWebScraper._is_noise(header) is expected


# ---------------------------------------------------------------------------
# 2. Whitelisted URL Discovery (fetch_whitelisted_urls)
# ---------------------------------------------------------------------------

def test_fetch_whitelisted_urls_empty_query_returns_empty(monkeypatch):
    def _unexpected_ddgs():
        raise AssertionError("DDGS should not be called for empty queries")

    monkeypatch.setattr(scraper_mod, "DDGS", _unexpected_ddgs)
    scraper = MedicalWebScraper()
    assert scraper.fetch_whitelisted_urls("") == []
    assert scraper.fetch_whitelisted_urls("   ") == []


def test_fetch_whitelisted_urls_enforces_domain_diversity_and_filters_bad_links(monkeypatch):
    scraper = MedicalWebScraper()
    first_domain, second_domain = scraper.CLINICAL_DOMAINS[0], scraper.CLINICAL_DOMAINS[1]

    fake_ddgs = FakeDDGS(
        responses_by_query={
            f"site:{first_domain} angina": [
                # Invalid scheme, untrusted domain, and .pdf must all be skipped
                {"href": "javascript:void(0)"},
                {"href": "https://untrusted-blog.example.com/angina"},
                {"href": f"https://www.{first_domain}/angina-leaflet.pdf"},
                {"href": f"https://www.{first_domain}/conditions/angina/"},
                {"href": f"https://www.{first_domain}/conditions/angina/treatment/"},
            ],
            f"site:{second_domain} angina": [
                {"href": f"https://www.{second_domain}/health-topics/angina"},
            ],
        }
    )
    monkeypatch.setattr(scraper_mod, "DDGS", lambda: fake_ddgs)

    urls = scraper.fetch_whitelisted_urls("angina", max_results=2, domain_type="clinical")
    # Pass 1 picks 1 primary URL from first_domain and 1 primary URL from second_domain
    assert urls == [
        f"https://www.{first_domain}/conditions/angina/",
        f"https://www.{second_domain}/health-topics/angina",
    ]


def test_fetch_whitelisted_urls_backfills_from_overflow_and_uses_nutrition_domains(monkeypatch):
    scraper = MedicalWebScraper()
    nut_domain_1 = scraper.NUTRITION_DOMAINS[0]

    fake_ddgs = FakeDDGS(
        responses_by_query={
            f"site:{nut_domain_1} vitamin d": [
                {"href": f"https://www.{nut_domain_1}/nutrition/vitamin-d-1"},
                {"href": f"https://www.{nut_domain_1}/nutrition/vitamin-d-2"},
            ],
        }
    )
    monkeypatch.setattr(scraper_mod, "DDGS", lambda: fake_ddgs)

    urls = scraper.fetch_whitelisted_urls("vitamin d", max_results=2, domain_type="nutrition")
    assert urls == [
        f"https://www.{nut_domain_1}/nutrition/vitamin-d-1",
        f"https://www.{nut_domain_1}/nutrition/vitamin-d-2",
    ]
    assert all(q.startswith("site:") for q in fake_ddgs.seen_queries)


def test_fetch_whitelisted_urls_falls_back_to_broad_search_when_pass1_empty(monkeypatch):
    scraper = MedicalWebScraper()
    trusted_host = scraper.CLINICAL_DOMAINS[0]

    fake_ddgs = FakeDDGS(
        responses_by_query={
            "rare condition xyz": [
                {"href": "https://random-forum.example.org/thread"},
                {"href": f"https://www.{trusted_host}/conditions/rare-xyz"},
                {"href": f"https://www.{trusted_host}/conditions/rare-xyz"},  # duplicate
            ]
        }
    )
    monkeypatch.setattr(scraper_mod, "DDGS", lambda: fake_ddgs)

    urls = scraper.fetch_whitelisted_urls("rare condition xyz", max_results=2, domain_type="clinical")
    assert "rare condition xyz" in fake_ddgs.seen_queries
    assert urls == [f"https://www.{trusted_host}/conditions/rare-xyz"]


# ---------------------------------------------------------------------------
# 3. HTML-to-Markdown Scraping & Security Guardrails
# ---------------------------------------------------------------------------

def test_scrape_rejects_post_redirect_untrusted_domain(monkeypatch):
    scraper = MedicalWebScraper()
    monkeypatch.setattr(
        scraper.session,
        "get",
        lambda *args, **kwargs: _make_http_response(
            url="https://evil-phishing-site.example.com/angina",
            text="<html><body><h1>Angina</h1><p>Malicious payload text that is long enough.</p></body></html>",
        ),
    )

    chunks = scraper.scrape_to_structured_markdown("https://www.nhs.uk/redirect-out")
    assert chunks == []


def test_scrape_rejects_non_html_content_type(monkeypatch):
    scraper = MedicalWebScraper()
    monkeypatch.setattr(
        scraper.session,
        "get",
        lambda *args, **kwargs: _make_http_response(
            url="https://www.nhs.uk/api/data.json",
            text='{"title": "Angina"}',
            content_type="application/json",
        ),
    )

    chunks = scraper.scrape_to_structured_markdown("https://www.nhs.uk/api/data.json")
    assert chunks == []


@pytest.mark.parametrize("status_code", [403, 500])
def test_scrape_handles_http_errors_gracefully(monkeypatch, status_code):
    scraper = MedicalWebScraper()
    monkeypatch.setattr(
        scraper.session,
        "get",
        lambda *args, **kwargs: _make_http_response(
            url="https://www.nhs.uk/conditions/angina/",
            status_code=status_code,
        ),
    )

    assert scraper.scrape_to_structured_markdown("https://www.nhs.uk/conditions/angina/") == []


def test_scrape_handles_network_exception_gracefully(monkeypatch):
    scraper = MedicalWebScraper()

    def _raise_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout("Read timed out")

    monkeypatch.setattr(scraper.session, "get", _raise_timeout)
    assert scraper.scrape_to_structured_markdown("https://www.nhs.uk/conditions/angina/") == []


def test_scrape_extracts_clean_sections_dedups_nested_li_p_and_splits_long_batches(monkeypatch):
    scraper = MedicalWebScraper()
    long_p1 = "Angina chest pain typically feels like pressure, tightness, or squeezing in the chest."
    long_p2 = "Symptoms often occur during physical exertion or emotional stress and ease with rest."
    # Create enough text under Symptoms to force >600-char chunk splitting
    extra_bullets = "".join(
        f"<li>Clinical symptom observation number {i} describing exertion-induced chest discomfort.</li>"
        for i in range(10)
    )
    html = f"""
    <html>
      <head><title>Angina - NHS</title></head>
      <body>
        <header><h1>NHS Navigation Logo</h1></header>
        <nav><a href="/">Home</a></nav>
        <main>
          <article>
            <h1>Angina</h1>
            <p>{long_p1}</p>
            <h2>Symptoms</h2>
            <p>{long_p2}</p>
            <ul>
              <li><p>Nested paragraph inside list item should appear only once.</p></li>
              <li>Short</li>
              {extra_bullets}
            </ul>
            <h2>References</h2>
            <p>This noise section must be excluded from scraped medical chunks.</p>
          </article>
        </main>
        <footer><p>Footer copyright notice that should be stripped.</p></footer>
      </body>
    </html>
    """

    url = "https://www.nhs.uk/conditions/angina/"
    monkeypatch.setattr(
        scraper.session,
        "get",
        lambda *args, **kwargs: _make_http_response(url=url, text=html),
    )

    chunks = scraper.scrape_to_structured_markdown(url)
    assert len(chunks) >= 3  # 1 Overview chunk + >=2 split Symptoms chunks; 0 References chunks

    headers = [c["metadata"]["section_header"] for c in chunks]
    assert headers[0] == "Overview"
    assert "Symptoms" in headers
    assert "References" not in headers

    # Header H1 ("NHS Navigation Logo") was stripped; article H1 ("Angina") was used
    for chunk in chunks:
        assert chunk["metadata"]["title"] == "Angina"
        assert chunk["metadata"]["condition"] == "angina"
        assert chunk["metadata"]["source"] == "NHS"
        assert chunk["metadata"]["url"] == url
        assert chunk["metadata"]["content_type"] == "cached_web_fallback"
        assert len(chunk["id"]) == 64  # SHA-256 hex digest

    all_text = "\n".join(c["text"] for c in chunks)
    assert all_text.count("Nested paragraph inside list item should appear only once.") == 1
    assert "Short" not in all_text
    assert "Footer copyright notice" not in all_text


def test_scrape_falls_back_to_title_tag_when_h1_absent(monkeypatch):
    scraper = MedicalWebScraper()
    html = """
    <html>
      <head><title>Urticaria (Hives) | Mayo Clinic</title></head>
      <body>
        <main>
          <p>Urticaria causes raised, itchy welts on the skin that can vary in size and shape.</p>
        </main>
      </body>
    </html>
    """
    url = "https://www.mayoclinic.org/diseases-conditions/hives/symptoms-causes/syc-20354908"
    monkeypatch.setattr(
        scraper.session,
        "get",
        lambda *args, **kwargs: _make_http_response(url=url, text=html),
    )

    chunks = scraper.scrape_to_structured_markdown(url)
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["title"] == "Urticaria (Hives)"
    assert chunks[0]["metadata"]["condition"] == "urticaria (hives)"
    assert chunks[0]["metadata"]["source"] == "Mayo Clinic"