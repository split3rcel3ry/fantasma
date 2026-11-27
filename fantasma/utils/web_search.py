"""Web search over sanctioned APIs with fallback, optional page reading, and advisory lookups.

Providers are tried in ``settings.search_providers`` order. A provider that is
not configured is skipped; one that fails or is rate limited falls through to
the next. No provider is scraped against its terms and no challenge is bypassed.
"""
from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlsplit

import httpx

USER_AGENT = "Fantasma-research/1.0 (+https://pypi.org/project/fantasma/)"
TIME_RANGES = ("day", "week", "month", "year")
MAX_PAGE = 5
MAX_READ_PAGES = 3
READ_CHARS = 3000
READ_BYTES = 2_000_000
ECOSYSTEMS = ("actions", "composer", "erlang", "go", "maven", "npm", "nuget", "other",
              "pip", "pub", "rubygems", "rust", "swift")
CVE_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")
DOMAIN_PATTERN = re.compile(r"^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def _settings():
    from fantasma.config import get_settings
    return get_settings()


def _clean(text, limit):
    text = html.unescape(re.sub(r"<[^>]+>", "", str(text or "")))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _result(title, url, snippet, published=None, source=None):
    row = {"title": _clean(title, 300), "url": str(url or "")[:4096], "snippet": _clean(snippet, 700)}
    if published:
        row["published"] = str(published)[:40]
    if source:
        row["source"] = str(source)[:40]
    return row


def _usable(rows, limit, offset=0):
    """Drop non-http(s), untitled and duplicate URLs; keep at most limit."""
    out, seen = [], set()
    for row in rows:
        parsed = urlsplit(row["url"])
        if parsed.scheme not in ("http", "https") or not parsed.hostname or not row["title"]:
            continue
        if row["url"] in seen:
            continue
        seen.add(row["url"])
        out.append(row)
    return out[offset:offset + limit]


class SearchError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _http_error(name, response):
    if response.status_code in (401, 403):
        return SearchError("failed", f"{name} rejected the request (HTTP {response.status_code}); check its key or settings.")
    if response.status_code == 429:
        return SearchError("blocked", f"{name} rate limit reached (HTTP 429).")
    return SearchError("failed", f"{name} returned HTTP {response.status_code}.")


# ---------------------------------------------------------------------------
# Providers: each returns a list of result rows, or raises SearchError.
# ---------------------------------------------------------------------------

async def _searxng(client, settings, query, limit, *, time_range, page, read):
    base = settings.searxng_url.rstrip("/")
    params = {"q": query, "format": "json", "pageno": page, "categories": "general"}
    if time_range:
        params["time_range"] = time_range
    response = await client.get(base + "/search", params=params)
    if response.status_code == 403:
        raise SearchError("failed", "SearXNG refused JSON output; enable `json` under search.formats in its settings.yml.")
    if response.status_code != 200:
        raise _http_error("SearXNG", response)
    rows = [_result(r.get("title"), r.get("url"), r.get("content"), r.get("publishedDate"), r.get("engine"))
            for r in response.json().get("results", [])]
    return _usable(rows, limit)


async def _brave(client, settings, query, limit, *, time_range, page, read):
    params = {"q": query, "count": min(20, limit), "offset": page - 1}
    if time_range:
        params["freshness"] = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}[time_range]
    response = await client.get("https://api.search.brave.com/res/v1/web/search", params=params,
                                headers={"X-Subscription-Token": settings.brave_api_key, "Accept": "application/json"})
    if response.status_code != 200:
        raise _http_error("Brave Search", response)
    rows = [_result(r.get("title"), r.get("url"), r.get("description"), r.get("page_age") or r.get("age"), "brave")
            for r in (response.json().get("web") or {}).get("results", [])]
    return _usable(rows, limit)


async def _tavily(client, settings, query, limit, *, time_range, page, read):
    # Tavily has no pagination: ask for enough rows to slice the requested page.
    wanted = min(20, limit * page)
    body = {"query": query, "max_results": wanted, "search_depth": "basic",
            "include_raw_content": bool(read)}
    if time_range:
        body["time_range"] = time_range
    response = await client.post("https://api.tavily.com/search", json=body,
                                 headers={"Authorization": f"Bearer {settings.tavily_api_key}"})
    if response.status_code != 200:
        raise _http_error("Tavily", response)
    rows = []
    for r in response.json().get("results", []):
        row = _result(r.get("title"), r.get("url"), r.get("content"), r.get("published_date"), "tavily")
        if r.get("raw_content"):
            row["_raw"] = str(r["raw_content"])
        rows.append(row)
    usable = _usable(rows, limit, offset=limit * (page - 1))
    if page > 1 and not usable and wanted < limit * page:
        raise SearchError("unsupported", "Tavily cannot page this deep; use a narrower query.")
    return usable


def _configured(name, settings, browser_ready):
    return {
        "searxng": bool(getattr(settings, "searxng_url", "")),
        "brave": bool(getattr(settings, "brave_api_key", "")),
        "tavily": bool(getattr(settings, "tavily_api_key", "")),
        "duckduckgo": browser_ready,
    }.get(name, False)


PROVIDERS = {"searxng": _searxng, "brave": _brave, "tavily": _tavily}
SETUP_HELP = ("No web search provider is configured. Set SEARXNG_URL (self-hosted, see docs/search.md), "
              "BRAVE_API_KEY or TAVILY_API_KEY in .env. The DuckDuckGo fallback needs ENABLE_BROWSER=true "
              "and is usually blocked.")


def validate(query, max_results, site, time_range, page, read_pages):
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        return "query must be a nonempty string of at most 500 characters", "invalid_query"
    if type(max_results) is not int or not 1 <= max_results <= 10:
        return "max_results must be an integer from 1 to 10", "invalid_limit"
    if site is not None and (not isinstance(site, str) or not DOMAIN_PATTERN.match(site.strip().lower())):
        return "site must be a bare domain such as example.com", "invalid_site"
    if time_range is not None and time_range not in TIME_RANGES:
        return "time_range must be one of day, week, month, year", "invalid_time_range"
    if type(page) is not int or not 1 <= page <= MAX_PAGE:
        return f"page must be an integer from 1 to {MAX_PAGE}", "invalid_page"
    if type(read_pages) is not int or not 0 <= read_pages <= MAX_READ_PAGES:
        return f"read_pages must be an integer from 0 to {MAX_READ_PAGES}", "invalid_read_pages"
    return None


async def web_search(query, max_results=5, *, site=None, time_range=None, page=1, read_pages=0,
                     browser_search=None, settings=None, client=None):
    """Search with the first working provider.

    ``browser_search`` is an async callable ``(query, limit, time_range) -> dict``
    for the DuckDuckGo fallback, or None when no browser is available.
    """
    problem = validate(query, max_results, site, time_range, page, read_pages)
    if problem:
        return {"error": problem[0], "status": problem[1]}
    settings = settings or _settings()
    query = query.strip()
    full_query = f"{query} site:{site.strip().lower()}" if site else query
    order = [p.strip().lower() for p in str(getattr(settings, "search_providers", "")
                                              or "searxng,brave,tavily,duckduckgo").split(",") if p.strip()]
    attempts = []
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(15, connect=5), headers={"User-Agent": USER_AGENT})
    try:
        for name in order:
            if not _configured(name, settings, browser_search is not None and getattr(settings, "enable_browser", False)):
                attempts.append({"provider": name, "status": "not_configured"})
                continue
            try:
                if name == "duckduckgo":
                    if page > 1:
                        raise SearchError("unsupported", "The DuckDuckGo fallback has no pagination.")
                    found = await browser_search(full_query, max_results, time_range)
                    if found.get("status") not in ("ok", "no_results"):
                        raise SearchError(found.get("status", "failed"), found.get("error", "Browser search failed."))
                    rows = found.get("results", [])
                else:
                    async with asyncio.timeout(25):
                        rows = await PROVIDERS[name](client, settings, full_query, max_results,
                                                     time_range=time_range, page=page, read=read_pages)
            except SearchError as exc:
                attempts.append({"provider": name, "status": exc.status, "error": str(exc)})
                continue
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                attempts.append({"provider": name, "status": "failed",
                                 "error": f"{name} request failed ({type(exc).__name__})."})
                continue
            if read_pages:
                await read_results(rows[:read_pages], client)
            for row in rows:
                row.pop("_raw", None)
            result = {"query": full_query, "status": "ok" if rows else "no_results", "provider": name,
                      "page": page, "results": rows}
            if attempts:
                result["fallbacks"] = attempts
            return result
    finally:
        if owns_client:
            await client.aclose()
    # A real provider is SearXNG/Brave/Tavily. The DuckDuckGo browser fallback is
    # almost always bot-challenged, so if it was the only thing that ran, this is
    # a setup gap, not a transient failure — say so instead of implying a glitch.
    real_ran = any(a["provider"] != "duckduckgo" and a["status"] != "not_configured" for a in attempts)
    if not real_ran:
        return {"query": full_query, "status": "unavailable", "error": SETUP_HELP, "attempts": attempts}
    return {"query": full_query, "status": "failed", "attempts": attempts,
            "error": "Every configured search provider failed; see attempts. This does not mean there are no results."}


# ---------------------------------------------------------------------------
# Reading result pages
# ---------------------------------------------------------------------------

async def _public_host(host):
    """True when every address the host resolves to is public (no SSRF to local services)."""
    try:
        literal = ipaddress.ip_address(host)
        addresses = [literal]
    except ValueError:
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except OSError:
            return False
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]
    return bool(addresses) and all(a.is_global and not a.is_multicast for a in addresses)


def extract_text(markup, limit=READ_CHARS):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(markup, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    lines = [re.sub(r"\s+", " ", line).strip() for line in root.get_text("\n").splitlines()]
    text = "\n".join(line for line in lines if line)
    return text[:limit] + ("…" if len(text) > limit else "")


async def read_page(url, client, *, limit=READ_CHARS):
    """GET one public page (no cookies, at most 3 redirects, 2 MB) and return readable text."""
    for _ in range(4):
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return {"error": "Only public http(s) pages can be read."}
        if not await _public_host(parsed.hostname):
            return {"error": "Refused: the page resolves to a private, local or unresolvable address."}
        async with client.stream("GET", url, follow_redirects=False,
                                 headers={"Accept": "text/html,text/plain;q=0.9"}) as response:
            if response.is_redirect and response.headers.get("location"):
                url = urljoin(url, response.headers["location"])
                continue
            if response.status_code != 200:
                return {"error": f"HTTP {response.status_code}"}
            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind not in ("text/html", "application/xhtml+xml", "text/plain", ""):
                return {"error": f"Not a text page ({kind})."}
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > READ_BYTES:
                    break
            text = body.decode(response.encoding or "utf-8", errors="replace")
            if kind == "text/plain":
                text = text.strip()
                return {"content": text[:limit] + ("…" if len(text) > limit else "")}
            return {"content": extract_text(text, limit)}
    return {"error": "Too many redirects."}


async def read_results(rows, client):
    async def one(row):
        if row.get("_raw"):
            text = re.sub(r"\n{3,}", "\n\n", row["_raw"]).strip()
            row["content"] = text[:READ_CHARS] + ("…" if len(text) > READ_CHARS else "")
            return
        try:
            async with asyncio.timeout(15):
                page = await read_page(row["url"], client)
        except (httpx.HTTPError, TimeoutError, UnicodeError) as exc:
            page = {"error": f"Read failed ({type(exc).__name__})."}
        if "content" in page:
            row["content"] = page["content"]
        else:
            row["read_error"] = page["error"]
    await asyncio.gather(*(one(row) for row in rows))


# ---------------------------------------------------------------------------
# Security advisories: NVD (CVE records) and GitHub (package advisories)
# ---------------------------------------------------------------------------

def _nvd_record(cve):
    metrics = cve.get("metrics", {})
    score = severity = None
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        if metrics.get(key):
            data = metrics[key][0].get("cvssData", {})
            score = data.get("baseScore")
            severity = data.get("baseSeverity") or metrics[key][0].get("baseSeverity")
            break
    description = next((d.get("value") for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
    cwes = sorted({d.get("value") for w in cve.get("weaknesses", []) for d in w.get("description", [])
                   if str(d.get("value", "")).startswith("CWE-")})
    return {"id": cve.get("id"), "published": str(cve.get("published", ""))[:10],
            "cvss": score, "severity": severity, "cwe": cwes[:5],
            "description": _clean(description, 800),
            "references": [r.get("url") for r in cve.get("references", [])[:5] if r.get("url")]}


def _github_record(advisory):
    return {"id": advisory.get("ghsa_id"), "cve": advisory.get("cve_id"),
            "severity": advisory.get("severity"), "cvss": (advisory.get("cvss") or {}).get("score"),
            "published": str(advisory.get("published_at") or "")[:10],
            "summary": _clean(advisory.get("summary"), 400), "url": advisory.get("html_url"),
            "affected": [{"ecosystem": (v.get("package") or {}).get("ecosystem"),
                          "package": (v.get("package") or {}).get("name"),
                          "vulnerable": v.get("vulnerable_version_range"),
                          "patched": v.get("first_patched_version")}
                         for v in (advisory.get("vulnerabilities") or [])[:5]]}


async def security_advisories(cve_id=None, keyword=None, package=None, ecosystem=None, max_results=5,
                              *, settings=None, client=None):
    """Look up CVEs in NVD and package advisories in the GitHub Advisory Database."""
    if cve_id is not None:
        cve_id = str(cve_id).strip().upper()
        if not CVE_PATTERN.match(cve_id):
            return {"error": "cve_id must look like CVE-2024-3094", "status": "invalid_cve"}
    if keyword is not None and (not isinstance(keyword, str) or not keyword.strip() or len(keyword) > 200):
        return {"error": "keyword must be 1-200 characters", "status": "invalid_keyword"}
    if package is not None and (not isinstance(package, str) or not re.fullmatch(r"[\w@./:+-]{1,214}", package.strip())):
        return {"error": "package must be a package name such as lodash or django", "status": "invalid_package"}
    if ecosystem is not None and ecosystem not in ECOSYSTEMS:
        return {"error": "ecosystem must be one of " + ", ".join(ECOSYSTEMS), "status": "invalid_ecosystem"}
    if not (cve_id or keyword or package):
        return {"error": "Provide cve_id, keyword or package.", "status": "invalid_query"}
    if type(max_results) is not int or not 1 <= max_results <= 10:
        return {"error": "max_results must be an integer from 1 to 10", "status": "invalid_limit"}
    settings = settings or _settings()
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(20, connect=5), headers={"User-Agent": USER_AGENT})
    result, errors = {"status": "ok"}, {}

    async def nvd():
        params = {"cveId": cve_id} if cve_id else {"keywordSearch": keyword.strip(), "resultsPerPage": max_results}
        headers = {"apiKey": settings.nvd_api_key} if getattr(settings, "nvd_api_key", "") else {}
        response = await client.get("https://services.nvd.nist.gov/rest/json/cves/2.0", params=params, headers=headers)
        if response.status_code != 200:
            raise _http_error("NVD", response)
        result["nvd"] = [_nvd_record(v.get("cve", {})) for v in response.json().get("vulnerabilities", [])[:max_results]]

    async def github():
        params = {"per_page": max_results}
        if cve_id:
            params["cve_id"] = cve_id
        if package:
            params["affects"] = package.strip()
        if ecosystem:
            params["ecosystem"] = ecosystem
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if getattr(settings, "github_token", ""):
            headers["Authorization"] = f"Bearer {settings.github_token}"
        response = await client.get("https://api.github.com/advisories", params=params, headers=headers)
        if response.status_code != 200:
            raise _http_error("GitHub advisories", response)
        result["github"] = [_github_record(a) for a in response.json()[:max_results]]

    async def run(name, call):
        try:
            async with asyncio.timeout(30):
                await call()
        except SearchError as exc:
            errors[name] = str(exc)
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            errors[name] = f"{name} request failed ({type(exc).__name__})."

    jobs = []
    if cve_id or keyword:
        jobs.append(run("nvd", nvd))
    if cve_id or package:
        jobs.append(run("github", github))
    try:
        await asyncio.gather(*jobs)
    finally:
        if owns_client:
            await client.aclose()
    if errors:
        result["errors"] = errors
        if not (result.get("nvd") or result.get("github")):
            result["status"] = "failed" if len(errors) == len(jobs) else "no_results"
    elif not (result.get("nvd") or result.get("github")):
        result["status"] = "no_results"
    return result
