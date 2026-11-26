# Web search

Agents get two research tools:

- **`web_search`** — public web search with `site`, `time_range`
  (`day|week|month|year`) and `page` filters. `read_pages: 1-3` also returns
  readable text from the top results.
- **`security_advisories`** — CVE records from [NVD](https://nvd.nist.gov/developers)
  (by `cve_id` or `keyword`) and package advisories from the
  [GitHub Advisory Database](https://github.com/advisories) (by `cve_id` or
  `package`, optionally `ecosystem`).

## Providers

`web_search` tries providers in `SEARCH_PROVIDERS` order (default
`searxng,brave,tavily,duckduckgo`). A provider without configuration is
skipped; one that fails or is rate limited falls through to the next, and the
result lists those `fallbacks`.

| Provider | Configure | Notes |
|---|---|---|
| SearXNG | `SEARXNG_URL` | Self-hosted metasearch, free, no key. Recommended, especially with local models. |
| Brave Search | `BRAVE_API_KEY` | Official API with a free tier. |
| Tavily | `TAVILY_API_KEY` | LLM-oriented API; supplies page text for `read_pages` itself. |
| DuckDuckGo | `ENABLE_BROWSER=true` | Headless-browser fallback. Usually answered with a bot challenge, which is never bypassed. |

### Local SearXNG

```bash
docker compose -f docker/searxng/docker-compose.yml up -d
echo SEARXNG_URL=http://localhost:8888 >> .env
```

The bundled [settings](../docker/searxng/settings.yml) enable the JSON output
Fantasma needs and bind the service to `127.0.0.1`. Set `SEARXNG_SECRET` before
starting it if anything else can reach that port.

## Reading result pages

`read_pages` fetches each page with a plain GET: no cookies, at most three
redirects, 2 MB, HTML or plain text only. Hosts that resolve to private,
loopback or link-local addresses are refused at every redirect hop, so search
results cannot steer the reader into local services. Page text is untrusted
input for the model, like any other tool result.

## Advisory lookups

NVD and GitHub work without keys at low request rates. `NVD_API_KEY` and
`GITHUB_TOKEN` (a token with no scopes is enough) raise those limits. A
matching advisory is a lead: confirm the target's version and exposure before
reporting anything.
