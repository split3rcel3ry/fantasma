import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from fantasma.utils import web_search as ws


def settings(**values):
    base = dict(search_providers='searxng,brave,tavily,duckduckgo', searxng_url='', brave_api_key='',
                tavily_api_key='', enable_browser=False, nvd_api_key='', github_token='')
    base.update(values)
    return SimpleNamespace(**base)


def client_for(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class ProviderChainTests(unittest.IsolatedAsyncioTestCase):
    async def test_validation_rejects_bad_arguments_without_requests(self):
        def fail(request):
            raise AssertionError('no request expected')
        async with client_for(fail) as client:
            for kwargs in ({'query': ''}, {'query': 'x', 'max_results': 0}, {'query': 'x', 'site': 'http://a.com/x'},
                           {'query': 'x', 'time_range': 'hour'}, {'query': 'x', 'page': 6},
                           {'query': 'x', 'read_pages': 4}):
                query = kwargs.pop('query')
                result = await ws.web_search(query, settings=settings(searxng_url='http://s'), client=client, **kwargs)
                self.assertIn('error', result, kwargs)

    async def test_unconfigured_everything_explains_setup(self):
        result = await ws.web_search('docs', settings=settings())
        self.assertEqual(result['status'], 'unavailable')
        self.assertIn('SEARXNG_URL', result['error'])
        self.assertEqual({a['status'] for a in result['attempts']}, {'not_configured'})

    async def test_failed_provider_falls_back_and_filters_are_mapped(self):
        seen = []
        def handler(request):
            seen.append(request)
            if request.url.host == 's.local':
                return httpx.Response(500)
            self.assertEqual(request.headers['X-Subscription-Token'], 'brave-key')
            self.assertEqual(request.url.params['freshness'], 'pw')
            self.assertEqual(request.url.params['offset'], '1')
            self.assertEqual(request.url.params['q'], 'jwt none site:owasp.org')
            return httpx.Response(200, json={'web': {'results': [
                {'title': '<strong>JWT</strong> &amp; you', 'url': 'https://owasp.org/jwt', 'description': 'Use <b>alg</b>'},
                {'title': 'dup', 'url': 'https://owasp.org/jwt', 'description': ''},
                {'title': 'ftp', 'url': 'ftp://owasp.org/x', 'description': ''}]}})
        async with client_for(handler) as client:
            result = await ws.web_search('jwt none', site='OWASP.org', time_range='week', page=2,
                                         settings=settings(searxng_url='http://s.local', brave_api_key='brave-key'),
                                         client=client)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['provider'], 'brave')
        self.assertEqual(result['results'], [{'title': 'JWT & you', 'url': 'https://owasp.org/jwt',
                                              'snippet': 'Use alg', 'source': 'brave'}])
        self.assertEqual(result['fallbacks'][0]['provider'], 'searxng')
        self.assertEqual(result['fallbacks'][0]['status'], 'failed')
        self.assertEqual(seen[0].url.params['pageno'], '2')
        self.assertEqual(seen[0].url.params['time_range'], 'week')

    async def test_searxng_json_disabled_and_rate_limits_are_reported(self):
        def handler(request):
            return httpx.Response(403 if request.url.host == 's.local' else 429)
        async with client_for(handler) as client:
            result = await ws.web_search('docs', settings=settings(searxng_url='http://s.local', tavily_api_key='t'),
                                         client=client)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('json', result['attempts'][0]['error'])
        self.assertEqual(result['attempts'][2]['status'], 'blocked')
        self.assertIn('does not mean there are no results', result['error'])

    async def test_tavily_pages_by_slicing_and_supplies_page_text(self):
        def handler(request):
            body = json.loads(request.content)
            self.assertEqual(body['max_results'], 4)
            self.assertTrue(body['include_raw_content'])
            self.assertEqual(request.headers['Authorization'], 'Bearer t')
            return httpx.Response(200, json={'results': [
                {'title': f'T{i}', 'url': f'https://e.test/{i}', 'content': 'c', 'raw_content': f'full text {i}'}
                for i in range(4)]})
        async with client_for(handler) as client:
            result = await ws.web_search('docs', 2, page=2, read_pages=1, settings=settings(tavily_api_key='t'),
                                         client=client)
        self.assertEqual([r['title'] for r in result['results']], ['T2', 'T3'])
        self.assertEqual(result['results'][0]['content'], 'full text 2')
        self.assertNotIn('content', result['results'][1])
        self.assertNotIn('_raw', result['results'][0])

    async def test_duckduckgo_is_last_resort_and_has_no_pagination(self):
        browser = AsyncMock(return_value={'status': 'ok', 'results': [
            {'title': 'Docs', 'url': 'https://e.test', 'snippet': 's'}]})
        result = await ws.web_search('docs', time_range='day', browser_search=browser,
                                     settings=settings(enable_browser=True))
        browser.assert_awaited_once_with('docs', 5, 'day')
        self.assertEqual(result['provider'], 'duckduckgo')
        # With no real provider configured, a blocked DuckDuckGo fallback is a
        # setup gap, not a transient failure — report it as unavailable.
        blocked = AsyncMock(return_value={'status': 'blocked', 'error': 'challenge'})
        result = await ws.web_search('docs', browser_search=blocked, settings=settings(enable_browser=True))
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['attempts'][-1]['status'], 'blocked')
        result = await ws.web_search('docs', page=2, browser_search=browser, settings=settings(enable_browser=True))
        self.assertEqual(result['attempts'][-1]['status'], 'unsupported')


class ReaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_private_hosts_are_refused_including_after_redirect(self):
        def handler(request):
            return httpx.Response(302, headers={'location': 'http://169.254.169.254/latest/meta-data'})
        async with client_for(handler) as client:
            for url in ('http://127.0.0.1/admin', 'http://[::1]/', 'http://10.0.0.5/', 'file:///etc/passwd'):
                self.assertIn('error', await ws.read_page(url, client))
            with patch.object(ws, '_public_host', AsyncMock(side_effect=lambda host: host == 'public.test')):
                result = await ws.read_page('http://public.test/', client)
        self.assertIn('private', result['error'])

    async def test_reads_main_content_and_rejects_binaries(self):
        page = ('<html><head><script>steal()</script></head><body><nav>Menu</nav>'
                '<main><h1>Title</h1><p>Real   content</p></main><footer>foot</footer></body></html>')
        def handler(request):
            if request.url.path == '/file.zip':
                return httpx.Response(200, headers={'content-type': 'application/zip'}, content=b'PK')
            return httpx.Response(200, headers={'content-type': 'text/html; charset=utf-8'}, text=page)
        with patch.object(ws, '_public_host', AsyncMock(return_value=True)):
            async with client_for(handler) as client:
                text = (await ws.read_page('https://public.test/', client))['content']
                binary = await ws.read_page('https://public.test/file.zip', client)
                rows = [{'title': 'a', 'url': 'https://public.test/', 'snippet': ''},
                        {'title': 'b', 'url': 'https://public.test/file.zip', 'snippet': ''}]
                await ws.read_results(rows, client)
        self.assertEqual(text, 'Title\nReal content')
        self.assertIn('Not a text page', binary['error'])
        self.assertEqual(rows[0]['content'], 'Title\nReal content')
        self.assertIn('read_error', rows[1])

    async def test_public_host_checks_every_resolved_address(self):
        self.assertFalse(await ws._public_host('192.168.1.1'))
        self.assertTrue(await ws._public_host('93.184.216.34'))
        with patch('asyncio.base_events.BaseEventLoop.getaddrinfo', AsyncMock(return_value=[
                (2, 1, 6, '', ('93.184.216.34', 0)), (2, 1, 6, '', ('127.0.0.1', 0))])):
            self.assertFalse(await ws._public_host('mixed.test'))


NVD = {'vulnerabilities': [{'cve': {
    'id': 'CVE-2024-3094', 'published': '2024-03-29T17:15:21.150',
    'descriptions': [{'lang': 'en', 'value': 'Malicious code was discovered in xz.'}],
    'metrics': {'cvssMetricV31': [{'cvssData': {'baseScore': 10.0, 'baseSeverity': 'CRITICAL'}}]},
    'weaknesses': [{'description': [{'value': 'CWE-506'}]}],
    'references': [{'url': f'https://ref.test/{i}'} for i in range(8)]}}]}
GITHUB = [{'ghsa_id': 'GHSA-xxxx', 'cve_id': 'CVE-2024-3094', 'severity': 'critical', 'cvss': {'score': 10},
           'published_at': '2024-03-29T00:00:00Z', 'summary': 'Backdoor in xz', 'html_url': 'https://github.com/advisories/GHSA-xxxx',
           'vulnerabilities': [{'package': {'ecosystem': 'other', 'name': 'xz'},
                                'vulnerable_version_range': '>= 5.6.0, <= 5.6.1', 'first_patched_version': None}]}]


class AdvisoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_cve_queries_both_databases_and_normalizes(self):
        def handler(request):
            if request.url.host == 'services.nvd.nist.gov':
                self.assertEqual(request.url.params['cveId'], 'CVE-2024-3094')
                return httpx.Response(200, json=NVD)
            self.assertEqual(request.url.params['cve_id'], 'CVE-2024-3094')
            self.assertEqual(request.headers['Authorization'], 'Bearer gh')
            return httpx.Response(200, json=GITHUB)
        async with client_for(handler) as client:
            result = await ws.security_advisories('cve-2024-3094', settings=settings(github_token='gh'), client=client)
        self.assertEqual(result['status'], 'ok')
        nvd = result['nvd'][0]
        self.assertEqual((nvd['cvss'], nvd['severity'], nvd['cwe']), (10.0, 'CRITICAL', ['CWE-506']))
        self.assertEqual(len(nvd['references']), 5)
        self.assertEqual(result['github'][0]['affected'][0]['vulnerable'], '>= 5.6.0, <= 5.6.1')

    async def test_keyword_uses_nvd_package_uses_github_and_errors_are_partial(self):
        hosts = []
        def handler(request):
            hosts.append(request.url.host)
            if request.url.host == 'api.github.com':
                self.assertEqual(request.url.params['affects'], 'lodash')
                self.assertEqual(request.url.params['ecosystem'], 'npm')
                return httpx.Response(403)
            return httpx.Response(200, json={'vulnerabilities': []})
        async with client_for(handler) as client:
            keyword = await ws.security_advisories(keyword='nginx 1.18', settings=settings(), client=client)
            package = await ws.security_advisories(package='lodash', ecosystem='npm', settings=settings(), client=client)
        self.assertEqual(hosts, ['services.nvd.nist.gov', 'api.github.com'])
        self.assertEqual(keyword['status'], 'no_results')
        self.assertEqual(package['status'], 'failed')
        self.assertIn('github', package['errors'])

    async def test_invalid_input_makes_no_requests(self):
        for kwargs in ({}, {'cve_id': 'CVE-24-1'}, {'package': 'a b'}, {'package': 'x', 'ecosystem': 'cargo'},
                       {'keyword': 'x', 'max_results': 11}):
            self.assertIn('error', await ws.security_advisories(**kwargs, settings=settings()))


class ToolRegistrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_tools_forward_arguments(self):
        from fantasma.agents.tools import create_search_tools
        tools = create_search_tools()
        with patch('fantasma.utils.web_search.web_search', AsyncMock(return_value={'status': 'ok'})) as search, \
             patch('fantasma.config.get_settings', return_value=settings()):
            await tools.get('web_search').handler({'query': 'q', 'site': 'a.com', 'read_pages': 2})
        self.assertEqual(search.await_args.kwargs['site'], 'a.com')
        self.assertEqual(search.await_args.kwargs['read_pages'], 2)
        self.assertIsNone(search.await_args.kwargs['browser_search'])
        with patch('fantasma.utils.web_search.security_advisories', AsyncMock(return_value={})) as lookup:
            await tools.get('security_advisories').handler({'cve_id': 'CVE-2024-3094'})
        lookup.assert_awaited_once_with('CVE-2024-3094', None, None, None, 5)
