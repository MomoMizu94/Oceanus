import json
import unittest
from unittest.mock import Mock, patch

from agent_core import browser_render as render
from agent_core.fetch_approval import describe_page_render
from agent_core.fetch_runtime import _parse_fetch_reply
from agent_core.loop import run_agent
from agent_core.tools.fetch import ResourceRedirect, render_page
from tests.check_tool_allowlist import request, final_reply


URL = 'https://example.org/event'
DATA = {'body': b'{}', 'headers': {'content-type': 'application/json'}}


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.page = Mock()
        self.resources = render.RenderResources(URL, self.page)
        self.download = self.enterContext(patch.object(render, '_request_fetch_document', return_value=DATA))

    def route(self, kind='xhr', url=URL, method='GET'):
        route = Mock()
        route.request.url = url
        route.request.method = method
        route.request.frame = self.page.main_frame
        route.request.resource_type = kind
        self.resources.handle(route)
        return route

    def test_scope_before_download(self):
        for kind, url, method in [('xhr', 'https://other.example/a', 'GET'), ('xhr', URL, 'POST'),
                                  ('image', URL, 'GET'), ('document', URL + '/other', 'GET'),
                                  ('xhr', 'http://127.0.0.1/', 'GET')]:
            self.route(kind, url, method).abort.assert_called_once()
        self.download.assert_not_called()

    def test_data_redirect_validated_and_charged(self):
        self.download.side_effect = [ResourceRedirect('/data'), DATA]
        self.route().fulfill.assert_called_once()
        self.assertEqual(self.resources.requests, 2)
        self.assertEqual(self.resources.remaining, render.MAX_TOTAL_BYTES - 2)
        self.assertEqual(self.download.call_args.args, ('https://example.org/data',))

    def test_redirect_cannot_contact_external_destination(self):
        self.download.side_effect = ResourceRedirect('//other.example/data')
        self.route().abort.assert_called_once()
        self.download.assert_called_once()

    def test_limits_and_document_redirect_policy(self):
        self.route('document').fulfill.assert_called_once()
        self.assertFalse(self.download.call_args.kwargs['data_redirect'])
        self.resources.remaining = 2
        self.route().fulfill.assert_called_once()
        self.assertEqual(self.download.call_args.kwargs['max_bytes'], 2)
        self.route().abort.assert_called_once()
        self.assertTrue(self.resources.limit_reached)
        self.resources.remaining = 100
        self.resources.requests = render.MAX_REQUESTS
        self.route().abort.assert_called_once()
        self.assertEqual(self.download.call_count, 2)

    def test_denial_and_cancellation_never_launch(self):
        with patch('agent_core.fetch_runtime._collect_fetch_reply') as worker:
            with self.assertRaises(PermissionError):
                render_page(URL, on_fetch_approval=lambda url: False)
            with self.assertRaises(InterruptedError):
                render_page(URL, should_cancel=lambda: True)
            worker.assert_not_called()

    def test_render_dispatch_and_mode(self):
        result = {'url': URL, 'content_type': 'text/html', 'content': 'Some evidence', 'truncated': False}
        raw = json.dumps({'status': 'success', 'result': result}).encode()
        for mode, asked in [('ask', True), ('read-only', True), ('auto', False), ('full', False)]:
            history = []
            approval = Mock(return_value=True)
            with patch('agent_core.fetch_runtime._collect_fetch_reply', return_value=raw) as worker:
                with patch('agent_core.loop.call_model', side_effect=[
                    request('render_page', arguments=json.dumps({'url': URL})), final_reply()
                ]):
                    run_agent('Read', allowed_tools={'render_page'}, permission_mode=mode,
                              on_render_approval=approval, conversation_history=history)
            self.assertEqual(approval.called, asked)
            self.assertEqual(worker.call_args.kwargs['kind'], 'render')
            msg = next(item for item in history if item['role'] == 'tool')
            self.assertEqual(json.loads(json.loads(msg['content'])['content']), result)

    def test_renderer_setup_error_and_approval_scope(self):
        reply = b'{"status":"error","error_type":"FileNotFoundError","message":""}'
        with self.assertRaisesRegex(FileNotFoundError, 'Chromium'):
            _parse_fetch_reply(reply, URL, rendered=True)
        self.assertIn('same origin', describe_page_render(URL))
        self.assertIn(URL, describe_page_render(URL))


if __name__ == "__main__":
    unittest.main()
