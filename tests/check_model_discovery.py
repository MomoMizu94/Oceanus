"""Ollama model discovery and TUI selection, with all HTTP/model calls mocked."""
import asyncio
from http.client import HTTPException
from io import BytesIO
import json
from threading import Event, get_ident
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from agent_core.prompt_editor import PromptEditor
from textual.widgets import OptionList, Select

from agent_core.model_discovery import list_ollama_models
from agent_core.model_client import DEFAULT_MODEL, QWEN_Q4_MODEL
from agent_core.tui import OceanusApp


class OllamaDiscoveryTests(unittest.TestCase):
    def response(self, payload):
        return BytesIO(json.dumps(payload).encode("utf-8"))

    def test_names_are_sorted_and_duplicate_tags_removed(self):
        payload = {"models": [
            {"name": "qwen2.5:7b", "size": 123},
            {"name": "devstral-small-2:24b"},
            {"name": "qwen2.5:7b"},
        ]}
        with patch("agent_core.model_discovery.urlopen", return_value=self.response(payload)) as fetch:
            self.assertEqual(list_ollama_models(), ["devstral-small-2:24b", "qwen2.5:7b"])
        fetch.assert_called_once_with("http://127.0.0.1:11434/api/tags", timeout=3)

    def test_no_downloaded_models_returns_empty_list(self):
        with patch("agent_core.model_discovery.urlopen", return_value=self.response({"models": []})):
            self.assertEqual(list_ollama_models(), [])

    def test_invalid_response_is_reported(self):
        payloads = [None, {}, {"models": None}, {"models": {}}, {"models": [None]},
                    {"models": [{}]}, {"models": [{"name": 3}]},
                    {"models": [{"name": ""}]}, {"models": [{"name": " "}]}]
        for payload in payloads:
            with self.subTest(payload=payload), patch(
                "agent_core.model_discovery.urlopen", return_value=self.response(payload)
            ):
                with self.assertRaises(ValueError):
                    list_ollama_models()

    def test_invalid_json_is_reported(self):
        with patch("agent_core.model_discovery.urlopen", return_value=BytesIO(b"not JSON")):
            with self.assertRaises(ValueError):
                list_ollama_models()

    def test_connection_errors_are_reported_to_caller(self):
        for error in (URLError("Offline"), TimeoutError("Timeout"), HTTPException("Broken response")):
            with self.subTest(error=type(error).__name__), patch(
                "agent_core.model_discovery.urlopen", side_effect=error
            ):
                with self.assertRaises(type(error)):
                    list_ollama_models()


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


class ModelSelectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        reasoning = patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[])
        reasoning.start()
        self.addCleanup(reasoning.stop)

    async def test_installed_models_empty_list_and_failures(self):
        cases = [
            (["devstral-small-2:24b", "qwen2.5:7b", "qwen3.8:27b-q4_K_M"], QWEN_Q4_MODEL),
            (["devstral-small-2:24b", "qwen2.5:7b"], "ollama_chat/qwen2.5:7b"),
            (["devstral-small-2:24b"], "ollama_chat/devstral-small-2:24b"),
            ([], DEFAULT_MODEL),
            (URLError("Offline"), DEFAULT_MODEL),
            (ValueError("Invalid JSON"), DEFAULT_MODEL),
            (HTTPException("Broken response"), DEFAULT_MODEL),
        ]
        for result, expected_default in cases:
            with self.subTest(result=result):
                error = isinstance(result, Exception)
                names = [] if error else result
                fetch = Mock(side_effect=result) if error else Mock(return_value=result)
                app = OceanusApp()
                with patch("agent_core.tui.list_ollama_models", fetch), patch.object(app, "notify") as notify, patch(
                    "agent_core.tui.run_agent", return_value="Done."
                ) as agent:
                    async with app.run_test(size=(100, 35)) as pilot:
                        fetch.assert_called_once()
                        selector = app.query_one("#model-select", Select)
                        options = selector.query_one(OptionList)
                        self.assertEqual(options.option_count, 1 + len(names))
                        self.assertEqual(str(options.get_option_at_index(0).prompt), "GPT-4.1 - OpenAI API")
                        self.assertEqual(selector.value, expected_default)
                        await pilot.pause()
                        self.assertEqual(app.model, expected_default)
                        self.assertFalse(selector.disabled)
                        self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)
                        if error:
                            notify.assert_called_once()
                        else:
                            notify.assert_not_called()

                        # Verify every discovered tag is selectable, with its full ollama_chat/ prefix.
                        for name in names:
                            selected = f"ollama_chat/{name}"
                            selector.value = selected
                            await pilot.pause()
                            self.assertEqual(app.model, selected)
                            self.assertEqual(app.sub_title, selected)

                        selected = f"ollama_chat/{names[0]}" if names else DEFAULT_MODEL
                        selector.value = selected
                        await pilot.pause()
                        app.query_one("#task-input", PromptEditor).text = "Test the selected model."
                        await pilot.press("enter")
                        await until(lambda: not app.busy)
                        agent.assert_called_once()
                        self.assertEqual(agent.call_args.kwargs["model"], selected)

    async def test_discovery_runs_off_ui_thread_and_disables_submission_until_ready(self):
        started, release = Event(), Event()
        thread_ids = []
        ui_thread = get_ident()

        def discover():
            thread_ids.append(get_ident())
            started.set()
            if not release.wait(8):
                raise TimeoutError("Test did not release discovery")
            return ["qwen2.5:7b"]

        app = OceanusApp()

        async def run_app():
            async with app.run_test(size=(100, 35)):
                self.assertFalse(app.query_one("#model-select", Select).disabled)
                self.assertFalse(app.query_one("#task-input", PromptEditor).disabled)

        with patch("agent_core.tui.list_ollama_models", side_effect=discover):
            task = asyncio.create_task(run_app())
            try:
                await until(started.is_set)
                self.assertNotEqual(thread_ids, [ui_thread])
                self.assertTrue(app.query_one("#model-select", Select).disabled)
                self.assertTrue(app.query_one("#task-input", PromptEditor).disabled)
            finally:
                release.set()
                await task


if __name__ == "__main__":
    unittest.main()
