"""Reasoning metadata, per-task settings, and TUI controls without live models"""

import asyncio
from io import BytesIO
import json
from threading import Event
import unittest
from unittest.mock import patch

from textual.app import App
from textual.widgets import Select

from agent_core import model_discovery
from agent_core.loop import run_agent
from agent_core.model_client import QWEN_Q4_MODEL, DEFAULT_MODEL
from agent_core.prompt_editor import PromptEditor
from agent_core.reasoning_selector import ReasoningSelector
from agent_core.tui import OceanusApp
from tests.check_model_truncation import response, tool


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


class ReasoningMetadataTests(unittest.TestCase):
    def read(self, payload):
        body = BytesIO(json.dumps(payload).encode())
        with patch("agent_core.model_discovery.urlopen", return_value=body):
            return model_discovery.ollama_reasoning_modes("test-model")

    def test_preserves_reported_boolean_and_named_modes(self):
        modes = [False, True, "low", "medium", "xhigh", "xhigh"]
        self.assertEqual(self.read({"thinking": {"values": modes}}), modes[:-1])

    def test_missing_metadata_does_not_guess_supported_levels(self):
        for payload in ({}, {"capabilities": ["thinking"]}, {"thinking": None}):
            self.assertEqual(self.read(payload), [])

    def test_malformed_modes_are_rejected(self):
        for thinking in ([], "low", {}, {"values": "low"}, {"values": [1]},
                         {"values": [None]}, {"values": ["[red]x"]},
                         {"values": ["low"] * 17}, {"values": ["x" * 33]}):
            with self.subTest(thinking=thinking), self.assertRaises(ValueError):
                self.read({"thinking": thinking})

    def test_choice_survives_multiple_agent_turns(self):
        first = response("tool_calls", None, [tool()]).choices[0].message
        last = response().choices[0].message
        for mode in (False, "low", "xhigh"):
            with self.subTest(mode=mode), patch("agent_core.loop.call_model", side_effect=[first, last]) as model:
                result = run_agent("Check", model=QWEN_Q4_MODEL, reasoning=mode, allowed_tools=set())
            self.assertEqual(result, "Done.")
            self.assertEqual(len(model.call_args_list), 2)
            for call in model.call_args_list:
                self.assertEqual(call.kwargs["reasoning"], mode)
                self.assertIs(type(call.kwargs["reasoning"]), type(mode))


class SelectorApp(App):
    def compose(self):
        yield ReasoningSelector()


class ReasoningUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        discovery = patch("agent_core.tui.list_ollama_models", return_value=[QWEN_Q4_MODEL.split("/", 1)[1]])
        discovery.start()
        self.addCleanup(discovery.stop)
        instructions = patch("agent_core.tui.build_system_prompt", return_value="Test instructions")
        instructions.start()
        self.addCleanup(instructions.stop)

    async def test_every_control_label_stays_on_its_one_visible_line(self):
        # A label that wraps hides its second line, such as "default" in "Reasoning: default"
        with patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[]):
            app = OceanusApp()
            async with app.run_test(size=(110, 35)) as pilot:
                selector = app.query_one(ReasoningSelector)
                await until(lambda: not selector.loading_modes)
                await pilot.pause()
                for label in app.query("#model-controls SelectCurrent #label"):
                    with self.subTest(control=label.parent.parent.id):
                        self.assertEqual(label.size.height, 1)

    async def test_selected_mode_reaches_task_and_resets_for_cloud_model(self):
        with patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[False, "low", "medium", "xhigh"]):
            with patch("agent_core.tui.run_agent", return_value="Done") as agent:
                app = OceanusApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    selector = app.query_one(ReasoningSelector)
                    await until(lambda: not selector.loading_modes)
                    self.assertFalse(selector.disabled)
                    self.assertIsNone(selector.reasoning)
                    for key, expected in (("mode-0", False), ("mode-2", "medium")):
                        selector.value = key
                        await pilot.pause()
                        editor = app.query_one(PromptEditor)
                        editor.text = "Explain"
                        editor.focus()
                        await pilot.press("enter")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        self.assertEqual(agent.call_args.kwargs["reasoning"], expected)
                        self.assertFalse(selector.disabled)
                    app.query_one("#model-select", Select).value = DEFAULT_MODEL
                    await pilot.pause()
                    self.assertTrue(selector.disabled)
                    self.assertIsNone(selector.reasoning)

    async def test_running_task_freezes_selection_then_unlocks(self):
        started, release = Event(), Event()

        def complete(*args, **kwargs):
            started.set()
            if not release.wait(8):
                raise TimeoutError("Test did not release agent")
            return "Done"

        with patch("agent_core.reasoning_selector.ollama_reasoning_modes", return_value=[False, "low", "xhigh"]):
            with patch("agent_core.tui.run_agent", side_effect=complete) as agent:
                app = OceanusApp()
                async with app.run_test(size=(100, 35)) as pilot:
                    try:
                        selector = app.query_one(ReasoningSelector)
                        await until(lambda: not selector.loading_modes)
                        selector.value = "mode-1"
                        await pilot.pause()
                        editor = app.query_one(PromptEditor)
                        editor.text = "Explain"
                        editor.focus()
                        await pilot.press("enter")
                        await until(started.is_set)
                        self.assertTrue(selector.disabled)
                        selector.value = "mode-2"
                        await pilot.pause()
                        self.assertEqual(selector.value, "mode-1")
                        self.assertEqual(agent.call_args.kwargs["reasoning"], "low")
                    finally:
                        release.set()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    self.assertFalse(selector.disabled)

    async def test_late_metadata_cannot_replace_newer_model_choices(self):
        started, release = Event(), Event()

        def discover(model):
            if model == "old":
                started.set()
                if not release.wait(8):
                    raise TimeoutError("Test did not release lookup")
                return ["xhigh"]
            return [False, True]

        with patch("agent_core.reasoning_selector.ollama_reasoning_modes", side_effect=discover):
            app = SelectorApp()
            async with app.run_test() as pilot:
                selector = app.query_one(ReasoningSelector)
                try:
                    selector.set_model("ollama_chat/old")
                    await until(started.is_set)
                    selector.set_model("ollama_chat/new")
                    await until(lambda: not selector.loading_modes)
                    self.assertEqual(selector.modes, {"auto": None, "mode-0": False, "mode-1": True})
                finally:
                    release.set()
                await app.workers.wait_for_complete()
                await pilot.pause()
                self.assertEqual(selector.model, "ollama_chat/new")
                self.assertNotIn("xhigh", selector.modes.values())

    async def test_lookup_failure_and_unsupported_models_keep_default(self):
        for result in (OSError("Offline"), []):
            with self.subTest(result=result):
                target = "agent_core.reasoning_selector.ollama_reasoning_modes"
                if isinstance(result, Exception):
                    lookup = patch(target, side_effect=result)
                else:
                    lookup = patch(target, return_value=result)
                with lookup:
                    app = SelectorApp()
                    async with app.run_test():
                        selector = app.query_one(ReasoningSelector)
                        selector.set_model(QWEN_Q4_MODEL)
                        await until(lambda: not selector.loading_modes)
                        self.assertTrue(selector.disabled)
                        self.assertIsNone(selector.reasoning)

    async def test_metadata_arriving_during_task_keeps_control_locked(self):
        started, release = Event(), Event()

        def discover(model):
            started.set()
            if not release.wait(8):
                raise TimeoutError("Test did not release lookup")
            return [False, "xhigh"]

        with patch("agent_core.reasoning_selector.ollama_reasoning_modes", side_effect=discover):
            app = SelectorApp()
            async with app.run_test() as pilot:
                selector = app.query_one(ReasoningSelector)
                try:
                    selector.set_model(QWEN_Q4_MODEL)
                    await until(started.is_set)
                    selector.set_task_busy(True)
                finally:
                    release.set()
                await app.workers.wait_for_complete()
                await pilot.pause()
                self.assertTrue(selector.disabled)
                self.assertIsNone(selector.reasoning)
                selector.set_task_busy(False)
                self.assertFalse(selector.disabled)

    async def test_switching_to_cloud_discards_pending_local_lookup(self):
        started, release = Event(), Event()

        def discover(model):
            started.set()
            if not release.wait(8):
                raise TimeoutError("Test did not release lookup")
            return ["xhigh"]

        with patch("agent_core.reasoning_selector.ollama_reasoning_modes", side_effect=discover):
            app = SelectorApp()
            async with app.run_test() as pilot:
                selector = app.query_one(ReasoningSelector)
                try:
                    selector.set_model(QWEN_Q4_MODEL)
                    await until(started.is_set)
                    selector.set_model(DEFAULT_MODEL)
                finally:
                    release.set()
                await app.workers.wait_for_complete()
                await pilot.pause()
                self.assertTrue(selector.disabled)
                self.assertEqual(selector.modes, {"auto": None})
                self.assertFalse(selector.loading_modes)


if __name__ == "__main__":
    unittest.main()
