""" Checks for model profiles read from a scratch home folder """

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import model_client, model_profiles
from agent_core.cli import main
from agent_core.compaction_runtime import compact_before_request
from agent_core.loop import run_agent
from agent_core.model_profiles import (
    BASIC_PROFILE, TESTED_PROFILES, ensure_model_profile, get_model_profile, preferred_startup_model,
)
from tests.check_context_estimate import DEVSTRAL
from tests.check_model_truncation import response, with_ollama_status


QWEN = model_client.QWEN_Q4_MODEL
NEW_MODEL = "ollama_chat/new-model:7b"


class ProfileTestCase(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        # The size settings from the environment would win over the profile, so they're removed
        cleared = {"HOME": str(self.home)}
        self.enterContext(patch.dict(os.environ, cleared, clear=True))

    def write_profiles(self, data) -> Path:
        path = self.home / ".oceanus" / "model-profiles.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_text(json.dumps(data), encoding="utf-8")
        return path


class LookupTests(ProfileTestCase):
    def test_qwen_keeps_its_tested_values_without_a_file(self):
        profile = get_model_profile(QWEN)
        self.assertEqual(profile["context_tokens"], 98_304)
        self.assertEqual(profile["output_tokens"], 24_576)
        self.assertEqual(profile["thinking_budget_tokens"], 16_384)
        self.assertEqual(profile["recent_thinking_turns"], 3)
        self.assertEqual(profile["default_reasoning"], "medium")
        self.assertEqual(profile["image_token_reserve"], 16_896)
        self.assertIs(profile["careful_output_recovery"], True)
        self.assertIs(profile["preferred_at_startup"], True)

    def test_models_without_a_profile_behave_as_before(self):
        for model in (NEW_MODEL, model_client.DEFAULT_MODEL):
            with self.subTest(model=model):
                self.assertEqual(get_model_profile(model), BASIC_PROFILE)
                self.assertIsNone(model_client.default_reasoning(model))
                self.assertEqual(model_client.get_max_completion_tokens(model), 4096)
                self.assertIsNone(model_client.get_context_tokens(model))

    def test_the_file_changes_single_values_and_the_rest_stay_tested(self):
        self.write_profiles({"ollama": {"qwen3.8:27b-q4_K_M": {"context_tokens": 65_536}}})
        self.assertEqual(model_client.get_context_tokens(QWEN), 65_536)
        self.assertEqual(model_client.get_max_completion_tokens(QWEN), 24_576)
        self.assertEqual(model_client.default_reasoning(QWEN), "medium")

    def test_the_file_can_add_a_new_model(self):
        self.write_profiles({"ollama": {"new-model:7b": {
            "context_tokens": 32_768, "output_tokens": 8192, "default_reasoning": False,
        }}})
        self.assertEqual(model_client.get_context_tokens(NEW_MODEL), 32_768)
        self.assertEqual(model_client.get_max_completion_tokens(NEW_MODEL), 8192)
        self.assertIs(model_client.default_reasoning(NEW_MODEL), False)
        self.assertIs(get_model_profile(NEW_MODEL)["careful_output_recovery"], False)

    def test_environment_settings_still_win(self):
        self.write_profiles({"ollama": {"new-model:7b": {"context_tokens": 32_768, "output_tokens": 8192}}})
        settings = {"OCEANUS_OLLAMA_NUM_CTX": "16384", "OCEANUS_MAX_COMPLETION_TOKENS": "2048"}
        with patch.dict(os.environ, settings):
            for model in (QWEN, NEW_MODEL):
                with self.subTest(model=model):
                    self.assertEqual(model_client.get_context_tokens(model), 16_384)
                    self.assertEqual(model_client.get_max_completion_tokens(model), 2048)

    def test_a_hand_edit_applies_to_the_next_lookup(self):
        self.write_profiles({"ollama": {"new-model:7b": {"output_tokens": 8192}}})
        self.assertEqual(model_client.get_max_completion_tokens(NEW_MODEL), 8192)
        self.write_profiles({"ollama": {"new-model:7b": {"output_tokens": 6000}}})
        self.assertEqual(model_client.get_max_completion_tokens(NEW_MODEL), 6000)

    def test_mistakes_in_the_file_are_reported_with_the_path(self):
        cases = {
            "broken JSON": ("{not json", "isn't valid JSON"),
            "a list": ([], "must hold one"),
            "ollama not an object": ({"ollama": []}, "must be an object of model profiles"),
            "profile not an object": ({"ollama": {"a": 5}}, "must be an object"),
            "unknown setting": ({"ollama": {"a": {"context_size": 5}}}, "context_size isn't a profile setting"),
            "text number": ({"ollama": {"a": {"context_tokens": "32768"}}}, "whole number above 0"),
            "zero": ({"ollama": {"a": {"output_tokens": 0}}}, "whole number above 0"),
            "true as a number": ({"ollama": {"a": {"context_tokens": True}}}, "whole number above 0"),
            "bad level": ({"ollama": {"a": {"default_reasoning": "Very High!"}}}, "default_reasoning must be"),
            "text for true": ({"ollama": {"a": {"careful_output_recovery": "yes"}}}, "must be true or false"),
        }
        for name, (data, message) in cases.items():
            with self.subTest(name):
                path = self.write_profiles(data)
                with self.assertRaises(ValueError) as raised:
                    # A mistake in any profile is reported, even for another model
                    get_model_profile(QWEN)
                self.assertIn(message, str(raised.exception))
                self.assertIn(str(path), str(raised.exception))

    def test_null_values_are_allowed(self):
        self.write_profiles({"ollama": {"qwen3.8:27b-q4_K_M": {"image_token_reserve": None}}})
        self.assertIsNone(get_model_profile(QWEN)["image_token_reserve"])

    def test_startup_model_comes_from_the_profiles(self):
        self.assertEqual(preferred_startup_model([NEW_MODEL, QWEN]), QWEN)
        self.assertIsNone(preferred_startup_model([NEW_MODEL]))
        self.write_profiles({"ollama": {"new-model:7b": {"preferred_at_startup": True},
                                        "qwen3.8:27b-q4_K_M": {"preferred_at_startup": False}}})
        self.assertEqual(preferred_startup_model([QWEN, NEW_MODEL]), NEW_MODEL)


class ProfileUseTests(ProfileTestCase):
    def test_a_profile_image_reserve_lets_compaction_count_images(self):
        messages = [
            {"role": "user", "content": "Look", "attachments": [{"path": "a.png"}]},
            {"role": "assistant", "content": "Seen."},
        ]
        estimates = []

        def estimate(*arguments, **options):
            estimates.append(options["image_tokens_per_image"])
            return 10

        with patch("agent_core.compaction_runtime.estimate_request_tokens", side_effect=estimate):
            # Without a measured reserve, conversations with images skip compaction
            self.write_profiles({"ollama": {"new-model:7b": {"context_tokens": 32_768}}})
            self.assertFalse(compact_before_request(deepcopy(messages), [], model=NEW_MODEL))
            self.assertEqual(estimates, [])
            self.write_profiles({"ollama": {"new-model:7b": {"context_tokens": 32_768, "image_token_reserve": 1200}}})
            self.assertFalse(compact_before_request(deepcopy(messages), [], model=NEW_MODEL))
        self.assertEqual(estimates, [1200])

    def test_careful_recovery_follows_the_profile(self):
        progress = []
        for careful in (True, False):
            with self.subTest(careful=careful):
                self.write_profiles({"ollama": {"new-model:7b": {
                    "context_tokens": 32_768, "careful_output_recovery": careful,
                }}})
                # Ollama marks a cut-off answer with the stop reason "length"
                replies = [with_ollama_status(response("length", "Unfinished"), "length"),
                           with_ollama_status(response(content="Recovered answer"))]
                with patch("agent_core.model_client.completion", side_effect=replies) as provider:
                    answer = run_agent("Write it.", model=NEW_MODEL, allowed_tools=set(),
                                       on_progress=progress.append)
                self.assertEqual(answer, "Recovered answer")
                retry = provider.call_args_list[1].kwargs
                if careful:
                    # The retry turns thinking off, as Qwen's does
                    self.assertIs(retry["think"], False)
                else:
                    self.assertNotIn("think", retry)

    def test_cli_stops_early_on_a_broken_file(self):
        self.write_profiles("{not json")
        errors = StringIO()
        with patch("sys.argv", ["oceanus", "Task.", "--model", NEW_MODEL]), \
                patch("agent_core.cli.run_agent") as agent, redirect_stderr(errors), \
                self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("Couldn't read the model profiles", errors.getvalue())
        agent.assert_not_called()


def fake_ollama(capabilities=("completion", "tools"), free_mib=25_120, loaded_mib=0, size_mib=14_474):
    """ Replace every Ollama and graphics-card call the profile builder makes """
    details = {"model_info": DEVSTRAL, "capabilities": list(capabilities)}
    free = None if free_mib is None else free_mib * 2**20
    return (
        patch("agent_core.model_profiles.get_ollama_model_info", return_value=details),
        patch("agent_core.model_profiles.ollama_model_size", return_value=size_mib * 2**20),
        patch("agent_core.model_profiles.read_free_graphics_memory", return_value=free),
        patch("agent_core.model_profiles.ollama_loaded_graphics_memory", return_value=loaded_mib * 2**20),
    )


class FirstUseTests(ProfileTestCase):
    def ensure(self, model, **fake_options):
        fakes = fake_ollama(**fake_options)
        with fakes[0] as show, fakes[1], fakes[2], fakes[3]:
            notes = ensure_model_profile(model)
        self.show = show
        return notes

    def saved(self) -> dict:
        path = self.home / ".oceanus" / "model-profiles.json"
        return json.loads(path.read_text(encoding="utf-8"))["ollama"]

    def test_a_new_model_gets_an_estimated_profile_once(self):
        notes = self.ensure(NEW_MODEL)
        profile = self.saved()["new-model:7b"]
        self.assertEqual(profile["context_tokens"], 49_152)
        self.assertEqual(profile["output_tokens"], 4096)
        self.assertIs(profile["created_automatically"], True)
        self.assertIn("25,120 MiB free graphics memory", profile["note"])
        # Every setting is written, so the file shows what can be changed
        self.assertEqual(set(profile), set(BASIC_PROFILE))
        self.assertIn("49,152 tokens of context", notes[0])
        # The second task finds the profile and asks Ollama nothing
        self.assertEqual(self.ensure(NEW_MODEL), [])
        self.show.assert_not_called()
        self.assertEqual(model_client.get_context_tokens(NEW_MODEL), 49_152)

    def test_memory_held_by_loaded_models_counts_as_free(self):
        self.ensure(NEW_MODEL, free_mib=5_000, loaded_mib=20_120)
        self.assertEqual(self.saved()["new-model:7b"]["context_tokens"], 49_152)

    def test_thinking_models_get_room_to_think(self):
        # With plenty of memory, the context reaches the upper limit and the reply gets 16,384
        self.ensure(NEW_MODEL, capabilities=("completion", "tools", "thinking"), free_mib=40_000)
        self.assertEqual(self.saved()["new-model:7b"]["output_tokens"], 16_384)
        # A small context keeps three quarters for the conversation
        self.write_profiles({})
        self.ensure(NEW_MODEL, capabilities=("completion", "tools", "thinking"), free_mib=None)
        self.assertEqual(self.saved()["new-model:7b"]["output_tokens"], 8192)

    def test_a_model_without_tools_gets_a_warning(self):
        notes = self.ensure(NEW_MODEL, capabilities=("completion",))
        self.assertEqual(len(notes), 2)
        self.assertIn("doesn't report tool support", notes[1])

    def test_qwen_saves_its_tested_values(self):
        notes = self.ensure(QWEN)
        self.show.assert_not_called()
        saved = self.saved()["qwen3.8:27b-q4_K_M"]
        for name, value in TESTED_PROFILES["qwen3.8:27b-q4_K_M"].items():
            self.assertEqual(saved[name], value)
        self.assertIs(saved["created_automatically"], False)
        self.assertIn("Saved the tested model profile", notes[0])

    def test_other_profiles_and_settings_in_the_file_are_kept(self):
        self.write_profiles({"comment": "mine", "ollama": {"other:1b": {"output_tokens": 1000}}})
        self.ensure(NEW_MODEL)
        data = json.loads((self.home / ".oceanus" / "model-profiles.json").read_text())
        self.assertEqual(data["comment"], "mine")
        self.assertEqual(data["ollama"]["other:1b"], {"output_tokens": 1000})
        self.assertIn("new-model:7b", data["ollama"])

    def test_nothing_is_written_when_ollama_cant_be_reached(self):
        with patch("agent_core.model_profiles.get_ollama_model_info", side_effect=OSError("refused")):
            self.assertEqual(ensure_model_profile(NEW_MODEL), [])
        self.assertFalse((self.home / ".oceanus" / "model-profiles.json").exists())

    def test_a_broken_file_is_reported_and_left_alone(self):
        path = self.write_profiles("{not json")
        with self.assertRaises(ValueError):
            self.ensure(NEW_MODEL)
        self.assertEqual(path.read_text(), "{not json")

    def test_openai_models_get_no_profile(self):
        self.assertEqual(self.ensure(model_client.DEFAULT_MODEL), [])
        self.assertFalse((self.home / ".oceanus").exists())

    def test_cli_prints_the_new_profile_before_the_task(self):
        output = StringIO()
        fakes = fake_ollama()
        with patch("sys.argv", ["oceanus", "Task.", "--model", NEW_MODEL, "--no-tools"]), \
                patch("agent_core.cli.run_agent", return_value="Done.") as agent, \
                fakes[0], fakes[1], fakes[2], fakes[3], redirect_stdout(output):
            main()
        agent.assert_called_once()
        self.assertIn("Made a model profile for new-model:7b", output.getvalue())


if __name__ == "__main__":
    unittest.main()
