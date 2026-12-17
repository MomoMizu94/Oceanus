""" Checks for the model that writes image prompts, with Ollama faked """

from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import image_prompt_writer, ollama_chat
from agent_core.local_image_config import (
    build_image_workflow, get_image_profile, image_profiles, load_image_config, resolve_image_config,
    with_image_profile,
)
from agent_core.loop import run_agent
from agent_core.tools.image_generation import generate_image
from tests.check_local_image_generation import png_bytes
from tests.check_tool_allowlist import final_reply, request


# Made-up names, so no real model names are stored in the tests
WRITER = "example-owner/example-writer:7b"
USER_PROFILES = {
    "example": {"graph": "sdxl", "label": "Example", "checkpoint": "example-sdxl.safetensors",
                "steps": 24, "prompt_style": "tags"},
}


def user_config(**changes):
    """ A resolved configuration that selects the made-up SDXL profile """
    return resolve_image_config({"profile": "example", "profiles": USER_PROFILES, **changes})


def config(**changes):
    """ A resolved image configuration with the writer turned on """
    return resolve_image_config({"prompt_model": WRITER, **changes})


def ollama_answer(content, reason="stop"):
    """ Ollama's raw answer with the given text """
    return json.dumps({"message": {"role": "assistant", "content": content},
                       "done": True, "done_reason": reason, "prompt_eval_count": 300, "eval_count": 80})


class SettingTests(unittest.TestCase):
    def test_writer_is_off_by_default(self):
        self.assertEqual(resolve_image_config({})["prompt_model"], "")

    def test_model_names(self):
        for name in (WRITER, "qwen3.8:27b-q4_K_M", "llama3", "owner/model"):
            with self.subTest(name=name):
                self.assertEqual(resolve_image_config({"prompt_model": name})["prompt_model"], name)
        for name in ("http://x/model", "../model", "a b", "owner/x/y", ":tag", 5, None, "x" * 201):
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve_image_config({"prompt_model": name})


class ConfigFileTests(unittest.TestCase):
    def test_broken_file_names_itself(self):
        # Two objects in one file happened when a new block was pasted below the old one
        cases = [b'{"profile": "z-image-base"}\n{"prompt_model": "x"}\n', b'{"profile": ', b'\xff']
        for raw in cases:
            with self.subTest(raw=raw), TemporaryDirectory() as home:
                folder = Path(home) / ".oceanus"
                folder.mkdir()
                (folder / "image-generation.json").write_bytes(raw)
                with patch("pathlib.Path.home", return_value=Path(home)):
                    with self.assertRaisesRegex(ValueError, r"image-generation\.json is not valid JSON"):
                        load_image_config()


class ProfileTests(unittest.TestCase):
    """ Profiles from the user's file, and switching between them """

    def test_user_sdxl_profile_uses_one_checkpoint_file(self):
        workflow = build_image_workflow(user_config(), "1girl, lighthouse", "lowres", "portrait", 5)
        loader = workflow["1"]
        self.assertEqual(loader["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(loader["inputs"]["ckpt_name"], "example-sdxl.safetensors")
        sampler = workflow["11"]["inputs"]
        # Settings the profile leaves out come from the SDXL defaults
        self.assertEqual((sampler["steps"], sampler["cfg"], sampler["sampler_name"], sampler["scheduler"]),
                         (24, 5.0, "euler_ancestral", "karras"))
        self.assertEqual(workflow["7"]["inputs"]["width"], 768)
        self.assertEqual(workflow["4"]["inputs"]["text"], "1girl, lighthouse")
        # The text encoder and VAE come from the same checkpoint
        self.assertEqual(workflow["4"]["inputs"]["clip"], ["1", 1])
        self.assertEqual(workflow["12"]["inputs"]["vae"], ["1", 2])
        self.assertEqual(get_image_profile(user_config())["label"], "Example")

    def test_z_image_workflow_is_unchanged(self):
        workflow = build_image_workflow(resolve_image_config({}), "A tree", "", "square", 1)
        self.assertEqual(workflow["1"]["class_type"], "UNETLoader")

    def test_bad_user_profiles_are_refused(self):
        good = USER_PROFILES["example"]
        cases = {
            "missing graph": {"checkpoint": "x.safetensors"},
            "unknown graph": good | {"graph": "flux"},
            "missing checkpoint": {"graph": "sdxl"},
            "path as checkpoint": good | {"checkpoint": "../x.safetensors"},
            "unknown option": good | {"workflow": {}},
            "option from the other graph": good | {"shift": 3},
            "steps too high": good | {"steps": 1000},
            "steps not whole": good | {"steps": 2.5},
            "cfg as true": good | {"cfg": True},
            "odd sampler name": good | {"sampler": "Euler A"},
            "bad prompt style": good | {"prompt_style": "poems"},
            "long label": good | {"label": "x" * 25},
            "control character in label": good | {"label": "a\nb"},
        }
        for reason, entry in cases.items():
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                image_profiles({"profiles": {"example": entry}})
        for name in ("Upper", "has space", "z-image-base", "", "x" * 41):
            with self.subTest(name=name), self.assertRaises(ValueError):
                image_profiles({"profiles": {name: good}})
        with self.assertRaises(ValueError):
            image_profiles({"profiles": []})
        too_many = {f"p{number}": good for number in range(21)}
        with self.assertRaises(ValueError):
            image_profiles({"profiles": too_many})

    def test_switching_keeps_shared_settings_and_drops_other_model_files(self):
        options = {"profile": "z-image-base", "timeout_seconds": 900, "prompt_model": WRITER,
                   "diffusion_model": "other.safetensors", "profiles": USER_PROFILES}
        switched = with_image_profile(options, "example")
        self.assertEqual(switched, {"profile": "example", "timeout_seconds": 900, "prompt_model": WRITER,
                                    "profiles": USER_PROFILES})
        self.assertEqual(resolve_image_config(switched)["checkpoint"], "example-sdxl.safetensors")
        with self.assertRaisesRegex(ValueError, "Unknown image profile"):
            with_image_profile(options, "hassaku-v3-4")

    def test_switcher_choice_wins_over_the_file(self):
        with TemporaryDirectory() as home:
            folder = Path(home) / ".oceanus"
            folder.mkdir()
            file_options = {"profile": "z-image-base", "prompt_model": WRITER, "profiles": USER_PROFILES}
            (folder / "image-generation.json").write_text(json.dumps(file_options))
            with patch("pathlib.Path.home", return_value=Path(home)):
                self.assertEqual(load_image_config()["profile"], "z-image-base")
                chosen = load_image_config("example")
        self.assertEqual(chosen["profile"], "example")
        self.assertEqual(chosen["prompt_model"], WRITER)

    def test_writer_instructions_follow_the_prompt_style(self):
        tags = image_prompt_writer.build_writer_messages("a fox", "", "", "square", "tags")[0]["content"]
        sentences = image_prompt_writer.build_writer_messages("a fox", "", "", "square")[0]["content"]
        self.assertIn("comma-separated tags", tags)
        self.assertNotIn("descriptive sentences", tags)
        self.assertIn("descriptive sentences", sentences)


class RequestTests(unittest.TestCase):
    def test_answer_schema_reaches_ollama_as_format(self):
        payload = ollama_chat.build_payload("ollama_chat/m", [], tools=None, num_predict=5,
                                            answer_schema={"type": "object"})
        self.assertEqual(payload["format"], {"type": "object"})
        payload = ollama_chat.build_payload("ollama_chat/m", [], tools=None, num_predict=5)
        self.assertNotIn("format", payload)

    def test_writer_reads_the_users_words_and_the_notes(self):
        messages = image_prompt_writer.build_writer_messages(
            "Piirrä majakka myrskyssä", "lighthouse, storm, night", "", "landscape")
        self.assertEqual(messages[0]["role"], "system")
        text = messages[1]["content"]
        self.assertIn("User's request:\nPiirrä majakka myrskyssä", text)
        self.assertIn("lighthouse, storm, night", text)
        self.assertIn("Things the chat assistant wants kept out:\n(none)", text)
        self.assertIn("landscape, 1344x768", text)

    def test_long_requests_keep_their_end(self):
        request = "start " + "x" * 30_000 + " draw a red fox"
        text = image_prompt_writer.build_writer_messages(request, "", "", "square")[1]["content"]
        self.assertIn("[...]", text)
        self.assertIn("draw a red fox", text)
        self.assertNotIn("start ", text)


class WriteTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.payloads = []

        def unload(model, deadline, should_cancel):
            self.events.append(("unload", model))
            return True

        def post(base_url, payload, timeout_seconds):
            self.events.append(("write", payload["model"]))
            self.payloads.append(payload)
            return self.answer

        self.answer = ollama_answer(json.dumps({"prompt": "A lighthouse in a storm at night", "negative_prompt": "text"}))
        for target, fake in (("agent_core.image_prompt_writer.unload_active_ollama", unload),
                             ("agent_core.ollama_chat.post_chat", post)):
            patcher = patch(target, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, **options):
        return image_prompt_writer.write_image_prompt(
            config(**options), "Draw a lighthouse", "lighthouse", "", "square", 7,
            active_model="ollama_chat/qwen3.8:27b-q4_K_M",
        )

    def test_chat_model_leaves_then_writer_writes_then_leaves(self):
        self.assertEqual(self.write(), ("A lighthouse in a storm at night", "text"))
        self.assertEqual(self.events, [
            ("unload", "ollama_chat/qwen3.8:27b-q4_K_M"),
            ("write", WRITER),
            ("unload", "ollama_chat/" + WRITER),
        ])
        payload = self.payloads[0]
        self.assertIs(payload["think"], False)
        self.assertEqual(payload["keep_alive"], 0)
        self.assertEqual(payload["format"], image_prompt_writer.PROMPT_SCHEMA)
        self.assertEqual(payload["options"]["seed"], 7)
        self.assertEqual(payload["options"]["num_ctx"], image_prompt_writer.CONTEXT_TOKENS)

    def test_tag_profile_gets_tag_instructions(self):
        self.write(profile="example", profiles=USER_PROFILES)
        self.assertIn("comma-separated tags", self.payloads[0]["messages"][0]["content"])

    def test_chat_model_stays_when_unloading_is_off(self):
        self.write(unload_ollama=False)
        self.assertEqual(self.events[0], ("write", WRITER))

    def test_bad_answers_are_refused(self):
        cases = [
            ollama_answer("not json"),
            ollama_answer("[1]"),
            ollama_answer(json.dumps({"prompt": "x"})),
            ollama_answer(json.dumps({"prompt": "", "negative_prompt": ""})),
            ollama_answer(json.dumps({"prompt": "x" * 4001, "negative_prompt": ""})),
            ollama_answer(json.dumps({"prompt": "x", "negative_prompt": ""}), reason="length"),
        ]
        for answer in cases:
            with self.subTest(answer=answer[:60]):
                self.answer = answer
                with self.assertRaises(ValueError):
                    self.write()

    def test_writer_streams_so_esc_can_stop_it(self):
        seen = {}

        def fake_stream(base_url, payload, timeout_seconds, should_cancel=None):
            seen["stream"] = payload["stream"]
            seen["should_cancel"] = should_cancel
            # The written prompt arrives as one piece, followed by the closing line
            whole = json.loads(self.answer)
            yield json.dumps({"message": whole["message"], "done": False})
            yield json.dumps({key: value for key, value in whole.items() if key != "message"})

        def cancel_check():
            return False

        with patch("agent_core.ollama_chat.open_chat_stream", side_effect=fake_stream):
            prompt = image_prompt_writer.write_image_prompt(
                config(), "Draw a lighthouse", "lighthouse", "", "square", 7,
                active_model="ollama_chat/qwen3.8:27b-q4_K_M", should_cancel=cancel_check,
            )
        self.assertEqual(prompt, ("A lighthouse in a storm at night", "text"))
        self.assertIs(seen["stream"], True)
        self.assertIs(seen["should_cancel"], cancel_check)

    def test_esc_while_writing_stops_without_unloading_again(self):
        def cancelled_stream(base_url, payload, timeout_seconds, should_cancel=None):
            raise InterruptedError("The model request was cancelled")
            yield

        with patch("agent_core.ollama_chat.open_chat_stream", side_effect=cancelled_stream), \
                self.assertRaises(InterruptedError):
            image_prompt_writer.write_image_prompt(
                config(), "Draw a lighthouse", "lighthouse", "", "square", 7,
                active_model="ollama_chat/qwen3.8:27b-q4_K_M", should_cancel=lambda: False,
            )
        # keep_alive is 0, so Ollama drops the writer by itself once the request ends
        self.assertEqual(self.events, [("unload", "ollama_chat/qwen3.8:27b-q4_K_M")])

    def test_missing_model_becomes_a_tool_error_with_the_pull_command(self):
        error = ollama_chat.ModelConnectionError("Ollama returned HTTP 404: model not found")
        with patch("agent_core.ollama_chat.post_chat", side_effect=error):
            with self.assertRaisesRegex(OSError, f"ollama pull {WRITER}"):
                self.write()


class ToolTests(unittest.TestCase):
    """ generate_image with the writer turned on or off """

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = config()
        self.enterContext(patch("agent_core.tools.image_generation.load_image_config", side_effect=lambda profile="": self.config))
        self.writer = self.enterContext(patch("agent_core.tools.image_generation.write_image_prompt",
                                              return_value=("Written prompt", "written negative")))
        self.render = self.enterContext(patch("agent_core.tools.image_generation.generate_local_image",
                                              return_value=(png_bytes(), {"seed": 42})))

    def test_users_words_reach_the_writer_and_its_prompt_reaches_comfyui(self):
        arguments = {"prompt": "a calm lighthouse", "negative_prompt": "", "path": "picture.png",
                     "size": "landscape", "seed": 42}
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=[
            request("generate_image", arguments=json.dumps(arguments)), final_reply(),
        ]):
            run_agent("Draw a lighthouse in a wild storm", model="ollama_chat/qwen:test", conversation_history=[])
        writer_call = self.writer.call_args
        # Positional order: config, user's words, chat model's prompt, negative prompt, size, seed
        self.assertEqual(writer_call.args[1:], ("Draw a lighthouse in a wild storm", "a calm lighthouse", "",
                                                "landscape", 42))
        self.assertEqual(writer_call.kwargs["active_model"], "ollama_chat/qwen:test")
        render_call = self.render.call_args
        self.assertEqual(render_call.args[1:3], ("Written prompt", "written negative"))
        self.assertEqual(render_call.kwargs["prompt_details"], {
            "prompt_model": WRITER, "chat_model_prompt": "a calm lighthouse", "chat_model_negative_prompt": "",
        })

    def test_writer_is_skipped_when_off(self):
        self.config = resolve_image_config({})
        generate_image("A tree", "", "picture.png", "square", 1, workspace_root=self.root)
        self.writer.assert_not_called()
        self.assertEqual(self.render.call_args.args[1:3], ("A tree", ""))
        self.assertIsNone(self.render.call_args.kwargs["prompt_details"])

    def test_refused_save_never_loads_the_writer(self):
        with self.assertRaises(PermissionError):
            generate_image("A tree", "", "picture.png", "square", 1, workspace_root=self.root,
                           require_write_approval=True)
        self.writer.assert_not_called()
        self.render.assert_not_called()


if __name__ == "__main__":
    unittest.main()
