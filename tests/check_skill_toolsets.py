"""Built-in skills, the skill catalog and tools switched on by load_skill. No model calls."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.skills import (
    Skill, SkillLoader, add_skill_catalog, built_in_skills, loadable_skills, previously_loaded_skills,
)
from agent_core.tools.registry import CORE_TOOLS, OPT_IN_TOOLS, TOOL_REGISTRY


def tool_call(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def model_reply(*calls: SimpleNamespace, content=None) -> Mock:
    reply = Mock(content=content, tool_calls=list(calls))
    dumped = {"role": "assistant"}
    if content is not None:
        dumped["content"] = content
    if calls:
        dumped["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name, "arguments": call.function.arguments}}
            for call in calls
        ]
    reply.model_dump.return_value = dumped
    return reply


def tool_names_per_request(model: Mock) -> list[set[str]]:
    names = []
    for call in model.call_args_list:
        names.append(set(call.kwargs["allowed_tools"]))
    return names


def user_skill(folder: Path, name: str, *, system: bool = False) -> Skill:
    parent = folder / (".system" if system else "skills") / name
    parent.mkdir(parents=True)
    path = parent / "SKILL.md"
    path.write_text(f"---\nname: {name}\ndescription: User {name}\n---\nUse {name}.\n", encoding="utf-8")
    return Skill(name, f"User {name}", path, f"Use {name}.\n")


class BuiltInSkillTests(unittest.TestCase):
    def test_built_in_skills_name_registered_tools(self):
        skills = built_in_skills()
        self.assertEqual([skill.name for skill in skills],
                         ["csv-reports", "document-export", "image-generation", "pdf-reading", "web-research"])
        for skill in skills:
            with self.subTest(skill=skill.name):
                self.assertTrue(skill.tools)
                for tool in skill.tools:
                    self.assertIn(tool, TOOL_REGISTRY)
                    self.assertNotIn(tool, CORE_TOOLS)

    def test_every_tool_outside_the_core_belongs_to_a_built_in_skill(self):
        # Opt-in tools are reached only through --tools
        reachable = set(CORE_TOOLS) | {"load_skill"} | set(OPT_IN_TOOLS)
        for skill in built_in_skills():
            reachable.update(skill.tools)
        self.assertEqual(reachable, set(TOOL_REGISTRY))

    def test_installed_skill_replaces_built_in_and_system_copies_stay_out(self):
        with TemporaryDirectory() as folder:
            installed = [
                user_skill(Path(folder), "csv-reports"),
                user_skill(Path(folder), "research"),
                user_skill(Path(folder), "imagegen", system=True),
            ]
            names = {skill.name: skill for skill in loadable_skills(installed)}
        self.assertIn("research", names)
        self.assertNotIn("imagegen", names)
        self.assertEqual(names["csv-reports"].description, "User csv-reports")
        self.assertIn("web-research", names)


class SkillLoaderTests(unittest.TestCase):
    def setUp(self):
        self.loader = SkillLoader(built_in_skills(), CORE_TOOLS)

    def test_core_tools_and_load_skill_come_first(self):
        self.assertEqual(self.loader.active_tools(), set(CORE_TOOLS) | {"load_skill"})

    def test_loading_adds_tools_and_returns_instructions(self):
        text = self.loader.load("csv-reports")
        self.assertIn("profile_csv", self.loader.active_tools())
        self.assertIn("export_pdf", self.loader.active_tools())
        self.assertIn("Loaded skill csv-reports", text)
        self.assertIn("counts_by_group", text)

    def test_unknown_skill_lists_available_ones(self):
        with self.assertRaisesRegex(ValueError, "Available skills: csv-reports, document-export"):
            self.loader.load("nope")

    def test_skill_for_tool(self):
        self.assertEqual(self.loader.skill_for_tool("web_search"), "web-research")
        self.assertIsNone(self.loader.skill_for_tool("read_file"))

    def test_catalog_lists_each_skill_once(self):
        with patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""}):
            prompt, loader, warnings = add_skill_catalog("BASE", "Summarize data.csv", core_tools=CORE_TOOLS)
        self.assertTrue(prompt.startswith("BASE\n\nSkills add instructions"))
        for skill in built_in_skills():
            self.assertEqual(prompt.count(f"- {skill.name}: "), 1)
        self.assertEqual(loader.loaded, [])
        self.assertEqual(warnings, [])

    def test_dollar_selected_built_in_skill_starts_loaded(self):
        with patch.dict(os.environ, {"OCEANUS_SKILL_DIRS": ""}):
            _, loader, _ = add_skill_catalog("BASE", "Use $csv-reports on data.csv", core_tools=CORE_TOOLS)
        self.assertEqual(loader.loaded, ["csv-reports"])
        self.assertIn("analyze_csv", loader.active_tools())

    def test_only_successful_loads_count_from_history(self):
        history = [
            {"role": "assistant", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "load_skill", "arguments": '{"name": "csv-reports"}'}},
                {"id": "b", "type": "function", "function": {"name": "load_skill", "arguments": '{"name": "nope"}'}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": json.dumps({"tool": "load_skill", "status": "success", "content": "x"})},
            {"role": "tool", "tool_call_id": "b", "content": json.dumps({"tool": "load_skill", "status": "error", "message": "x"})},
        ]
        self.assertEqual(previously_loaded_skills(history), ["csv-reports"])


class LoopSkillTests(unittest.TestCase):
    def run_with_loader(self, replies, *, history=None, allowed_tools=None):
        history = [] if history is None else history
        loader = SkillLoader(built_in_skills(), CORE_TOOLS)
        handler_results = []

        def handler(**arguments):
            handler_results.append(arguments)
            return "Example result"

        real_lookup = __import__("agent_core.tools.registry", fromlist=["get_tool_function"]).get_tool_function

        def lookup(name):
            # Let load_skill run for real; stub the other tools
            if name == "load_skill":
                return real_lookup(name)
            return handler

        with TemporaryDirectory() as workspace, patch("agent_core.loop.call_model", side_effect=replies) as model, \
                patch("agent_core.loop.get_tool_function", side_effect=lookup):
            answer = run_agent("Summarize data.csv", conversation_history=history, skill_loader=loader,
                               workspace=Path(workspace), allowed_tools=allowed_tools)
        return answer, model, history, loader

    def test_first_request_has_core_tools_and_loading_adds_skill_tools_next_turn(self):
        replies = [
            model_reply(tool_call("a", "load_skill", {"name": "csv-reports"})),
            model_reply(tool_call("b", "profile_csv", {"path": "data.csv", "delimiter": "comma"})),
            model_reply(content="Done."),
        ]
        answer, model, history, loader = self.run_with_loader(replies)
        requests = tool_names_per_request(model)
        self.assertEqual(answer, "Done.")
        self.assertEqual(requests[0], set(CORE_TOOLS) | {"load_skill"})
        self.assertIn("profile_csv", requests[1])
        self.assertNotIn("web_search", requests[1])
        loaded = json.loads(history[-4]["content"])
        self.assertEqual(loaded["status"], "success")
        self.assertIn("Loaded skill csv-reports", loaded["content"])
        self.assertEqual(json.loads(history[-2]["content"])["status"], "success")

    def test_calling_an_unloaded_tool_names_the_skill_to_load(self):
        replies = [
            model_reply(tool_call("a", "web_search", {"query": "news"})),
            model_reply(content="Done."),
        ]
        _, _, history, _ = self.run_with_loader(replies)
        result = json.loads(history[-2]["content"])
        self.assertEqual(result["status"], "error")
        self.assertIn("load_skill with name 'web-research'", result["message"])

    def test_skills_loaded_in_an_earlier_task_keep_their_tools(self):
        first = [
            model_reply(tool_call("a", "load_skill", {"name": "csv-reports"})),
            model_reply(content="Loaded."),
        ]
        _, _, history, _ = self.run_with_loader(first)
        _, model, _, _ = self.run_with_loader([model_reply(content="Done.")], history=deepcopy(history))
        self.assertIn("analyze_csv", tool_names_per_request(model)[0])

    def test_allowlist_still_limits_skill_tools(self):
        replies = [
            model_reply(tool_call("a", "load_skill", {"name": "csv-reports"})),
            model_reply(content="Done."),
        ]
        _, model, _, _ = self.run_with_loader(replies, allowed_tools={"read_file", "load_skill", "profile_csv"})
        requests = tool_names_per_request(model)
        self.assertEqual(requests[0], {"read_file", "load_skill"})
        self.assertEqual(requests[1], {"read_file", "load_skill", "profile_csv"})

    def test_without_a_loader_every_tool_except_load_skill_and_opt_in_tools_is_offered(self):
        with patch("agent_core.loop.call_model", side_effect=[model_reply(content="Done.")]) as model:
            run_agent("Hello", conversation_history=[])
        expected = set(TOOL_REGISTRY) - {"load_skill"} - set(OPT_IN_TOOLS)
        self.assertEqual(tool_names_per_request(model)[0], expected)


if __name__ == "__main__":
    unittest.main()
