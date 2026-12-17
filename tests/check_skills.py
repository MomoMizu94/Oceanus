""" Verify skill discovery, activation, and workspace settings without model calls """
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_core import skills


class SkillTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.root = self.home / ".oceanus" / "skills"
        self.workspace = self.home / "project"
        self.workspace.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("OCEANUS_SKILL_DIRS", None)

    def write_skill(self, name="unslop", body="Rewrite clearly", *, root=None, folder=None):
        directory = (root or self.root) / (folder or name)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "SKILL.md"
        path.write_text(f"---\nname: {name}\ndescription: A test skill\n---\n{body}\n")
        return path

    def prepare(self, task, tools=()):
        return skills.prepare_skill_prompt("BASE", task, available_tools=tools, workspace=self.workspace)

    def settings(self, text):
        path = self.workspace / ".oceanus" / "skills.toml"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        return path

    def test_default_and_configured_roots(self):
        self.assertEqual(skills.skill_directories(), [self.root])
        os.environ["OCEANUS_SKILL_DIRS"] = f"{self.root}:{self.root}:{self.home}/other"
        self.assertEqual(skills.skill_directories(), [self.root, self.home / "other"])
        os.environ["OCEANUS_SKILL_DIRS"] = ""
        self.assertEqual(skills.skill_directories(), [])
        for invalid in ["relative", f"{self.root}:"]:
            os.environ["OCEANUS_SKILL_DIRS"] = invalid
            with self.assertRaises(ValueError):
                skills.skill_directories()

    def test_queued_messages_scan_skill_mentions_independently(self):
        self.write_skill("teach")
        self.write_skill("unslop")
        prompt, notices = skills.prepare_skill_prompt(
            "BASE", "$unslop too", available_tools=(), workspace=self.workspace,
            earlier_tasks=["$teach\n```\n$quoted"],
        )
        self.assertIn("Skill $teach", prompt)
        self.assertIn("Skill $unslop", prompt)
        self.assertEqual(len(notices), 2)

    def test_missing_directories_do_not_get_created(self):
        self.assertEqual(skills.discover_skills(), ([], []))
        self.assertFalse(self.root.exists())
        os.environ["OCEANUS_SKILL_DIRS"] = str(self.root)
        self.assertIn("does not exist", skills.discover_skills()[1][0])

    def test_normal_and_system_skills_use_metadata_names(self):
        self.write_skill(folder="renamed-folder")
        self.write_skill("teach", root=self.root / ".system")
        self.write_skill("hidden", root=self.root / ".other")
        catalog, warnings = skills.discover_skills()
        self.assertEqual([skill.name for skill in catalog], ["teach", "unslop"])
        self.assertEqual(warnings, [])
        self.assertTrue(catalog[1].path.is_absolute())

    def test_yaml_quotes_blank_lines_and_multiline_description(self):
        path = self.write_skill()
        path.write_text('---\n\nname: "unslop"\ndescription: >\n  First line\n  second line\nmetadata:\n  extra: true\n\n---\nUse ä\n')
        catalog, warnings = skills.discover_skills()
        self.assertEqual(warnings, [])
        self.assertEqual(catalog[0].description, "First line second line")
        self.assertEqual(catalog[0].body, "Use ä\n")

    def test_invalid_skill_does_not_hide_valid_skill(self):
        self.write_skill()
        bad = self.write_skill("bad")
        for text in ["no header", "---\nname: bad", "---\n[]\n---\nbody",
                     "---\nname: false\ndescription: text\n---\nbody",
                     "---\nname: bad\ndescription: [wrong]\n---\nbody",
                     "---\nname: bad\ndescription: text\n---\n",
                     "---\nname: !python/object {}\n---\nbody"]:
            with self.subTest(text=text):
                bad.write_text(text)
                catalog, warnings = skills.discover_skills()
                self.assertEqual([skill.name for skill in catalog], ["unslop"])
                self.assertIn(str(bad), warnings[0])
                prompt, notices = self.prepare("$unslop Rewrite")
                self.assertIn("Rewrite clearly", prompt)
                self.assertTrue(any("Skipped" in notice for notice in notices))

    def test_nontext_oversize_symlink_and_pipe_files_are_rejected(self):
        path = self.write_skill()
        for data in [b"bad\xff", b"bad\x00", b"x" * (64 * 1024 + 1)]:
            path.write_bytes(data)
            catalog, warnings = skills.discover_skills()
            self.assertEqual(catalog, [])
            self.assertTrue(warnings)
        path.unlink()
        target = self.home / "outside"
        target.write_text("Outside")
        path.symlink_to(target)
        self.assertTrue(skills.discover_skills()[1])
        path.unlink()
        os.mkfifo(path)
        self.assertTrue(skills.discover_skills()[1])

    def test_symlink_skill_folder_is_not_followed(self):
        path = self.write_skill(root=self.home / "external")
        self.root.mkdir(parents=True)
        (self.root / "linked").symlink_to(path.parent, target_is_directory=True)
        catalog, warnings = skills.discover_skills()
        self.assertEqual(catalog, [])
        self.assertIn("symlink", warnings[0])

    def test_duplicate_names_are_errors_only_when_selected(self):
        self.write_skill()
        self.write_skill(folder="duplicate")
        self.write_skill("teach")
        self.prepare("$teach Explain")
        with self.assertRaisesRegex(ValueError, "Ambiguous skill"):
            self.prepare("$unslop Rewrite")

    def test_mentions_are_ordered_deduplicated_and_ignore_literals(self):
        task = "$teach then $unslop and $teach. `use $literal` \\$escaped $HOME ${var} $$cash $var/path\n```sh\n$code\n```\n~~~\n$more\n~~~\n$retro"
        self.assertEqual(skills.requested_skill_names(task), ["teach", "unslop", "retro"])
        self.assertEqual(skills.requested_skill_names("email$unslop $un_slop $9.99"), ["un_slop"])
        self.write_skill("un_slop")
        self.assertIn("Skill $un_slop", self.prepare("$un_slop Rewrite this")[0])

    def test_plain_task_does_not_scan_skills(self):
        with patch.object(skills, "discover_skills") as discover:
            self.assertEqual(self.prepare("Explain this"), ("BASE", []))
        discover.assert_not_called()

    def test_malformed_skill_names_remain_plain_text(self):
        invalid = "$foo__bar $build_ $foo--bar $missing-_skill $" + "a" * 65
        with patch.object(skills, "discover_skills") as discover:
            self.assertEqual(self.prepare("Explain " + invalid), ("BASE", []))
        discover.assert_not_called()
        longest = "a" * 64
        self.assertEqual(skills.requested_skill_names("$" + longest), [longest])

    def test_unknown_skill_stops_before_any_partial_activation(self):
        self.write_skill()
        with self.assertRaisesRegex(ValueError, "Unknown skill \\$missing"):
            self.prepare("$unslop $missing")

    def test_only_selected_bodies_are_injected_with_reference_directory(self):
        path = self.write_skill(body="Read references/style.md")
        self.write_skill("teach", body="UNSELECTED_BODY")
        prompt, notices = self.prepare("$unslop Rewrite", tools=["read_file"])
        self.assertIn(str(path.parent), prompt)
        self.assertIn("Read references/style.md", prompt)
        self.assertNotIn("UNSELECTED_BODY", prompt)
        self.assertIn("Available Oceanus tools: read_file", prompt)
        self.assertEqual(len(notices), 1)
        self.assertIn("approvals", prompt)

    def test_skill_edits_and_removal_are_reloaded(self):
        path = self.write_skill(body="FIRST_BODY")
        self.assertIn("FIRST_BODY", self.prepare("$unslop")[0])
        self.write_skill(body="SECOND_BODY")
        self.assertNotIn("FIRST_BODY", self.prepare("$unslop")[0])
        self.assertIn("SECOND_BODY", self.prepare("$unslop")[0])
        self.assertEqual(self.prepare("Continue"), ("BASE", []))
        path.unlink()
        with self.assertRaises(ValueError):
            self.prepare("$unslop")

    def test_activation_and_catalog_limits(self):
        self.write_skill()
        with patch.object(skills, "MAX_ACTIVE_SKILLS", 1):
            with self.assertRaisesRegex(ValueError, "at most"):
                self.prepare("$unslop $teach")
        with patch.object(skills, "MAX_SKILL_ENTRIES", 0):
            with self.assertRaisesRegex(ValueError, "Too many"):
                self.prepare("$unslop")
        with patch.object(skills, "MAX_SKILL_PROMPT_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "exceed"):
                self.prepare("$unslop")

    def test_declared_dependencies_are_reported_without_installing(self):
        path = self.write_skill()
        metadata = path.parent / "agents" / "openai.yaml"
        metadata.parent.mkdir()
        metadata.write_text('dependencies:\n  tools:\n    - type: mcp\n      value: remote-server\n    - type: function\n      value: read_file\n')
        prompt, notices = self.prepare("$unslop", tools=["read_file"])
        self.assertIn("unavailable dependency 'remote-server'", prompt)
        self.assertNotIn("unavailable dependency 'read_file'", prompt)
        self.assertEqual(len(notices), 2)

    def test_invalid_selected_dependency_metadata_is_an_error(self):
        path = self.write_skill()
        metadata = path.parent / "agents" / "openai.yaml"
        metadata.parent.mkdir()
        metadata.write_text("dependencies: wrong")
        with self.assertRaises(ValueError):
            self.prepare("$unslop")

    def test_workspace_defaults_reload_and_never_apply_to_other_workspaces(self):
        self.write_skill()
        self.write_skill("teach")
        path = self.settings('[skills]\nalways = ["unslop"]\n')
        self.assertIn("Skill $unslop", self.prepare("Explain")[0])
        prompt, notices = self.prepare("$unslop $teach Explain")
        self.assertEqual(len(notices), 2)
        elsewhere = self.home / "other"
        elsewhere.mkdir()
        self.assertEqual(skills.prepare_skill_prompt("BASE", "Explain", available_tools=[], workspace=elsewhere), ("BASE", []))
        path.write_text('[skills]\nalways = ["teach"]\n')
        self.assertNotIn("Skill $unslop", self.prepare("Explain")[0])
        path.unlink()
        self.assertEqual(self.prepare("Explain"), ("BASE", []))

    def test_invalid_workspace_settings_and_unknown_defaults_stop_task(self):
        for text in ['invalid toml', 'skills = []', '[skills]\nalways = "unslop"',
                     '[skills]\nalways = [false]', '[skills]\nalways = ["missing"]']:
            with self.subTest(text=text):
                self.settings(text)
                with self.assertRaises(ValueError):
                    self.prepare("Explain")


if __name__ == "__main__":
    unittest.main()
