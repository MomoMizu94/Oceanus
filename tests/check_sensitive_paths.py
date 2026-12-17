"""Path classification only. No real credentials, model calls, or approvals."""

from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

from agent_core.sensitive_paths import sensitive_path_reason


class SensitivePathTests(unittest.TestCase):
    def assert_protected(self, path):
        reason = sensitive_path_reason(Path(path))
        self.assertIsInstance(reason, str)
        self.assertTrue(reason.strip())

    def test_environment_files_include_templates_and_variants(self):
        for name in (".env", ".env.local", ".env.production", ".env.example",
                     ".env.sample", ".envrc", ".ENV.LOCAL"):
            with self.subTest(name=name):
                self.assert_protected(Path("/workspace/app") / name)

    def test_credential_directories_and_their_children_are_protected(self):
        for name in (".ssh", ".aws", ".azure", ".gnupg", ".kube", ".docker"):
            for suffix in ("", "config", "nested/ordinary.txt"):
                with self.subTest(name=name, suffix=suffix):
                    self.assert_protected(Path("/fictional-home") / name / suffix)

    def test_known_multi_component_directories_are_protected(self):
        for directory in (".config/gcloud", ".local/share/oceanus/sessions",
                          ".local/share/oceanus/outputs"):
            for suffix in ("", "nested/data.json"):
                with self.subTest(directory=directory, suffix=suffix):
                    self.assert_protected(Path("/fictional-home") / directory / suffix)

    def test_common_credential_and_private_key_names(self):
        for name in (".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials",
                     "credentials.json", "service-account.json", "service_account.json",
                     "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
                     "id_ecdsa_sk", "id_ed25519_sk"):
            with self.subTest(name=name):
                self.assert_protected(Path("/workspace") / name)

    def test_possible_key_containers_require_review_even_if_named_public(self):
        for name in ("server.key", "bundle.p12", "backup.pfx", "private.pem",
                     "public-certificate.pem", "SERVER.PEM"):
            with self.subTest(name=name):
                self.assert_protected(Path("/workspace") / name)

    def test_case_variants_of_directories_and_names_remain_protected(self):
        for path in ("/workspace/.SSH/config", "/workspace/CREDENTIALS.JSON",
                     "/fictional-home/.CONFIG/GCLOUD/token.json",
                     "/fictional-home/.LOCAL/SHARE/OCEANUS/SESSIONS/chat.json"):
            with self.subTest(path=path):
                self.assert_protected(path)

    def test_ordinary_files_and_similar_names_do_not_match(self):
        for path in ("/workspace/config.py", "/workspace/README.md",
                     "/workspace/config.json", "/workspace/database.sqlite",
                     "/workspace/.gitignore", "/workspace/.environment",
                     "/workspace/.env-example", "/workspace/id_ed25519.pub",
                     "/workspace/certificate.crt", "/workspace/key.py",
                     "/workspace/.ssh-notes/config", "/workspace/docs/aws/help.md",
                     "/workspace/.config/gcloud-notes/readme.md",
                     "/workspace/.local/share/oceanus/session_notes/readme.md",
                     "/workspace/.local/other/share/oceanus/sessions/chat.json",
                     "/workspace/credentials.json.md"):
            with self.subTest(path=path):
                self.assertIsNone(sensitive_path_reason(Path(path)))

    def test_unmatched_does_not_mean_contents_are_safe(self):
        # Secret-bearing files can have ordinary names. This is a name policy,
        # not content scanning or a promise that an unmatched path is safe.
        self.assertIsNone(sensitive_path_reason(Path("/workspace/customer_export.csv")))
        self.assertIsNone(sensitive_path_reason(Path("/workspace/passwords.txt")))

    def test_public_file_inside_protected_directory_stays_protected(self):
        self.assert_protected("/fictional-home/.ssh/id_ed25519.pub")
        self.assert_protected("/workspace/.aws/README.md")

    def test_relative_paths_and_empty_path(self):
        self.assert_protected(".env")
        self.assert_protected("nested/.aws/config")
        self.assertIsNone(sensitive_path_reason(Path("src/main.py")))
        self.assertIsNone(sensitive_path_reason(Path(".")))
        self.assertIsNone(sensitive_path_reason(Path("/")))

    def test_classification_does_not_read_or_resolve_files(self):
        # Callers will check both the requested path and its resolved target.
        # Classification itself needs no access, including for nonexistent files.
        targets = ("builtins.open", "os.open", "pathlib.Path.open",
                   "pathlib.Path.read_text", "pathlib.Path.read_bytes",
                   "pathlib.Path.resolve", "pathlib.Path.stat", "pathlib.Path.lstat")
        with ExitStack() as stack:
            mocks = [stack.enter_context(patch(target, side_effect=AssertionError(
                "Classification must not access the filesystem"))) for target in targets]
            self.assert_protected("/does-not-exist/.env")
            self.assert_protected("/does-not-exist/.aws/config")
            self.assertIsNone(sensitive_path_reason(Path("/does-not-exist/main.py")))
            for mock in mocks:
                mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
