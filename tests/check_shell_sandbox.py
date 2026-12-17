"""Sandbox prerequisite and environment checks. No model calls or sandbox launches."""
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from agent_core import shell_sandbox


class ShellSandboxFoundationTests(unittest.TestCase):
    def test_bubblewrap_lookup_ignores_inherited_path(self):
        with patch.object(shell_sandbox.sys, 'platform', 'linux'), patch.dict(
            os.environ, {'PATH': '/untrusted/workspace/bin'}
        ), patch.object(shell_sandbox.shutil, 'which', return_value='/usr/bin/bwrap') as lookup:
            self.assertEqual(shell_sandbox.find_bubblewrap(), '/usr/bin/bwrap')
        lookup.assert_called_once_with('bwrap', path='/usr/bin:/bin')

    def test_missing_bubblewrap_is_an_error_without_a_fallback(self):
        with patch.object(shell_sandbox.sys, 'platform', 'linux'), patch.object(
            shell_sandbox.shutil, 'which', return_value=None
        ):
            with self.assertRaises(RuntimeError) as caught:
                shell_sandbox.find_bubblewrap()
        self.assertIn('bubblewrap', str(caught.exception).lower())

    def test_unsupported_platform_stops_before_lookup(self):
        for platform in ['win32', 'darwin']:
            with self.subTest(platform=platform), patch.object(
                shell_sandbox.sys, 'platform', platform
            ), patch.object(shell_sandbox.shutil, 'which') as lookup:
                with self.assertRaises(RuntimeError):
                    shell_sandbox.find_bubblewrap()
                lookup.assert_not_called()

    def test_environment_excludes_credentials_startup_hooks_and_sockets(self):
        inherited = {
            'OPENAI_API_KEY': 'fake-test-key',
            'UNRECOGNIZED_SERVICE_SECRET': 'fake-secret',
            'HOME': '/private/home',
            'PATH': '/untrusted/bin',
            'TMPDIR': '/private/tmp',
            'PYTHONPATH': '/untrusted/python',
            'LD_PRELOAD': '/untrusted/library.so',
            'BASH_ENV': '/untrusted/startup.sh',
            'SSH_AUTH_SOCK': '/private/agent.sock',
            'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/private/bus',
            'VIRTUAL_ENV': '/private/venv',
            'HTTPS_PROXY': 'http://private-proxy.invalid',
        }
        with patch.dict(os.environ, inherited, clear=True):
            environment = shell_sandbox.build_shell_environment()
            self.assertEqual(dict(os.environ), inherited)
        self.assertEqual(set(environment), {'PATH', 'HOME', 'TMPDIR', 'LANG', 'LC_ALL'})
        self.assertEqual(environment['PATH'], '/usr/bin:/bin')
        self.assertEqual(environment['HOME'], '/tmp/oceanus-home')
        self.assertEqual(environment['TMPDIR'], '/tmp')
        self.assertEqual(environment['LANG'], 'C.UTF-8')
        self.assertEqual(environment['LC_ALL'], 'C.UTF-8')

    def test_each_call_returns_an_independent_environment(self):
        first = shell_sandbox.build_shell_environment()
        first['OPENAI_API_KEY'] = 'fake-added-key'
        first['PATH'] = '/changed'
        second = shell_sandbox.build_shell_environment()
        self.assertNotIn('OPENAI_API_KEY', second)
        self.assertEqual(second['PATH'], '/usr/bin:/bin')

    @unittest.skipUnless(sys.platform == 'linux', 'Linux child-process check')
    def test_explicit_environment_reaches_a_real_child_without_parent_secrets(self):
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'fake-test-key',
                                     'UNRECOGNIZED_SERVICE_SECRET': 'fake-secret'}):
            environment = shell_sandbox.build_shell_environment()
            result = subprocess.run(
                [sys.executable, '-S', '-c', 'import json, os; print(json.dumps(dict(os.environ)))'],
                env=environment,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        self.assertEqual(json.loads(result.stdout), environment)


if __name__ == '__main__':
    unittest.main()
