"""Launch a minimal Bubblewrap runtime. No workspace mount or model requests."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent_core import shell_sandbox


class SandboxArgumentTests(unittest.TestCase):
    def test_builder_clears_ambient_environment_and_sets_only_approved_values(self):
        with patch.object(shell_sandbox, 'find_bubblewrap', return_value='/usr/bin/bwrap'), patch.dict(
            os.environ, {'OPENAI_API_KEY': 'fake-parent-secret', 'PATH': '/untrusted/bin'}
        ):
            arguments = shell_sandbox.build_sandbox_base_args()
        self.assertEqual(arguments[0], '/usr/bin/bwrap')
        self.assertNotIn('fake-parent-secret', arguments)
        self.assertNotIn('/untrusted/bin', arguments)
        self.assertIn('--clearenv', arguments)
        environment = {}
        for index, argument in enumerate(arguments):
            if argument == '--setenv':
                self.assertGreater(index, arguments.index('--clearenv'))
                environment[arguments[index + 1]] = arguments[index + 2]
        self.assertEqual(environment, shell_sandbox.build_shell_environment())
        self.assertNotIn('--bind', arguments)
        self.assertNotIn('--share-net', arguments)
        self.assertNotIn('--not-a-security-boundary', arguments)

    def test_missing_launcher_propagates_without_a_shell_fallback(self):
        error = RuntimeError('Fixture launcher missing')
        with patch.object(shell_sandbox, 'find_bubblewrap', side_effect=error):
            with self.assertRaises(RuntimeError) as caught:
                shell_sandbox.build_sandbox_base_args()
        self.assertIs(caught.exception, error)

    def test_mutating_one_launch_does_not_change_the_next(self):
        with patch.object(shell_sandbox, 'find_bubblewrap', return_value='/usr/bin/bwrap'):
            first = shell_sandbox.build_sandbox_base_args()
            first.extend(['--bind', '/private', '/private'])
            second = shell_sandbox.build_sandbox_base_args()
        self.assertNotIn('/private', second)


@unittest.skipUnless(sys.platform == 'linux', 'Bubblewrap runtime requires Linux')
class SandboxRuntimeTests(unittest.TestCase):
    def run_python(self, source, *extra):
        arguments = shell_sandbox.build_sandbox_base_args()
        arguments.extend(['--', '/usr/bin/python3', '-S', '-c', source, *extra])
        result = subprocess.run(
            arguments,
            env=shell_sandbox.build_shell_environment(),
            cwd='/',
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_host_files_are_hidden_and_system_tools_are_read_only(self):
        with TemporaryDirectory(prefix='oceanus-sandbox-test-') as directory:
            marker = Path(directory) / 'host-note.txt'
            marker.write_text('Host fixture must stay hidden.', encoding='utf-8')
            result = self.run_python('''
import json, os, sys
from pathlib import Path
print(json.dumps({
    'host_marker_visible': Path(sys.argv[1]).exists(),
    'workspace_visible': Path(sys.argv[2]).exists(),
    'home_visible': Path(sys.argv[3]).exists(),
    'host_etc_visible': Path('/etc').exists(),
    'host_run_visible': Path('/run').exists(),
    'usr_read_only': bool(os.statvfs('/usr').f_flag & os.ST_RDONLY),
    'cwd': os.getcwd(),
    'home': os.environ['HOME'],
}))
''', str(marker), str(Path.cwd()), str(Path.home()))
            self.assertEqual(marker.read_text(encoding='utf-8'), 'Host fixture must stay hidden.')
        for field in ['host_marker_visible', 'workspace_visible', 'home_visible',
                      'host_etc_visible', 'host_run_visible']:
            self.assertFalse(result[field], field)
        self.assertTrue(result['usr_read_only'])
        self.assertEqual(result['cwd'], shell_sandbox.SANDBOX_HOME)
        self.assertEqual(result['home'], shell_sandbox.SANDBOX_HOME)

    def test_private_temporary_files_do_not_survive_a_launch(self):
        name = 'probe-' + uuid4().hex
        created = self.run_python('''
import json, os, sys
from pathlib import Path
path = Path(os.environ['HOME']) / sys.argv[1]
path.write_text('Private temporary data.', encoding='utf-8')
print(json.dumps(path.read_text(encoding='utf-8')))
''', name)
        self.assertEqual(created, 'Private temporary data.')
        exists = self.run_python('''
import json, os, sys
from pathlib import Path
print(json.dumps((Path(os.environ['HOME']) / sys.argv[1]).exists()))
''', name)
        self.assertFalse(exists)

    def test_process_and_network_namespaces_are_separate(self):
        parent_pid_namespace = os.readlink('/proc/self/ns/pid')
        parent_net_namespace = os.readlink('/proc/self/ns/net')
        result = self.run_python('''
import json, os, socket
print(json.dumps({
    'pid_namespace': os.readlink('/proc/self/ns/pid'),
    'net_namespace': os.readlink('/proc/self/ns/net'),
    'interfaces': [name for index, name in socket.if_nameindex()],
}))
''')
        self.assertNotEqual(result['pid_namespace'], parent_pid_namespace)
        self.assertNotEqual(result['net_namespace'], parent_net_namespace)
        self.assertEqual(result['interfaces'], ['lo'])

    def test_inner_environment_drops_secrets_even_if_caller_passes_extra_variables(self):
        arguments = shell_sandbox.build_sandbox_base_args()
        arguments.extend(['--', '/usr/bin/python3', '-S', '-c',
                          'import json, os; print(json.dumps(dict(os.environ)))'])
        environment = shell_sandbox.build_shell_environment()
        environment['OPENAI_API_KEY'] = 'fake-runtime-secret'
        result = subprocess.run(arguments, env=environment, cwd='/',
                                stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        observed = json.loads(result.stdout)
        self.assertNotIn('OPENAI_API_KEY', observed)
        for name, value in shell_sandbox.build_shell_environment().items():
            self.assertEqual(observed[name], value)


if __name__ == '__main__':
    unittest.main()
