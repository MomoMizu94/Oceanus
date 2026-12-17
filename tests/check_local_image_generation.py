""" Verify local image jobs without GPU models or external providers """
from contextlib import chdir
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from agent_core.local_image_config import (
    DEFAULTS, SIZES, build_image_workflow, image_profiles, load_image_config, local_endpoint,
    resolve_image_config, validate_image_request,
)
from agent_core.local_image_http import LocalImageClient
from agent_core.local_image_runtime import (
    ImageCleanupError, cleanup_job, encode_generated_png, generate_local_image, image_job_lock,
)
from agent_core.loop import run_agent
from agent_core.tools.image_generation import generate_image
from agent_core.tools.registry import get_tool_schemas
from tests.check_tool_allowlist import request, final_reply


# A made-up user profile, so the tests cover the SDXL workflow without real model names
EXAMPLE_PROFILES = {
    'example-sdxl': {'graph': 'sdxl', 'label': 'Example', 'checkpoint': 'example-sdxl.safetensors',
                     'prompt_style': 'tags'},
}
TEST_PROFILES = image_profiles({'profiles': EXAMPLE_PROFILES})


def profile_config(name):
    """ A configuration that selects one of the test profiles """
    return {'profile': name, 'profiles': EXAMPLE_PROFILES}


def png_bytes(size=(1024, 1024)):
    output = BytesIO()
    Image.new('RGB', size, '#316f86').save(output, format='PNG')
    return output.getvalue()


class FakeComfy:
    def __init__(self):
        self.calls = []
        self.job_id = None
        self.workflow = None
        self.submitted = False
        self.done = False
        self.fail_history = False
        self.fail_submit = False
        self.fail_cleanup = False
        self.bad_filename = False
        self.output_folder = False
        self.busy = False
        self.missing_model = False
        self.cancelled = False
        self.ollama_unloaded = False
        self.raw = png_bytes()
        self.memory_samples = [0]
        self.samplers = ('res_multistep', 'euler_ancestral', 'euler')

    def client(self, endpoint, deadline, should_cancel=None):
        fake = self

        class Client:
            def __init__(self):
                self.deadline = deadline
                self.should_cancel = should_cancel

            def request(self, method, path, payload=None, **kwargs):
                fake.calls.append((method, path, deepcopy(payload)))
                if path == '/free':
                    if fake.fail_cleanup:
                        raise OSError('cleanup unavailable')
                    return b''
                if path.startswith('/view?'):
                    return fake.raw
                raise AssertionError(path)

            def json(self, method, path, payload=None):
                fake.calls.append((method, path, deepcopy(payload)))
                if path == '/queue':
                    pending = [[0, 'another-user-job']] if fake.busy else []
                    running = []
                    if fake.submitted and not fake.done and not fake.cancelled:
                        running = [[0, fake.job_id]]
                    return {'queue_running': running, 'queue_pending': pending}
                if path.startswith('/api/jobs/') and path.endswith('/cancel'):
                    is_owned_job = fake.submitted and path.endswith(fake.job_id + '/cancel')
                    if is_owned_job:
                        fake.cancelled = True
                    return {'cancelled': is_owned_job}
                if path.startswith('/object_info/'):
                    name = path.split('/')[-1]
                    fields = {}
                    for key, field, config_key in [('UNETLoader', 'unet_name', 'diffusion_model'),
                                                   ('CLIPLoader', 'clip_name', 'text_encoder'),
                                                   ('VAELoader', 'vae_name', 'vae'),
                                                   ('CheckpointLoaderSimple', 'ckpt_name', 'checkpoint')]:
                        if name == key:
                            choices = []
                            if not fake.missing_model:
                                for profile in TEST_PROFILES.values():
                                    if config_key in profile['models']:
                                        choices.append(profile['models'][config_key])
                            fields[field] = [choices]
                    if name == 'KSampler':
                        fields['sampler_name'] = [list(fake.samplers)]
                        fields['scheduler'] = [['simple', 'karras', 'normal']]
                    return {name: {'input': {'required': fields}}}
                if path == '/api/generate':
                    fake.ollama_unloaded = True
                    return {'done': True}
                if path == '/api/ps':
                    return {'models': []}
                if path == '/prompt':
                    fake.submitted = True
                    fake.workflow = payload['prompt']
                    fake.job_id = payload['prompt_id']
                    if fake.fail_submit:
                        raise TimeoutError('lost response')
                    return {'prompt_id': fake.job_id, 'node_errors': {}}
                if path.startswith('/history/'):
                    if fake.fail_history:
                        raise InterruptedError('cancelled')
                    fake.done = True
                    name = 'ComfyUI_temp_abcde_00001_.png'
                    kind = 'temp'
                    if fake.bad_filename:
                        name = '../private.png'
                    if fake.output_folder:
                        kind = 'output'
                    return {fake.job_id: {'status': {'completed': True, 'status_str': 'success'},
                                         'outputs': {'13': {'images': [{'filename': name, 'subfolder': '', 'type': kind}]}}}}
                if path == '/system_stats':
                    reserved = fake.memory_samples[0]
                    if len(fake.memory_samples) > 1:
                        fake.memory_samples.pop(0)
                    return {'devices': [{'type': 'cuda', 'torch_vram_total': reserved}]}
                raise AssertionError(path)

        return Client()


class ImageConfigurationTests(unittest.TestCase):
    def test_loopback_only_and_no_credentials_paths_or_redirect_destinations(self):
        self.assertEqual(local_endpoint('http://localhost:8189/'), ('127.0.0.1', 8189))
        self.assertEqual(local_endpoint('http://[::1]:8189'), ('::1', 8189))
        for value in ('https://example.com', 'http://192.168.1.2:8189', 'http://127.0.0.1.evil',
                      'http://user@localhost', 'http://localhost/path', 'http://localhost?x=1',
                      'http://localhost#x', 'http://localhost:99999', 'http://localhost:0',
                      'http://localhost\x00', ' http://localhost', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                local_endpoint(value)

    def test_config_requires_user_setup_and_rejects_unknown_or_excessive_settings(self):
        with TemporaryDirectory() as temp, patch('pathlib.Path.home', return_value=Path(temp)):
            with self.assertRaisesRegex(ValueError, 'not configured'):
                load_image_config()
            location = Path(temp) / '.oceanus/image-generation.json'
            location.parent.mkdir()
            location.write_text('{}')
            self.assertEqual(load_image_config(), DEFAULTS)
            for value in ({'workflow': {}}, {'timeout_seconds': True}, {'timeout_seconds': 0},
                          {'comfy_url': 'http://example.com'}, {'diffusion_model': '../model.safetensors'},
                          {'unload_ollama': 'yes'}, []):
                location.write_text(json.dumps(value))
                with self.subTest(value=value), self.assertRaises(ValueError):
                    load_image_config()
            location.write_text(' ' * 8193)
            with self.assertRaises(ValueError):
                load_image_config()

    def test_fixed_workflow_has_one_local_output_and_literal_prompts(self):
        text = 'A tree. "class_type": "CloudNode"'
        workflow = build_image_workflow(DEFAULTS, text, 'blur', 'landscape', 42)
        self.assertEqual(workflow['4']['inputs']['text'], text)
        self.assertEqual(workflow['5']['inputs']['text'], 'blur')
        self.assertEqual(workflow['11']['inputs']['steps'], 28)
        self.assertEqual(workflow['11']['inputs']['seed'], 42)
        self.assertEqual(workflow['7']['inputs']['width'], 1344)
        self.assertEqual(workflow['7']['inputs']['batch_size'], 1)
        self.assertEqual(workflow['2']['inputs']['type'], 'lumina2')
        # PreviewImage keeps ComfyUI from saving a second copy in its output folder
        class_types = [node['class_type'] for node in workflow.values()]
        self.assertEqual(class_types.count('PreviewImage'), 1)
        self.assertNotIn('SaveImage', class_types)

    def test_existing_configuration_keeps_z_image_defaults(self):
        legacy = dict(DEFAULTS)
        legacy.pop('profile')
        self.assertEqual(resolve_image_config(legacy), DEFAULTS)
        for name, profile in TEST_PROFILES.items():
            with self.subTest(profile=name):
                config = resolve_image_config(profile_config(name) | {'timeout_seconds': 1200})
                self.assertEqual(config['timeout_seconds'], 1200)
                for field, filename in profile['models'].items():
                    self.assertEqual(config[field], filename)
        bad_options = [
            {'profile': 'unknown'}, {'profile': []}, {'profile': 'illustrious-xl-v2', 'checkpoint': '../x.safetensors'},
            {'profile': 'illustrious-xl-v2', 'vae': 'ae.safetensors'},
            DEFAULTS | {'profile': 'flux2-klein-base-9b'},
            {'profile': 'flux2-klein-base-9b', 'checkpoint': 'x.safetensors'},
            {'profile': 'illustrious-xl-v2', 'steps': 10000},
            {'profile': 'janku-v7-77', 'checkpoint': 'Illustrious-XL-v2.0.safetensors'},
            {'profile': 'hassaku-v3-4', 'checkpoint': 'janku-v7-77.safetensors'},
            # A field that belongs to Z-Image
            profile_config('example-sdxl') | {'diffusion_model': 'z_image_bf16.safetensors'},
        ]
        for options in bad_options:
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve_image_config(options)

    def test_removed_profiles_are_rejected_before_building_workflows(self):
        # Only Z-Image is built in. Other profiles exist only in the user's own file.
        self.assertEqual(set(image_profiles({})), {'z-image-base'})
        removed_profiles = (
            'flux2-klein-base-9b', 'illustrious-xl-v2', 'janku-v7-77', 'hassaku-v3-4', 'example-sdxl',
        )
        for name in removed_profiles:
            with self.subTest(profile=name):
                with self.assertRaisesRegex(ValueError, 'Unknown image profile'):
                    resolve_image_config({'profile': name})
                with self.assertRaisesRegex(ValueError, 'Unknown image profile'):
                    build_image_workflow({'profile': name}, 'A tree', '', 'square', 42)

    def test_invalid_prompt_sizes_and_seed_are_rejected(self):
        for prompt, negative, size, seed in [('', '', 'square', 1), ('x' * 4001, '', 'square', 1),
                                            ('x\x00', '', 'square', 1), ('x', '\x00', 'square', 1),
                                            ('x', '', 'huge', 1), ('x', '', 'square', True),
                                            ('x', '', 'square', -1), ('x', '', 'square', 2**53)]:
            with self.subTest(size=size, seed=seed), self.assertRaises(ValueError):
                validate_image_request(prompt, negative, size, seed)


class ImageRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.enterContext(patch('pathlib.Path.home', return_value=self.home))
        self.fake = FakeComfy()

        def client(*args, **kwargs):
            return self.fake.client(*args, **kwargs)

        self.enterContext(patch('agent_core.local_image_runtime.LocalImageClient', side_effect=client))

    def generate(self, **kwargs):
        return generate_local_image(DEFAULTS, 'A tree', '', 'square', 42,
                                    active_model='ollama_chat/qwen:test', **kwargs)

    def test_complete_job_unloads_active_model_then_releases_image_memory_and_embeds_provenance(self):
        png, metadata = self.generate()
        paths = [call[1] for call in self.fake.calls]
        self.assertLess(paths.index('/api/generate'), paths.index('/prompt'))
        self.assertLess(paths.index('/prompt'), paths.index('/free'))
        self.assertLess(paths.index('/free'), paths.index('/system_stats'))
        unload = next(call[2] for call in self.fake.calls if call[1] == '/api/generate')
        self.assertEqual(unload, {'model': 'qwen:test', 'keep_alive': 0, 'stream': False})
        self.assertTrue(metadata['ollama_unloaded'])
        self.assertTrue(metadata['comfy_memory_released'])
        self.assertEqual(metadata['image_sha256'], hashlib.sha256(png).hexdigest())
        with Image.open(BytesIO(png)) as image:
            saved = json.loads(image.info['Oceanus'])
            self.assertEqual(saved['prompt'], 'A tree')
            self.assertEqual(saved['seed'], 42)
            self.assertEqual(saved['model_family'], 'Z-Image Base')

    def test_all_profiles_record_their_own_models_and_sampling_settings(self):
        for name, profile in TEST_PROFILES.items():
            self.fake = FakeComfy()
            progress = []
            with self.subTest(profile=name):
                png, metadata = generate_local_image(profile_config(name), 'A tree', '', 'square', 42,
                                                     active_model='ollama_chat/qwen:test', on_progress=progress.append)
                self.assertEqual(metadata['profile'], name)
                self.assertEqual(metadata['model_family'], profile['name'])
                for field, value in profile['sampling'].items():
                    self.assertEqual(metadata[field], value)
                for field, value in profile['models'].items():
                    self.assertEqual(metadata[field], value)
                with Image.open(BytesIO(png)) as image:
                    self.assertEqual(json.loads(image.info['Oceanus'])['profile'], name)
                self.assertIn('Generating an image locally with ' + profile['name'] + '.', progress)
                self.assertTrue(self.fake.ollama_unloaded)
                self.assertIn('/free', [call[1] for call in self.fake.calls])

    def test_all_profiles_fail_before_unloading_when_models_are_missing(self):
        for name in TEST_PROFILES:
            self.fake = FakeComfy()
            self.fake.missing_model = True
            with self.subTest(profile=name), self.assertRaisesRegex(ValueError, 'Install the configured'):
                generate_local_image(profile_config(name), 'A tree', '', 'square', 42, active_model='ollama_chat/qwen:test')
            self.assertFalse(self.fake.submitted)
            self.assertFalse(self.fake.ollama_unloaded)

    def test_supported_profiles_cleanup_after_cancellation(self):
        for name in TEST_PROFILES:
            self.fake = FakeComfy()
            self.fake.fail_history = True
            with self.subTest(profile=name), self.assertRaises(InterruptedError):
                generate_local_image(profile_config(name), 'A tree', '', 'square', 42)
            self.assertTrue(self.fake.cancelled)
            self.assertIn('/free', [call[1] for call in self.fake.calls])

    def test_busy_or_unconfigured_backend_never_unloads_qwen_or_submits(self):
        for attribute in ('busy', 'missing_model'):
            setattr(self.fake, attribute, True)
            with self.subTest(attribute=attribute), self.assertRaises((OSError, ValueError)):
                self.generate()
            self.assertFalse(self.fake.ollama_unloaded)
            self.assertFalse(self.fake.submitted)
            setattr(self.fake, attribute, False)

    def test_cancellation_and_lost_submission_response_cancel_only_owned_id(self):
        for attribute, exception in [('fail_history', InterruptedError), ('fail_submit', TimeoutError)]:
            setattr(self.fake, attribute, True)
            with self.subTest(attribute=attribute), self.assertRaises(exception):
                self.generate()
            self.assertTrue(self.fake.cancelled)
            self.assertIn('/free', [call[1] for call in self.fake.calls])
            self.assertNotIn('/interrupt', [call[1] for call in self.fake.calls])
            cancelled = [call[1] for call in self.fake.calls if call[1].endswith('/cancel')]
            self.assertTrue(cancelled[-1].endswith(self.fake.job_id + '/cancel'))
            self.fake = FakeComfy()

    def test_cleanup_failure_has_distinct_terminal_error(self):
        self.fake.fail_cleanup = True
        with self.assertRaisesRegex(ImageCleanupError, 'No workspace image was published'):
            self.generate()

    def test_cleanup_waits_for_memory_release_and_runs_after_display_failure(self):
        self.fake.memory_samples = [1024 * 1024 * 1024, 0]
        with patch('agent_core.local_image_runtime.time.sleep'):
            self.generate()
        self.assertEqual([call[1] for call in self.fake.calls].count('/system_stats'), 2)
        self.fake = FakeComfy()

        def broken_display(message):
            if message.startswith('Releasing'):
                raise RuntimeError('Display closed')

        with self.assertRaisesRegex(RuntimeError, 'Display closed'):
            self.generate(on_progress=broken_display)
        self.assertIn('/free', [call[1] for call in self.fake.calls])

    def test_cleanup_timeout_is_terminal(self):
        with patch('agent_core.local_image_runtime.cleanup_job', side_effect=TimeoutError('deadline')):
            with self.assertRaises(ImageCleanupError):
                self.generate()

    def test_invalid_output_paths_dimensions_and_bytes_never_succeed(self):
        self.fake.bad_filename = True
        with self.assertRaisesRegex(ValueError, 'image location'):
            self.generate()
        self.fake.bad_filename = False
        # Only ComfyUI's temp folder is accepted, not its output folder
        self.fake.output_folder = True
        with self.assertRaisesRegex(ValueError, 'image location'):
            self.generate()
        self.fake.output_folder = False
        view = [call[1] for call in self.fake.calls if call[1].startswith('/view?')]
        self.assertEqual(view, [])
        for raw in (b'not an image', png_bytes((8, 8))):
            self.fake.raw = raw
            self.fake.submitted = False
            with self.assertRaises(ValueError):
                self.generate()

    def test_unknown_sampler_fails_before_unloading(self):
        self.fake.samplers = ('euler',)
        with self.assertRaisesRegex(ValueError, 'no sampler_name called res_multistep'):
            self.generate()
        self.assertFalse(self.fake.submitted)
        self.assertFalse(self.fake.ollama_unloaded)

    def test_picture_is_fetched_from_the_temp_folder(self):
        self.generate()
        view = [call[1] for call in self.fake.calls if call[1].startswith('/view?')]
        self.assertEqual(view, ['/view?filename=ComfyUI_temp_abcde_00001_.png&subfolder=&type=temp'])

    def test_unload_can_be_disabled_and_cleanup_skips_foreign_jobs(self):
        config = DEFAULTS | {'unload_ollama': False}
        _, metadata = generate_local_image(config, 'A tree', '', 'square', 1)
        self.assertFalse(metadata['ollama_unloaded'])
        self.assertFalse(self.fake.ollama_unloaded)
        self.fake.calls.clear()
        self.fake.busy = True
        with self.assertRaisesRegex(OSError, 'Another ComfyUI job'):
            cleanup_job(config['comfy_url'], self.fake.job_id)
        self.assertNotIn('/free', [call[1] for call in self.fake.calls])

    def test_lock_prevents_overlapping_oceanus_jobs(self):
        with image_job_lock(DEFAULTS['comfy_url']):
            with self.assertRaisesRegex(OSError, 'Another Oceanus image job'):
                with image_job_lock(DEFAULTS['comfy_url']):
                    self.fail('Overlapping lock acquired')
        with image_job_lock(DEFAULTS['comfy_url']):
            pass


class ImagePublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.enterContext(patch('agent_core.tools.image_generation.load_image_config', return_value=DEFAULTS))
        self.render = self.enterContext(patch('agent_core.tools.image_generation.generate_local_image',
                                             return_value=(png_bytes(), {'seed': 42})))

    def generate(self, path='picture.png', **kwargs):
        return generate_image('A tree', '', path, 'square', 42, workspace_root=self.root, **kwargs)

    def test_complete_publication_and_no_overwrite(self):
        result = json.loads(self.generate())
        self.assertEqual(result['path'], str(self.root / 'picture.png'))
        self.assertEqual(result['source_path'], 'inline:image-generation-prompt')
        self.assertEqual(result['media_type'], 'image/png')
        before = (self.root / 'picture.png').read_bytes()
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual((self.root / 'picture.png').read_bytes(), before)
        self.assertEqual(self.render.call_count, 1)

    def test_denied_write_and_missing_parent_do_not_generate(self):
        with self.assertRaises(PermissionError):
            self.generate(require_write_approval=True)
        with self.assertRaises(FileNotFoundError):
            self.generate('missing/picture.png')
        with self.assertRaises(ValueError):
            self.generate('picture.svg')
        self.render.assert_not_called()

    def test_external_and_sensitive_destinations_require_approval_before_generation(self):
        with TemporaryDirectory() as external:
            with self.assertRaises(PermissionError):
                self.generate(str(Path(external) / 'picture.png'))
        (self.root / '.ssh').mkdir()
        with self.assertRaises(PermissionError):
            self.generate('.ssh/picture.png')
        self.render.assert_not_called()

    def test_disallowed_tool_and_model_runtime_override_do_not_generate(self):
        args = {'prompt': 'A tree', 'negative_prompt': '', 'path': 'picture.png', 'size': 'square', 'seed': 42}
        cases = [(args, set()), (args | {'active_model': 'ollama_chat/other'}, {'generate_image'}),
                 (args | {'profile': 'illustrious-xl-v2'}, {'generate_image'})]
        for arguments, allowed in cases:
            history = []
            with self.subTest(arguments=arguments), chdir(self.root), patch('agent_core.loop.call_model', side_effect=[
                request('generate_image', arguments=json.dumps(arguments)), final_reply(),
            ]):
                run_agent('Make an illustration', conversation_history=history, allowed_tools=allowed)
            self.assertEqual(json.loads(history[-2]['content'])['status'], 'error')
        self.render.assert_not_called()

    def test_cancellation_after_render_and_destination_race_do_not_publish(self):
        stopped = False

        def render(*args, **kwargs):
            nonlocal stopped
            stopped = True
            return png_bytes(), {}

        self.render.side_effect = render
        with self.assertRaises(InterruptedError):
            self.generate(should_cancel=lambda: stopped)
        self.assertFalse((self.root / 'picture.png').exists())

        def collide(*args, **kwargs):
            (self.root / 'picture.png').write_text('other work')
            return png_bytes(), {}

        self.render.side_effect = collide
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual((self.root / 'picture.png').read_text(), 'other work')

    def test_loop_schema_and_runtime_options(self):
        args = {'prompt': 'A tree', 'negative_prompt': '', 'path': 'picture.png', 'size': 'square', 'seed': 42}
        history = []
        with chdir(self.root), patch('agent_core.loop.call_model', side_effect=[
            request('generate_image', arguments=json.dumps(args)), final_reply(),
        ]):
            run_agent('Make an illustration', model='ollama_chat/qwen:test', conversation_history=history)
        self.assertEqual(self.render.call_args.kwargs['active_model'], 'ollama_chat/qwen:test')
        self.assertEqual(json.loads(history[-2]['content'])['status'], 'success')
        schema = get_tool_schemas({'generate_image'})[0]['function']
        self.assertTrue(schema['strict'])
        self.assertEqual(set(schema['parameters']['required']), set(args))
        self.assertFalse(schema['parameters']['additionalProperties'])

    def test_cleanup_failure_stops_model_reload_and_skips_remaining_batch(self):
        self.render.side_effect = ImageCleanupError('cleanup failed')
        args = {'prompt': 'A tree', 'negative_prompt': '', 'path': 'picture.png', 'size': 'square', 'seed': 42}
        history = []
        with chdir(self.root), patch('agent_core.loop.call_model', return_value=request(
            'generate_image', 'generate_image', arguments=json.dumps(args),
        )) as model:
            answer = run_agent('Make images', conversation_history=history)
        self.assertIn('Stopped: cleanup failed', answer)
        model.assert_called_once()
        self.render.assert_called_once()
        results = [json.loads(message['content']) for message in history if message['role'] == 'tool']
        self.assertEqual([result['status'] for result in results], ['error', 'skipped'])
        self.assertFalse((self.root / 'picture.png').exists())


class LocalHTTPTests(unittest.TestCase):
    def setUp(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/redirect':
                    self.send_response(302)
                    self.send_header('Location', 'https://example.com/')
                    self.end_headers()
                elif self.path == '/large':
                    self.send_response(200)
                    self.send_header('Content-Length', '1000')
                    self.end_headers()
                else:
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def test_local_calls_ignore_proxy_environment_and_refuse_redirects(self):
        with patch.dict(os.environ, {'HTTP_PROXY': 'http://invalid:1', 'ALL_PROXY': 'http://invalid:1'}):
            client = LocalImageClient(self.url, time.monotonic() + 5)
            self.assertEqual(client.json('GET', '/ok'), {'ok': True})
            with self.assertRaisesRegex(OSError, 'HTTP 302'):
                client.request('GET', '/redirect')
            with self.assertRaisesRegex(ValueError, 'size limit'):
                client.request('GET', '/large', max_bytes=10)

    def test_deadline_and_cancellation_prevent_network(self):
        with patch('http.client.HTTPConnection') as connection:
            with self.assertRaises(TimeoutError):
                LocalImageClient(self.url, time.monotonic() - 1).request('GET', '/ok')
            with self.assertRaises(InterruptedError):
                LocalImageClient(self.url, time.monotonic() + 10, lambda: True).request('GET', '/ok')
        connection.assert_not_called()


if __name__ == '__main__':
    unittest.main()
