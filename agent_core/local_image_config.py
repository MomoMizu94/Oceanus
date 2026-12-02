""" User-owned configuration and fixed local image workflows """
import json
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit


MAX_PROMPT_CHARS = 4000
SIZES = {'square': (1024, 1024), 'landscape': (1344, 768), 'portrait': (768, 1344)}
SERVICE_DEFAULTS = {
    'comfy_url': 'http://127.0.0.1:8189',
    'timeout_seconds': 600,
    'unload_ollama': True,
    # An Ollama model that writes the final image prompt, such as owner/model:tag.
    # Empty means the chat model's prompt goes to ComfyUI as it is.
    'prompt_model': '',
    # The user's own profiles. Model names live only in the user's file, never in this code.
    'profiles': {},
}
# Ollama model names look like name, owner/name or owner/name:tag
OLLAMA_MODEL_NAME = r'[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?(:[A-Za-z0-9][A-Za-z0-9._-]*)?'
DEFAULT_PROFILE = 'z-image-base'
# A graph is one ComfyUI workflow shape, with its model files and default settings.
# None means the user must name the file in their profile.
GRAPHS = {
    'z-image': {
        'models': {
            'diffusion_model': 'z_image_bf16.safetensors',
            'text_encoder': 'qwen_3_4b.safetensors',
            'vae': 'ae.safetensors',
        },
        'sampling': {'steps': 28, 'cfg': 4.0, 'sampler': 'res_multistep', 'scheduler': 'simple', 'shift': 3.0},
    },
    # SDXL models come as one checkpoint file that holds the model, text encoders and VAE
    'sdxl': {
        'models': {'checkpoint': None},
        'sampling': {'steps': 30, 'cfg': 5.0, 'sampler': 'euler_ancestral', 'scheduler': 'karras'},
    },
}
# Z-Image is a public base model, so it is the one profile built into the code.
# prompt_style tells the prompt-writing model whether to write sentences or comma-separated tags.
BUILT_IN_PROFILES = {
    'z-image-base': {'name': 'Z-Image Base', 'label': 'Z-Image', 'graph': 'z-image', 'prompt_style': 'sentences'},
}
MAX_USER_PROFILES = 20
PROFILE_ID = r'[a-z0-9][a-z0-9_-]{0,39}'
SAFETENSORS_NAME = r'[A-Za-z0-9_-][A-Za-z0-9_.-]*\.safetensors'
# ComfyUI sampler and scheduler names, such as euler_ancestral. Preflight checks that ComfyUI has them.
SAMPLING_NAME = r'[a-z0-9_]{1,40}'
DEFAULTS = SERVICE_DEFAULTS | {'profile': DEFAULT_PROFILE} | GRAPHS['z-image']['models']


def check_model_filename(value):
    """ Refuse model filenames that are paths or URLs """
    if (not isinstance(value, str) or len(value) > 200
            or re.fullmatch(SAFETENSORS_NAME, value) is None or '..' in value):
        raise ValueError('Configure local .safetensors basenames, not paths or URLs.')


def check_number(name, value, low, high, *, whole):
    """ Refuse a sampling number that has the wrong type or is out of range """
    # bool is a kind of int in Python, so true and false are refused on purpose
    allowed_types = (int,) if whole else (int, float)
    if type(value) is bool or not isinstance(value, allowed_types) or not low <= value <= high:
        kind = 'a whole number' if whole else 'a number'
        raise ValueError(f'Image profile {name} must be {kind} from {low} to {high}.')


def build_user_profile(profile_id, entry):
    """ Check one profile from the user's file and fill in its defaults """
    if not isinstance(profile_id, str) or re.fullmatch(PROFILE_ID, profile_id) is None:
        raise ValueError('Image profile names use lowercase letters, digits, - and _, up to 40 characters.')
    if profile_id in BUILT_IN_PROFILES:
        raise ValueError(f'{profile_id} is built in. Give your profile another name.')
    if not isinstance(entry, dict):
        raise ValueError(f'Image profile {profile_id} must be an object.')
    graph_name = entry.get('graph')
    if graph_name not in GRAPHS:
        raise ValueError(f'Image profile {profile_id} needs "graph": one of ' + ', '.join(GRAPHS) + '.')
    graph = GRAPHS[graph_name]
    allowed_keys = {'graph', 'label', 'prompt_style'} | set(graph['models']) | set(graph['sampling'])
    unknown_keys = set(entry) - allowed_keys
    if unknown_keys:
        raise ValueError(f'Image profile {profile_id} has unknown options: ' + ', '.join(sorted(unknown_keys)) + '.')

    label = entry.get('label', profile_id)
    if (not isinstance(label, str) or not 1 <= len(label) <= 24
            or any(ord(character) < 32 for character in label)):
        raise ValueError(f'Image profile {profile_id} needs a label of 1 to 24 characters.')
    prompt_style = entry.get('prompt_style', 'sentences')
    if prompt_style not in ('sentences', 'tags'):
        raise ValueError(f'Image profile {profile_id} prompt_style must be "sentences" or "tags".')

    models = {}
    for field, default in graph['models'].items():
        value = entry.get(field, default)
        if value is None:
            raise ValueError(f'Image profile {profile_id} needs "{field}": a .safetensors filename.')
        check_model_filename(value)
        models[field] = value

    sampling = graph['sampling'] | {key: entry[key] for key in graph['sampling'] if key in entry}
    check_number('steps', sampling['steps'], 1, 150, whole=True)
    check_number('cfg', sampling['cfg'], 0, 30, whole=False)
    if 'shift' in sampling:
        check_number('shift', sampling['shift'], 0, 20, whole=False)
    for key in ('sampler', 'scheduler'):
        if not isinstance(sampling[key], str) or re.fullmatch(SAMPLING_NAME, sampling[key]) is None:
            raise ValueError(f'Image profile {profile_id} {key} must be a ComfyUI name, such as euler_ancestral.')
    return {
        'name': label, 'label': label, 'graph': graph_name, 'prompt_style': prompt_style,
        'models': models, 'sampling': sampling,
    }


def image_profiles(options):
    """ Return the built-in profile and the user's own profiles, all checked """
    profiles = {}
    for profile_id, built_in in BUILT_IN_PROFILES.items():
        graph = GRAPHS[built_in['graph']]
        profiles[profile_id] = built_in | {'models': dict(graph['models']), 'sampling': dict(graph['sampling'])}
    user_profiles = options.get('profiles', {}) if isinstance(options, dict) else {}
    if not isinstance(user_profiles, dict):
        raise ValueError('"profiles" must be an object that maps profile names to settings.')
    if len(user_profiles) > MAX_USER_PROFILES:
        raise ValueError(f'Configure at most {MAX_USER_PROFILES} image profiles.')
    for profile_id, entry in user_profiles.items():
        profiles[profile_id] = build_user_profile(profile_id, entry)
    return profiles


def get_image_profile(config, name=None):
    """ Return one checked profile from the configuration """
    # Without a name, this returns the configuration's selected profile
    if name is None:
        name = config.get('profile', DEFAULT_PROFILE)
    profiles = image_profiles(config)
    if not isinstance(name, str) or name not in profiles:
        raise ValueError('Unknown image profile. Choose ' + ', '.join(profiles) + '.')
    return profiles[name]


def local_endpoint(value):
    if not isinstance(value, str) or any(character.isspace() or ord(character) < 32 for character in value):
        raise ValueError('Image services require a local HTTP address.')
    parts = urlsplit(value)
    if (parts.scheme != 'http' or parts.hostname not in ('localhost', '127.0.0.1', '::1')
            or parts.username is not None or parts.password is not None
            or parts.path not in ('', '/') or parts.query or parts.fragment):
        raise ValueError('Image services must use a loopback HTTP address without credentials or a path.')
    port = parts.port if parts.port is not None else 80
    if not 1 <= port <= 65535:
        raise ValueError('Invalid local service port.')
    host = '127.0.0.1' if parts.hostname == 'localhost' else parts.hostname
    return host, port


def load_image_config(profile=''):
    """ Read the user's image configuration, optionally with another profile selected """
    # profile comes from the image switcher in the terminal app. Empty keeps the file's profile.
    location = Path.home() / '.oceanus/image-generation.json'
    try:
        descriptor = os.open(location, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except FileNotFoundError:
        raise ValueError('Local image generation is not configured. Set up ~/.oceanus/image-generation.json using docs/local-image-generation.md.') from None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError('Image configuration must be a regular file.')
        with os.fdopen(descriptor, 'rb', closefd=False) as source:
            raw = source.read(8193)
    finally:
        os.close(descriptor)
    if len(raw) > 8192:
        raise ValueError('Image configuration exceeds 8 KiB.')
    try:
        options = json.loads(raw)
    except ValueError as error:
        # Name the file, because the JSON error alone doesn't say which file is broken.
        # This also covers bytes that aren't valid UTF-8.
        raise ValueError(
            f'~/.oceanus/image-generation.json is not valid JSON: {error}. '
            'It must hold exactly one {...} object.'
        ) from None
    if profile:
        if not isinstance(options, dict):
            raise ValueError('Image configuration must be an object.')
        options = with_image_profile(options, profile)
    return resolve_image_config(options)


def resolve_image_config(options):
    if not isinstance(options, dict):
        raise ValueError('Image configuration must be an object.')
    profile_name = options.get('profile', DEFAULT_PROFILE)
    profile = get_image_profile(options, profile_name)
    # Model filenames at the top level still work, for configurations written before "profiles"
    defaults = SERVICE_DEFAULTS | {'profile': profile_name} | profile['models']
    if set(options) - set(defaults):
        raise ValueError('Unknown or incompatible image configuration options. Remove fields from the previous profile.')
    config = defaults | options
    local_endpoint(config['comfy_url'])
    for field in profile['models']:
        check_model_filename(config[field])
    if type(config['timeout_seconds']) is not int or not 30 <= config['timeout_seconds'] <= 1800:
        raise ValueError('Image timeout must be an integer from 30 to 1800 seconds.')
    if type(config['unload_ollama']) is not bool:
        raise ValueError('unload_ollama must be true or false.')
    prompt_model = config['prompt_model']
    if not isinstance(prompt_model, str) or len(prompt_model) > 200:
        raise ValueError('prompt_model must be an Ollama model name or empty.')
    if prompt_model and re.fullmatch(OLLAMA_MODEL_NAME, prompt_model) is None:
        raise ValueError('prompt_model must be an Ollama model name, such as owner/model:tag.')
    return config


def validate_image_request(prompt, negative_prompt, size, seed):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError('Image prompt must contain 1..4000 characters.')
    if any(ord(character) < 32 and character not in '\n\t' for character in prompt):
        raise ValueError('Image prompt contains unsupported control characters.')
    if not isinstance(negative_prompt, str) or len(negative_prompt) > MAX_PROMPT_CHARS:
        raise ValueError('Negative prompt must be text of at most 4000 characters.')
    if any(ord(character) < 32 and character not in '\n\t' for character in negative_prompt):
        raise ValueError('Negative prompt contains unsupported control characters.')
    if not isinstance(size, str) or size not in SIZES:
        raise ValueError('Choose square, landscape, or portrait.')
    if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
        raise ValueError('Image seed must be an integer from 0 to 9007199254740991.')


def with_image_profile(options, profile_name):
    """ Return the configuration with another image profile selected """
    # Model filenames from the old profile would be rejected, so only shared settings are kept.
    # Filenames that belong to the new profile stay.
    profile = get_image_profile(options, profile_name)
    kept_keys = set(SERVICE_DEFAULTS) | set(profile['models'])
    switched = {}
    for key, value in options.items():
        if key in kept_keys:
            switched[key] = value
    switched['profile'] = profile_name
    return switched


def build_image_workflow(config, prompt, negative_prompt, size, seed):
    validate_image_request(prompt, negative_prompt, size, seed)
    config = resolve_image_config(config)
    profile = get_image_profile(config)
    settings = profile['sampling']
    width, height = SIZES[size]
    if profile['graph'] == 'sdxl':
        return build_sdxl_workflow(config, settings, prompt, negative_prompt, width, height, seed)
    return {
        '1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': config['diffusion_model'], 'weight_dtype': 'default'}},
        '2': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': config['text_encoder'], 'type': 'lumina2', 'device': 'default'}},
        '3': {'class_type': 'VAELoader', 'inputs': {'vae_name': config['vae']}},
        '4': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['2', 0], 'text': prompt}},
        '5': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['2', 0], 'text': negative_prompt}},
        '6': {'class_type': 'ModelSamplingAuraFlow', 'inputs': {'model': ['1', 0], 'shift': settings['shift']}},
        '7': {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': width, 'height': height, 'batch_size': 1}},
        '11': {'class_type': 'KSampler', 'inputs': {
            'model': ['6', 0], 'positive': ['4', 0], 'negative': ['5', 0],
            'latent_image': ['7', 0], 'seed': seed, 'steps': settings['steps'], 'cfg': settings['cfg'],
            'sampler_name': settings['sampler'], 'scheduler': settings['scheduler'], 'denoise': 1.0,
        }},
        '12': {'class_type': 'VAEDecode', 'inputs': {'samples': ['11', 0], 'vae': ['3', 0]}},
        # PreviewImage writes to ComfyUI's temp folder, which ComfyUI empties when it starts.
        # SaveImage would keep a second copy, with the workflow inside, in ComfyUI's output folder.
        '13': {'class_type': 'PreviewImage', 'inputs': {'images': ['12', 0]}},
    }


def build_sdxl_workflow(config, settings, prompt, negative_prompt, width, height, seed):
    """ Build the ComfyUI workflow for a single-file SDXL checkpoint """
    # CheckpointLoaderSimple has three outputs: 0 is the model, 1 the text encoder and 2 the VAE
    return {
        '1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': config['checkpoint']}},
        '4': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['1', 1], 'text': prompt}},
        '5': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['1', 1], 'text': negative_prompt}},
        '7': {'class_type': 'EmptyLatentImage', 'inputs': {'width': width, 'height': height, 'batch_size': 1}},
        '11': {'class_type': 'KSampler', 'inputs': {
            'model': ['1', 0], 'positive': ['4', 0], 'negative': ['5', 0],
            'latent_image': ['7', 0], 'seed': seed, 'steps': settings['steps'], 'cfg': settings['cfg'],
            'sampler_name': settings['sampler'], 'scheduler': settings['scheduler'], 'denoise': 1.0,
        }},
        '12': {'class_type': 'VAEDecode', 'inputs': {'samples': ['11', 0], 'vae': ['1', 2]}},
        # PreviewImage writes to ComfyUI's temp folder, which ComfyUI empties when it starts.
        # SaveImage would keep a second copy, with the workflow inside, in ComfyUI's output folder.
        '13': {'class_type': 'PreviewImage', 'inputs': {'images': ['12', 0]}},
    }
