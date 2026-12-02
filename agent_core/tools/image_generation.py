""" Publish one locally generated image through the existing write permissions """
import hashlib
import json
from pathlib import Path

from agent_core.image_prompt_writer import write_image_prompt
from agent_core.local_image_config import load_image_config, validate_image_request
from agent_core.local_image_runtime import generate_local_image
from agent_core.tools.reports import _export_report


def generate_image(prompt: str, negative_prompt: str, path: str, size: str, seed: int, *,
                   workspace_root: Path, active_model='', on_file_approval=None,
                   on_sensitive_approval=None, should_cancel=None, on_progress=None,
                   require_write_approval=False, user_request='', image_profile=''):
    """ Make an image from the chat model's prompt """
    validate_image_request(prompt, negative_prompt, size, seed)
    config = load_image_config(image_profile)
    return publish_image(
        config, prompt, negative_prompt, user_request, path, size, seed,
        workspace_root=workspace_root, active_model=active_model, on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval, should_cancel=should_cancel,
        on_progress=on_progress, require_write_approval=require_write_approval,
    )


def generate_image_for_user(user_request: str, path: str, size: str, seed: int, *,
                            workspace_root: Path, active_model='', on_file_approval=None,
                            on_sensitive_approval=None, should_cancel=None, on_progress=None,
                            require_write_approval=False, image_profile=''):
    """ Make an image straight from the user's words, without the chat model """
    # The /image command uses this. Only the prompt-writing model reads the request.
    if not user_request.strip():
        raise ValueError('Describe the picture after /image.')
    config = load_image_config(image_profile)
    if not config['prompt_model']:
        raise ValueError(
            '/image needs a prompt-writing model. Add "prompt_model" to ~/.oceanus/image-generation.json, '
            'set to the name of an Ollama model you have pulled.'
        )
    return publish_image(
        config, '', '', user_request, path, size, seed,
        workspace_root=workspace_root, active_model=active_model, on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval, should_cancel=should_cancel,
        on_progress=on_progress, require_write_approval=require_write_approval,
    )


def publish_image(config, prompt, negative_prompt, user_request, path, size, seed, *,
                  workspace_root, active_model, on_file_approval, on_sensitive_approval,
                  should_cancel, on_progress, require_write_approval):
    """ Check the destination, make the image and save it as a new PNG """
    source = json.dumps(
        {'prompt': prompt, 'negative_prompt': negative_prompt, 'user_request': user_request},
        ensure_ascii=False,
    )

    def prompt_snapshot(unused_path, **unused_options):
        return {'path': 'inline:image-generation-prompt', 'content': source,
                'sha256': hashlib.sha256(source.encode()).hexdigest()}

    def build(unused_source):
        final_prompt = prompt
        final_negative_prompt = negative_prompt
        prompt_details = None
        if config['prompt_model']:
            # The writer model turns the user's words and the chat model's notes into the final prompt
            final_prompt, final_negative_prompt = write_image_prompt(
                config, user_request, prompt, negative_prompt, size, seed,
                active_model=active_model, should_cancel=should_cancel, on_progress=on_progress,
            )
            # Keep what the chat model asked for next to what the writer wrote.
            # Both are empty when the user used /image.
            prompt_details = {
                'prompt_model': config['prompt_model'],
                'chat_model_prompt': prompt,
                'chat_model_negative_prompt': negative_prompt,
            }
        return generate_local_image(
            config, final_prompt, final_negative_prompt, size, seed, active_model=active_model,
            should_cancel=should_cancel, on_progress=on_progress, prompt_details=prompt_details,
        )

    # Destination approval and collision checks happen before any generation request
    return _export_report(
        'inline:image-generation-prompt', path, extension='.png', media_type='image/png',
        source_limit=64000, build=build, read_snapshot=prompt_snapshot,
        workspace_root=workspace_root, on_file_approval=on_file_approval,
        on_sensitive_approval=on_sensitive_approval, should_cancel=should_cancel,
        require_write_approval=require_write_approval,
    )
