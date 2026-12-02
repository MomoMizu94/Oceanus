""" Choose the image model for the next task """
from textual.widgets import Select

from agent_core.local_image_config import DEFAULT_PROFILE, image_profiles, load_image_config


def configured_profiles() -> tuple[dict, str]:
    """ Return the profiles in the user's image configuration and the selected one """
    # A missing or broken file shouldn't stop the app from starting.
    # The picker then offers only the built-in profile.
    # The image tools show the real error when the user asks for a picture.
    try:
        config = load_image_config()
    except (OSError, ValueError):
        return image_profiles({}), DEFAULT_PROFILE
    return image_profiles(config), config["profile"]


class ImageProfileSelector(Select):
    def __init__(self, **kwargs):
        profiles, starting_profile = configured_profiles()
        options = []
        for name, profile in profiles.items():
            options.append((f"Image: {profile['label']}", name))
        super().__init__(options, value=starting_profile, allow_blank=False, **kwargs)
        self.task_busy = False
        self.locked_profile = starting_profile
        self.tooltip = "Image model for generated pictures. Profiles come from ~/.oceanus/image-generation.json."

    @property
    def image_profile(self) -> str:
        if self.task_busy:
            return self.locked_profile
        return str(self.value)

    def set_task_busy(self, busy: bool) -> None:
        # A running task keeps the profile it started with
        if busy:
            self.locked_profile = self.image_profile
        self.task_busy = busy
        self.disabled = busy
        if not busy:
            self.value = self.locked_profile

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select is self and self.task_busy:
            self.value = self.locked_profile
