""" Delete one saved conversation and the pasted images only it used """
import os
from pathlib import Path
import re


# Conversation files are named session-<id>.json, such as session-3f2a....json
SESSION_NAME = r"session-[A-Za-z0-9_-]{1,100}\.json"
# Pasted images are saved as image-<letters>.png, .jpeg or .webp in the attachments folder
ATTACHMENT_ID = rb"image-[a-z0-9_]+\.(?:png|jpeg|webp)"


def check_session_file(path: Path, directory: Path) -> None:
    """ Refuse anything that isn't a conversation file directly inside the folder """
    if re.fullmatch(SESSION_NAME, path.name) is None:
        raise ValueError(f"{path.name} isn't an Oceanus conversation file.")
    if path.parent.resolve() != directory.resolve():
        raise ValueError("Only conversations in the Oceanus conversation folder can be deleted.")
    # A symbolic link could point somewhere else, so it's never followed or deleted
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name} isn't a regular file.")


def attachment_ids_in(data: bytes) -> set[str]:
    """ Find the pasted-image names that a saved conversation mentions """
    names = set()
    for match in re.finditer(ATTACHMENT_ID, data):
        names.add(match.group().decode())
    return names


def unused_attachments(deleted_path: Path, directory: Path) -> list[Path]:
    """ Return the images the deleted conversation used that no other conversation mentions """
    attachment_folder = directory / "attachments"
    candidates = set()
    for name in attachment_ids_in(deleted_path.read_bytes()):
        image = attachment_folder / name
        if image.is_file() and not image.is_symlink():
            candidates.add(name)
    if not candidates:
        return []

    # A copied conversation can use the same image, so every other file is checked.
    # Searching the raw text is enough, because any conversation that uses an image contains its name.
    for other in directory.glob("*.json"):
        if other == deleted_path or other.is_symlink() or not other.is_file():
            continue
        try:
            candidates -= attachment_ids_in(other.read_bytes())
        except OSError:
            # An unreadable file might use the images, so keep them all
            return []
        if not candidates:
            return []

    unused = []
    for name in sorted(candidates):
        unused.append(attachment_folder / name)
    return unused


def delete_session(path: Path, directory: Path) -> int:
    """ Delete one conversation file and return how many images were removed with it """
    check_session_file(path, directory)
    images = unused_attachments(path, directory)
    os.unlink(path)
    removed = 0
    for image in images:
        try:
            os.unlink(image)
            removed += 1
        except FileNotFoundError:
            continue
    return removed
