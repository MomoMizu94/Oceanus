""" Discover local skills and load explicitly requested instructions """
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import tomllib

import yaml

import agents.coding
from agent_core.instructions import _read_instruction_text


MAX_SKILL_ENTRIES = 512
MAX_ACTIVE_SKILLS = 8
MAX_SKILL_PROMPT_BYTES = 192 * 1024
# The folder with the skills that ship with Oceanus.
# If the user installs a skill with the same name, the user's skill is used instead.
BUILT_IN_SKILL_DIRECTORY = Path(agents.coding.__file__).resolve().parent / "skills"
SKILL_NAME = re.compile(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*")
SKILL_MENTION = re.compile(r"(?<![\w\\$/])\$([a-z][a-z0-9_-]*)(?![\w$/-])")


def valid_skill_name(name: object) -> bool:
    return isinstance(name, str) and len(name) <= 64 and SKILL_NAME.fullmatch(name) is not None


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    body: str
    # The tools the skill turns on when it is loaded.
    # They come from the "tools:" list at the top of the skill's SKILL.md file.
    tools: tuple[str, ...] = ()


def skill_directories() -> list[Path]:
    """ Use Oceanus skills unless explicit search directories are configured """
    configured = os.environ.get("OCEANUS_SKILL_DIRS")
    if configured is None:
        return [Path.home() / ".oceanus" / "skills"]
    if not configured.strip():
        return []
    roots = []
    for value in configured.split(os.pathsep):
        root = Path(value).expanduser()
        if not value or not root.is_absolute():
            raise ValueError("OCEANUS_SKILL_DIRS requires absolute paths separated by ':'")
        root = root.resolve()
        if root not in roots:
            roots.append(root)
    return roots


def _read_skill_file(path: Path) -> str:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"{path} must be a regular file")
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            return _read_instruction_text(source, path)
    finally:
        os.close(descriptor)


def _yaml_mapping(text: str, path: Path) -> dict:
    try:
        value = yaml.safe_load(text)
    except (yaml.YAMLError, RecursionError) as error:
        raise ValueError(f"Invalid YAML in {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain YAML fields")
    return value


def _load_skill(path: Path) -> Skill:
    text = _read_skill_file(path)
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path} needs YAML frontmatter between '---' lines")
    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        raise ValueError(f"{path} has unclosed YAML frontmatter")
    metadata = _yaml_mapping("".join(lines[1:end]), path)
    name = metadata.get("name")
    description = metadata.get("description")
    if not valid_skill_name(name):
        raise ValueError(f"{path} needs a lowercase name of at most 64 characters with optional hyphens or underscores")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"{path} needs a nonempty description")
    body = "".join(lines[end + 1:])
    if not body.strip():
        raise ValueError(f"{path} has no skill instructions")
    tools = metadata.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError(f"{path}: tools must be a list of tool names")
    for tool in tools:
        if not isinstance(tool, str) or re.fullmatch(r"[a-z][a-z0-9_]*", tool) is None:
            raise ValueError(f"{path}: invalid tool name {tool!r}")
    return Skill(name, description.strip(), path, body, tuple(tools))


def discover_skills() -> tuple[list[Skill], list[str]]:
    """ Inspect immediate skill folders and the copied .system collection """
    skills = []
    warnings = []
    visited = set()
    entries_seen = 0
    roots = skill_directories()
    for root in roots:
        if not root.exists() and os.environ.get("OCEANUS_SKILL_DIRS") is not None:
            warnings.append(f"Skill directory does not exist: {root}")
        collections = [root, root / ".system"]
        for collection in collections:
            if not collection.exists():
                continue
            if collection.is_symlink():
                warnings.append(f"Skipped symlink skill directory: {collection}")
                continue
            try:
                for folder in collection.iterdir():
                    entries_seen += 1
                    if entries_seen > MAX_SKILL_ENTRIES:
                        raise ValueError("Too many skill directory entries; narrow OCEANUS_SKILL_DIRS")
                    if folder.name.startswith("."):
                        continue
                    if folder.is_symlink():
                        warnings.append(f"Skipped symlink skill directory: {folder}")
                        continue
                    if not folder.is_dir():
                        continue
                    path = folder / "SKILL.md"
                    if path in visited:
                        continue
                    visited.add(path)
                    try:
                        skill = _load_skill(path)
                    except FileNotFoundError:
                        continue
                    except (OSError, ValueError) as error:
                        warnings.append(f"Skipped {path}: {error}")
                    else:
                        skills.append(skill)
            except OSError as error:
                warnings.append(f"Could not scan {collection}: {error}")
    skills.sort(key=lambda skill: (skill.name, str(skill.path)))
    warnings.sort()
    return skills, warnings


def skill_mentions(lines: Iterable[str]) -> Iterator[tuple[int, int, str]]:
    """Yield the row, dollar-sign column, and name of each active mention."""
    fence_character = ""
    fence_length = 0
    inline_delimiter = ""
    for row, line in enumerate(lines):
        fence = re.match(r"^\s{0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            marker, remainder = fence.groups()
            if not fence_character:
                fence_character = marker[0]
                fence_length = len(marker)
                inline_delimiter = ""
            elif marker[0] == fence_character and len(marker) >= fence_length and not remainder.strip():
                fence_character = ""
            continue
        if fence_character:
            continue
        column = 0
        for part in re.split(r"(`+)", line):
            if part.startswith("`"):
                if not inline_delimiter:
                    inline_delimiter = part
                elif part == inline_delimiter:
                    inline_delimiter = ""
            elif not inline_delimiter:
                for match in SKILL_MENTION.finditer(part):
                    name = match.group(1)
                    if valid_skill_name(name):
                        yield row, column + match.start(), name
            column += len(part)


def requested_skill_names(task: str) -> list[str]:
    names = []
    for _, _, name in skill_mentions(task.splitlines()):
        if name not in names:
            names.append(name)
    return names


def workspace_skill_names(workspace: Path | None) -> list[str]:
    """ Read skills explicitly enabled for every task in this workspace """
    if workspace is None:
        return []
    directory = workspace / ".oceanus"
    if directory.is_symlink():
        raise ValueError(f"Workspace skill settings directory must not be a symlink: {directory}")
    path = directory / "skills.toml"
    try:
        text = _read_skill_file(path)
    except FileNotFoundError:
        return []
    try:
        settings = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"Invalid workspace skill settings in {path}: {error}") from error
    section = settings.get("skills", {})
    if not isinstance(section, dict):
        raise ValueError(f"{path} needs a [skills] table")
    names = section.get("always", [])
    if not isinstance(names, list):
        raise ValueError(f"{path}: skills.always must be a list of skill names")
    unique = []
    for name in names:
        if not valid_skill_name(name):
            raise ValueError(f"Invalid skill name in {path}")
        if name not in unique:
            unique.append(name)
    return unique


def _dependency_warnings(skill: Skill, available_tools: set[str]) -> list[str]:
    path = skill.path.parent / "agents" / "openai.yaml"
    if not path.exists():
        return []
    metadata = _yaml_mapping(_read_skill_file(path), path)
    dependencies = metadata.get("dependencies", {})
    if not isinstance(dependencies, dict):
        raise ValueError(f"Invalid dependencies in {path}")
    tools = dependencies.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError(f"Invalid tool dependencies in {path}")
    warnings = []
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("value"), str):
            raise ValueError(f"Invalid tool dependency in {path}")
        name = tool["value"]
        if tool.get("type") != "function" or name not in available_tools:
            warnings.append(f"${skill.name} declares unavailable dependency {name!r}; Oceanus has not installed it")
    return warnings


def selected_skill_names(
    task: str, *, workspace: Path | None = None, earlier_tasks: Iterable[str] = (),
) -> list[str]:
    """ Return the skills the user picked for this task """
    # These are the skills named with $name in the prompt, plus the skills the
    # workspace always turns on in .oceanus/skills.toml
    names = workspace_skill_names(workspace)
    for submission in (*earlier_tasks, task):
        for name in requested_skill_names(submission):
            if name not in names:
                names.append(name)
    return names


def prepare_skill_prompt(
    base_prompt: str, task: str, *, available_tools: Iterable[str],
    workspace: Path | None = None, earlier_tasks: Iterable[str] = (),
) -> tuple[str, list[str]]:
    """ Activate skills for this submitted task and all its model turns """
    names = selected_skill_names(task, workspace=workspace, earlier_tasks=earlier_tasks)
    if not names:
        return base_prompt, []
    if len(names) > MAX_ACTIVE_SKILLS:
        raise ValueError(f"Request at most {MAX_ACTIVE_SKILLS} skills per task")
    installed, warnings = discover_skills()
    catalog = all_skills(installed)
    selected = []
    for name in names:
        matches = [skill for skill in catalog if skill.name == name]
        if not matches:
            available = ", ".join(sorted({skill.name for skill in catalog})) or "none"
            details = "\n".join(warnings)
            raise ValueError(f"Unknown skill ${name}. Available skills: {available}.\n{details}")
        if len(matches) > 1:
            paths = ", ".join(str(skill.path) for skill in matches)
            raise ValueError(f"Ambiguous skill ${name}: {paths}. Remove the duplicate or narrow OCEANUS_SKILL_DIRS")
        selected.append(matches[0])
    permitted = set(available_tools)
    tool_names = ", ".join(sorted(permitted)) or "none"
    section = (
        "\n\nExplicitly selected skills for this submitted task only:\n"
        "Follow the selected skill instructions for this task, including its tool turns. "
        "Explicit user requests take precedence. Skills do not override built-in rules, "
        "tool permissions, approvals, or sandbox restrictions.\n"
        "Resolve relative supporting-file references against the listed skill directory, "
        "not the project workspace. Read those files using their absolute paths with "
        "the normal file tools and approvals. Do not preload all references or execute "
        "scripts just because a skill mentions them.\n"
        "Codex-specific tools, MCP servers, UI metadata, and permission settings are not "
        "provided by loading a skill. Use only tools actually available in this request. "
        "Report missing capabilities instead of claiming they ran. Ask questions in your "
        "reply when a skill calls for an unavailable question dialog.\n"
        f"Available Oceanus tools: {tool_names}.\n"
    )
    for skill in selected:
        warnings.extend(_dependency_warnings(skill, permitted))
        section += (
            f"\nSkill ${skill.name}\nSource: {skill.path}\n"
            f"Skill directory: {skill.path.parent}\n{skill.body}\n"
        )
    if warnings:
        section += "\nSkill loading notices:\n" + "\n".join(warnings)
    if len(section.encode("utf-8")) > MAX_SKILL_PROMPT_BYTES:
        raise ValueError(f"Selected skill instructions exceed {MAX_SKILL_PROMPT_BYTES} bytes")
    notices = [f"Skill active for this task: ${skill.name} ({skill.path})" for skill in selected]
    notices.extend(warnings)
    return base_prompt + section, notices


def _load_built_in_skills() -> tuple[Skill, ...]:
    skills = []
    if not BUILT_IN_SKILL_DIRECTORY.is_dir():
        return ()
    for folder in sorted(BUILT_IN_SKILL_DIRECTORY.iterdir()):
        path = folder / "SKILL.md"
        if folder.is_dir() and path.is_file():
            # A broken built-in skill is a bug in Oceanus, so let the error show
            skills.append(_load_skill(path))
    return tuple(skills)


# The built-in skills don't change while Oceanus runs, so read them once at start-up
_BUILT_IN_SKILLS = _load_built_in_skills()


def built_in_skills() -> list[Skill]:
    """ Return the skills that ship with Oceanus """
    return list(_BUILT_IN_SKILLS)


def all_skills(installed: list[Skill]) -> list[Skill]:
    """ Return the skills the user installed and the skills that ship with Oceanus """
    # If an installed skill has the same name as a built-in one, the installed skill is used
    installed_names = {skill.name for skill in installed}
    combined = list(installed)
    for skill in built_in_skills():
        if skill.name not in installed_names:
            combined.append(skill)
    combined.sort(key=lambda skill: (skill.name, str(skill.path)))
    return combined


def is_copied_system_skill(skill: Skill) -> bool:
    """ Tell whether a skill is one of the copied Codex skills in .system """
    # These skills may expect tools that Oceanus doesn't have
    return skill.path.parent.parent.name == ".system"


def loadable_skills(installed: list[Skill]) -> list[Skill]:
    """ Return the skills the model may load by itself """
    # These are the built-in skills and the user's own skills, but not the copied Codex skills
    candidates = []
    for skill in all_skills(installed):
        if not is_copied_system_skill(skill):
            candidates.append(skill)
    # If two installed skills share a name, it isn't clear which one is meant.
    # Leave both out of the list the model sees.
    counts = {}
    for skill in candidates:
        counts[skill.name] = counts.get(skill.name, 0) + 1
    return [skill for skill in candidates if counts[skill.name] == 1]


class SkillLoader:
    """ Keep track of loaded skills and the tools they turn on """
    # The model always has the core tools and load_skill.
    # Loading a skill adds its tools for the rest of the conversation.

    def __init__(self, skills: Iterable[Skill], core_tools: Iterable[str]):
        self.skills = {skill.name: skill for skill in skills}
        self.core_tools = frozenset(core_tools)
        self.loaded: list[str] = []

    def activate(self, name: str) -> Skill:
        skill = self.skills.get(name)
        if skill is None:
            available = ", ".join(sorted(self.skills)) or "none"
            raise ValueError(f"Unknown skill {name!r}. Available skills: {available}")
        if name not in self.loaded:
            self.loaded.append(name)
        return skill

    def active_tools(self) -> set[str]:
        tools = set(self.core_tools)
        tools.add("load_skill")
        for name in self.loaded:
            tools.update(self.skills[name].tools)
        return tools

    def skill_for_tool(self, tool_name: str) -> str | None:
        """ Return the skill that turns on this tool, or None """
        for skill in self.skills.values():
            if tool_name in skill.tools:
                return skill.name
        return None

    def load(self, name: str) -> str:
        """ Turn on a skill and return its instructions """
        skill = self.activate(name)
        tools = ", ".join(skill.tools) or "none"
        return (
            f"Loaded skill {skill.name}. Tools it adds for the rest of this conversation: {tools}.\n"
            f"Skill directory: {skill.path.parent}\n\n{skill.body}"
        )


def skill_catalog_prompt(loader: SkillLoader) -> str:
    """ Return the list of skills that goes into the system prompt """
    if not loader.skills:
        return ""
    lines = [
        "",
        "",
        "Skills add instructions and tools for one kind of task. Before you start a task that "
        "matches a skill below, call load_skill with its name. It returns the skill's instructions "
        "and enables its tools for the rest of the conversation. A skill that is already loaded "
        "or selected for this task doesn't need loading again.",
        "Available skills:",
    ]
    for name in sorted(loader.skills):
        lines.append(f"- {name}: {loader.skills[name].description}")
    return "\n".join(lines)


def previously_loaded_skills(messages: list[dict]) -> list[str]:
    """ Return the names of skills the model loaded earlier in a conversation """
    statuses = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            envelope = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(envelope, dict) and envelope.get("tool") == "load_skill":
            statuses[message.get("tool_call_id")] = envelope.get("status")

    names = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "load_skill" or statuses.get(call.get("id")) != "success":
                continue
            try:
                name = json.loads(function.get("arguments") or "{}").get("name")
            except (TypeError, ValueError, AttributeError):
                continue
            if isinstance(name, str) and name not in names:
                names.append(name)
    return names


def build_skill_loader(selected_names: Iterable[str], core_tools: Iterable[str]) -> tuple[SkillLoader, list[str]]:
    """ Make a skill loader for one task """
    # Skills the user picked with $name start out loaded
    installed, warnings = discover_skills()
    loader = SkillLoader(loadable_skills(installed), core_tools)
    for name in selected_names:
        if name in loader.skills:
            loader.activate(name)
    return loader, warnings


def add_skill_catalog(
    prompt: str, task: str, *, core_tools: Iterable[str],
    workspace: Path | None = None, earlier_tasks: Iterable[str] = (),
) -> tuple[str, SkillLoader, list[str]]:
    """ Add the list of skills to the system prompt and make a skill loader """
    selected = selected_skill_names(task, workspace=workspace, earlier_tasks=earlier_tasks)
    loader, warnings = build_skill_loader(selected, core_tools)
    return prompt + skill_catalog_prompt(loader), loader, warnings
