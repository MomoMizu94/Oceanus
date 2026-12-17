"""Expected skill catalog text for checks that compare whole system prompts"""
from agent_core.skills import SkillLoader, built_in_skills, skill_catalog_prompt
from agent_core.tools.registry import CORE_TOOLS


def built_in_catalog() -> str:
    """The catalog the TUI and CLI add when no installed skills are found"""
    return skill_catalog_prompt(SkillLoader(built_in_skills(), CORE_TOOLS))
