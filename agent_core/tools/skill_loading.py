"""The load_skill tool: let the model switch on a skill's instructions and tools"""


def load_skill(name: str, *, skill_loader=None) -> str:
    """Return the skill's instructions; its tools become available from the next model turn"""
    # Runs without a SkillLoader, such as older callers of run_agent, don't offer this tool
    if skill_loader is None:
        raise ValueError("Skills can't be loaded in this run")
    return skill_loader.load(name)
