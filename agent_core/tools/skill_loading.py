""" The load_skill tool, which the model uses to turn on a skill """


def load_skill(name: str, *, skill_loader=None) -> str:
    """ Return a skill's instructions and turn on its tools """
    # The skill's tools are available from the model's next turn.
    # Without a skill loader, skills aren't in use and this tool isn't offered.
    if skill_loader is None:
        raise ValueError("Skills can't be loaded in this run")
    return skill_loader.load(name)
