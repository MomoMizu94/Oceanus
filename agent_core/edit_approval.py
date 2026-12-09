def escape_for_display(text: str) -> str:
    """ Show backslashes and control characters as escapes, so the terminal can't act on them """
    displayed = []

    for character in text:
        if character == "\n":
            displayed.append(character)
        elif character == "\\":
            displayed.append("\\\\")
        elif character.isprintable():
            displayed.append(character)
        else:
            displayed.append(repr(character)[1:-1])

    return "".join(displayed)


def describe_edit(path: str, diff: str) -> str:
    """ Describe one edit. Only changes the display"""
    return (
        f"Resolved path: {path!r}\n"
        "Proposed diff (backslashes and control characters are escaped):\n"
        + escape_for_display(diff)
        + "\nApproval applies to this edit only."
    )

def approve_edit(path: str, diff: str) -> bool:
    """ Ask for approval of one diff in CLI """
    print(describe_edit(path, diff))

    try:
        answer = input("Apply this edit? [y/N]: ")
    except EOFError:
        return False

    return answer.strip().lower() == "y"