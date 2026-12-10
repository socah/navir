"""Shared command/object/location inference helpers for xArm-oriented sentences."""

XARM_COMMAND_KEYWORDS = {
    'move_object': ['move', 'transfer', 'relocate', 'shift', 'bring'],
    'pick_up': ['pick up', 'grab', 'lift', 'collect', 'take'],
    'place_object': ['place', 'put', 'set'],
    'go_home': ['go to home', 'go home', 'home', 'start'],
    'go_up': ['go up', 'up'],
    'go_ready': ['go ready', 'ready'],
    'go_to': ['go to', 'position', 'go above'],
    'rotate_clockwise': ['rotate', 'turn', 'spin'],
}

XARM_OBJECTS = [
    'blue cube',
    'yellow cube',
    'green cube',
    'white ball',
    'battery',
    'mouse',
]

XARM_LOCATIONS = ['bin', 'box']


def detect_command(text):
    text = (text or '').lower()
    for cmd, keywords in XARM_COMMAND_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return cmd
    return None


def detect_object(text):
    text = (text or '').lower()
    for obj in XARM_OBJECTS:
        if obj in text:
            return obj
    return None


def detect_location(text):
    text = (text or '').lower()
    for loc in XARM_LOCATIONS:
        if loc in text:
            return loc
    return None


def infer_triplet(text):
    return (
        detect_command(text),
        detect_object(text),
        detect_location(text),
    )


def format_triplet(command, obj, loc):
    parts = [f"cmd={command if command is not None else 'none'}"]
    if obj is not None:
        parts.append(f"obj={obj}")
    if loc is not None:
        parts.append(f"loc={loc}")
    return ', '.join(parts)
