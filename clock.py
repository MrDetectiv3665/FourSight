"""
Time controls and clocks.

TimeControl.parse understands the formats used in practice:

    "1|7"      1 minute base, 7 seconds added after every move
    "1|1"      1 minute base, 1 second increment
    "10 min"   10 minutes, no increment      ("10m", "10 minutes")
    "30 sec"   30 seconds, no increment      ("30s", "30 seconds")
"""

import re
from dataclasses import dataclass

from foursight.pieces import Color


@dataclass(frozen=True)
class TimeControl:
    base: float                  # seconds each player starts with
    increment: float = 0.0       # seconds added after each completed move

    @classmethod
    def parse(cls, text):
        text = text.strip().lower()

        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\|\s*(\d+(?:\.\d+)?)", text)
        if match:
            return cls(float(match.group(1)) * 60, float(match.group(2)))

        match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(min|mins|minute|minutes|m|"
            r"sec|secs|second|seconds|s)", text
        )
        if match:
            amount = float(match.group(1))
            unit = match.group(2)
            return cls(amount * 60 if unit.startswith("m") else amount)

        raise ValueError(f"unrecognized time control: {text!r}")


# The formats mentioned for this project, most popular first.
COMMON_TIME_CONTROLS = ["1|7", "10 min", "1|1", "1 min", "4 min",
                        "30 sec", "3 min", "8 min", "15 sec"]


class Clocks:
    """One clock per player. Time is charged after each move."""

    def __init__(self, time_control):
        self.time_control = time_control
        self.remaining = {c: time_control.base for c in Color}

    def charge(self, color, seconds):
        """
        Subtract `seconds` of thinking time. Returns True if that used
        up the player's clock (they have flagged), otherwise adds the
        increment and returns False.
        """
        self.remaining[color] -= seconds

        if self.remaining[color] <= 0:
            self.remaining[color] = 0.0
            return True

        self.remaining[color] += self.time_control.increment
        return False
