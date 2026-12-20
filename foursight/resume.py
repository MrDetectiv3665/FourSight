"""
Continue a game from a move list: the website's own log is the truth about
the position, so a bot that was given a wrong move (a mis-click) can pick the
game up from where the site really is.

Reads the compact log of the chess-melee site (`12. 12h4h5c11b9i13i12l11k11`:
the round, then the four moves as from-square + to-square) and our notation
files. Only games without an eliminated player are handled.
"""

import re

from foursight.match import Match

SQUARE = r"[a-n](?:1[0-4]|[1-9])"
_PAIR = re.compile(rf"({SQUARE})({SQUARE})([QDRBN]?)")


def melee_compact_moves(text):
    """[(from, to, promotion letter or '')] in playing order."""
    moves = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # The site's other layout: a line with only the round number, then
        # one move per line ("56" / "j1k2" / "m7k9"): nothing to read there.
        if re.fullmatch(r"\d+\.?", line):
            continue

        # "12. 12h4h5...": the round number is written twice
        body = re.sub(r"^\d+\.\s*\d+", "", line)
        position = 0

        while position < len(body):
            found = _PAIR.match(body, position)

            if found is None:
                raise ValueError(f"cannot read the moves at {line!r}")

            moves.append(found.groups())
            position = found.end()

    return moves


def replay(moves, walking_king_random=True):
    """The Match after `moves`; ValueError names the first illegal one."""
    match = Match(walking_king_random=walking_king_random)

    for index, (start, end, promotion) in enumerate(moves, 1):
        if match.over:
            raise ValueError(f"the game is over before move {index}")

        legal = [m for m in match.legal_moves()
                 if m.from_square == start and m.to_square == end]

        if not legal:
            raise ValueError(
                f"move {index} ({match.turn.name.title()} {start}{end}) "
                "is not legal in this position")

        match.play(legal[0])

    return match
