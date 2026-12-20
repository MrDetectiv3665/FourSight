"""
The chess-melee.com game page, as a program can read and click it.

Everything here is plain logic that can be tested without a browser, plus
`PAGE_JS`, the small script the driver injects into the page.

What the page offers (checked on the live site):
  * `main.salle[data-tour]` is "joueur" when it is the player's turn;
    `data-etat` is "jouable" while the game runs.
  * 14x14 `.case` elements, row-major: index = ligne * 14 + colonne,
    ligne 0 at the top. The board is drawn with the player's own seat at
    the bottom, whatever its colour, and the other colours rotate with it.
  * `.piece[data-camp][data-vivante]` with CSS variables --ligne/--colonne.
  * `.siege[data-camp]` per seat, `.pendule[data-camp]` its clock (m:ss);
    the seat with class `bas-gauche` is the player's.
  * input is clicks: click a piece, the legal targets show as
    `.overlay .marque.cible` (a quiet move) or `.marque.cible-prise` (a
    capture), click one of them. Promotion is automatic (to
    a 1-point queen); a castle is the king moving two squares.
  * the move list (`.coups li .coup[data-camp]`, four slots per round, empty
    slots for seats that did not move) holds coordinates such as e2e4 (a
    promotion has a trailing Q), and the word "out" when a seat is flagged or
    resigned; after that the seat's king walks and its moves are listed too.
  * `data-tour` is "joueur" on our turn and "fin" when we are out of the game.
"""

import re

from foursight.pieces import Color

SIZE = 14
SQUARE = r"[a-n](?:1[0-4]|[1-9])"
_PAIR = re.compile(rf"^({SQUARE})({SQUARE})")


def square_to_xy(square):
    """'e2' -> (4, 1): file and rank counted from 0 (a1 is (0, 0))."""
    return ord(square[0]) - 97, int(square[1:]) - 1


def xy_to_square(x, y):
    return f"{chr(97 + x)}{y + 1}"


def xy_to_cell(x, y, rotation):
    """Absolute square (x, y) -> (ligne, colonne) on a board drawn so that
    the standard layout (Red at the bottom) is turned `rotation` quarters."""
    ligne, colonne = SIZE - 1 - y, x

    for _ in range(rotation % 4):
        # one quarter turn of the whole picture
        ligne, colonne = SIZE - 1 - colonne, ligne

    return ligne, colonne


def cell_to_square(ligne, colonne, rotation):
    """The inverse of xy_to_cell, as a square name."""
    for x in range(SIZE):
        for y in range(SIZE):
            if xy_to_cell(x, y, rotation) == (ligne, colonne):
                return xy_to_square(x, y)

    raise ValueError(f"no square at {ligne},{colonne}")


def live_cells(match, rotation):
    """{(camp, ligne, colonne)} of the pieces still on the board, as the page
    draws them for `rotation`. Pieces of a player who is out are left out
    (the page marks them as not alive)."""
    cells = set()

    for piece in match.game.board.pieces():
        if piece.square is None or piece.zombie or not piece.is_active():
            continue

        x, y = square_to_xy(piece.square)
        cells.add((piece.color.name.lower(), *xy_to_cell(x, y, rotation)))

    return cells


def start_layout(match):
    """{(camp, ligne, colonne)} for the standard start, Red at the bottom."""
    return live_cells(match, 0)


def find_rotation(match, dom_pieces):
    """Which of the four ways the page draws the position `match` is in.
    `dom_pieces` is [(camp, ligne, colonne)] of the live pieces on the page.
    The best fit (at least 90% of the pieces agree) wins; ValueError when
    nothing fits."""
    seen = {tuple(p) for p in dom_pieces}
    best, best_score = None, 0.0

    for rotation in range(4):
        cells = live_cells(match, rotation)
        score = len(cells & seen) / max(len(cells | seen), 1)

        if score > best_score:
            best, best_score = rotation, score

    if best is None or best_score < 0.9:
        raise ValueError("the page does not match the position "
                         f"(best fit {best_score:.0%})")

    return best


def layout_diff(match, dom_pieces, rotation):
    """(only we have, only the page has): the pieces the two positions do not
    agree on, as (camp, square) pairs. Empty both ways when they agree."""
    seen = {tuple(p) for p in dom_pieces}
    ours = live_cells(match, rotation)

    def name(cell):
        camp, ligne, colonne = cell
        return camp, cell_to_square(ligne, colonne, rotation)

    return ({name(c) for c in ours - seen}, {name(c) for c in seen - ours})


def parse_feed(text):
    """The move feed as [(from, to)] in playing order. Lines that are not a
    move (round numbers, button labels) are skipped; a trailing promotion
    mark on a move is ignored (promotion is automatic)."""
    moves = []

    for raw in text.splitlines():
        found = _PAIR.match(raw.strip())

        if found:
            moves.append(found.groups())

    return moves


def parse_events(state):
    """The move list of a page state as [(camp or None, move)], in playing
    order, where move is (from, to) or the string "out" (the seat was
    flagged or resigned). The page lists each move under its seat (the
    `moves` field: [{camp, text}]); with only the plain `feed` text the camp
    is None. Empty slots are skipped."""
    items = state.get("moves")

    if items is None:
        items = []

        for raw in state.get("feed", "").splitlines():
            text = raw.strip()

            if text == "out" or _PAIR.match(text):
                items.append({"camp": None, "text": text})

    events = []

    for item in items:
        text = item["text"].strip()

        if text == "out":
            events.append((item["camp"], "out"))
            continue

        found = _PAIR.match(text)

        if found:
            events.append((item["camp"], found.groups()))

    return events


def parse_clock(text):
    """'1:04' -> 64.0 seconds; '0:09.5' and '12' also work; None if unread."""
    text = text.strip()

    found = re.fullmatch(r"(?:(\d+):)?(\d+)(?:\.(\d+))?", text)

    if not found:
        return None

    minutes, seconds, tenths = found.groups()
    value = int(minutes or 0) * 60 + int(seconds)

    if tenths:
        value += float("0." + tenths)

    return float(value)


def camp_color(camp):
    return Color[camp.upper()]


# Injected into the page. `window.__fs` reads the state and clicks squares.
PAGE_JS = r"""
(() => {
  const SIZE = 14;
  const cases = () => [...document.querySelectorAll('.grille .case')];
  const num = (el, name) => parseInt(el.style.getPropertyValue(name), 10);
  const fire = (el) => {
    const r = el.getBoundingClientRect();
    for (const t of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click'])
      el.dispatchEvent(new MouseEvent(t, {bubbles: true, cancelable: true,
        clientX: r.x + r.width / 2, clientY: r.y + r.height / 2, view: window}));
  };
  window.__fs = {
    state() {
      const main = document.querySelector('main.salle') || document.querySelector('main');
      const seats = [...document.querySelectorAll('.siege')].map(s => ({
        camp: s.dataset.camp, trait: s.dataset.trait === 'oui',
        out: s.dataset.sorti === 'oui', wandering: s.dataset.errant === 'oui',
        bottom: s.classList.contains('bas-gauche'),
        clock: (s.querySelector('.pendule') || {}).textContent || '',
        running: (s.querySelector('.pendule') || {dataset: {}}).dataset.court === 'oui'}));
      const pieces = [...document.querySelectorAll('.piece')].map(p => ({
        camp: p.dataset.camp, alive: p.dataset.vivante === 'oui',
        promoted: p.dataset.promue === 'oui',
        ligne: num(p, '--ligne'), colonne: num(p, '--colonne')}));
      const text = document.body.innerText;
      const feed = text.includes('Moves') ? text.split('Moves').slice(1).join('Moves') : '';
      const moves = [...document.querySelectorAll('.coups .coup')]
        .map(e => ({camp: e.dataset.camp, text: e.textContent.trim()}))
        .filter(m => m.text);
      return {etat: main ? main.dataset.etat : null, tour: main ? main.dataset.tour : null,
              over: /Game over/.test(text), seats, pieces, feed, moves, url: location.href};
    },
    selected() {
      const m = document.querySelector('.overlay .marque.selection');
      return m ? [num(m, '--ligne'), num(m, '--colonne')] : null;
    },
    targets() {
      return [...document.querySelectorAll('.overlay .marque.cible, .overlay .marque.cible-prise')]
        .map(m => [num(m, '--ligne'), num(m, '--colonne')]);
    },
    click(ligne, colonne) {
      const c = cases()[ligne * SIZE + colonne];
      if (!c) return false;
      fire(c);
      return true;
    },
  };
  return true;
})()
"""
