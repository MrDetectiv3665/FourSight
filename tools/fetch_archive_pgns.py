"""Save the clock PGN of games by driving the variants Archive like a person:
search the game number -> click the game -> PGN4 tab -> "copy PGN" button.

The Archive search box takes "Username or Game #", so a game id from
data/games finds that game directly; no player names, no "More" button.

Start Chrome (remote debugging, logged in), open the variants Archive page
in a tab yourself, then:

    python tools/fetch_archive_pgns.py --cdp http://localhost:9222 --probe
    python tools/fetch_archive_pgns.py --cdp http://localhost:9222 --limit 5
    python tools/fetch_archive_pgns.py --cdp http://localhost:9222 --replace

It drives that open tab (opens and closes nothing). Saved to
data/games_clock/game_<id>.pgn; ones already saved are skipped.
--replace also turns the old data/games/game_<id>.txt into the clock format,
but only when the new text replays legally; the old file goes to
data/games_old/ first. --ids 113826974 ... fetches just those.
"""

import argparse
import glob
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GAME = "https://www.chess.com/variants/4-player-chess/game/{}"

HOOK = """
window.__cp = [];
if (navigator.clipboard && navigator.clipboard.writeText) {
  const w = navigator.clipboard.writeText.bind(navigator.clipboard);
  navigator.clipboard.writeText = (t) => { window.__cp.push(t); return w(t).catch(() => {}); };
}
document.addEventListener('copy', () => { try { window.__cp.push(String(document.getSelection())); } catch (e) {} }, true);
"""


def shot(page, out, name, on):
    if on:
        os.makedirs(out, exist_ok=True)

        try:
            page.screenshot(path=os.path.join(out, name + ".png"), timeout=8000)
        except Exception as exc:
            print(f"  (screenshot {name} skipped: {str(exc)[:60]})")


def dump(page, out, name):
    os.makedirs(out, exist_ok=True)

    try:
        open(os.path.join(out, name + ".html"), "w", encoding="utf-8").write(page.content())
    except Exception:
        pass


def pgn_text(page):
    """What the copy button put on the clipboard, else the panel's text."""
    got = page.evaluate("window.__cp || []")

    for t in reversed(got):
        if "[%clk" in t:
            return t

    for sel in ("textarea", "pre"):
        loc = page.locator(sel)

        for i in range(loc.count()):
            try:
                t = loc.nth(i).input_value() if sel == "textarea" else loc.nth(i).inner_text()
            except Exception:
                continue

            if "[%clk" in t:
                return t

    return None


def click_copy(page):
    """The copy button: right of "Load" come trash, copy (two rectangles), download."""
    load = page.get_by_text("Load", exact=True)

    if load.count():
        node = load.first

        for _ in range(4):                  # climb until the bar holds the icon buttons
            node = node.locator("xpath=..")
            icons = node.locator("button:visible, [role=button]:visible")

            if icons.count() >= 4:
                break

        names = [(icons.nth(i).inner_text() or "").strip() for i in range(icons.count())]
        after = [i for i, t in enumerate(names) if t == "Load"]

        if after and after[0] + 2 < icons.count():
            icons.nth(after[0] + 2).click(timeout=5000)    # Load, trash, COPY, download
            return True

    for sel in ("[title*='copy' i]", "[aria-label*='copy' i]", "[data-tooltip*='copy' i]",
                "[class*='copy' i]"):
        loc = page.locator(sel + ":visible")

        if loc.count():
            loc.first.click(timeout=5000)
            return True

    # fall back to the toolbar position: the middle one of the three buttons
    # that follow the PGN4 tab (trash, copy, download)
    for sel in ("[title*='clear' i], [title*='delete' i], [aria-label*='clear' i], [aria-label*='delete' i]",):
        trash = page.locator(sel + ":visible")

        if trash.count():
            trash.first.locator("xpath=following-sibling::*[1]").click(timeout=5000)
            return True

    return False


def find_ids(games):
    return [re.search(r"game_(\d+)\.txt$", f).group(1)
            for f in sorted(glob.glob(os.path.join(games, "game_*.txt")))
            if re.search(r"game_(\d+)\.txt$", f)]


def replaces_cleanly(text):
    from foursight.replay import replay

    try:
        replay(text)
        return True
    except Exception as exc:
        print(f"  not replacing: {str(exc)[:100]}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdp", default="http://localhost:9222")
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--out", default="data/games_clock")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--probe", action="store_true", help="one game, screenshots and html of every step")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--replace-only", action="store_true",
                    help="no browser: replace data/games files from the clock files already saved")
    ap.add_argument("--via", choices=("goto", "search"), default="goto",
                    help="goto: open the game url in your tab; search: use the Archive search box")
    a = ap.parse_args()
    if a.replace_only:
        done = skipped = 0

        for f in sorted(glob.glob(os.path.join(a.out, "game_*.pgn"))):
            gid = re.search(r"game_(\d+)\.pgn$", f).group(1)
            old = os.path.join(a.games, f"game_{gid}.txt")
            body = open(f, encoding="utf-8").read()

            if os.path.exists(old) and "[%clk" in open(old, encoding="utf-8").read():
                continue                        # already replaced

            if os.path.exists(old) and replaces_cleanly(body):
                os.makedirs("data/games_old", exist_ok=True)
                shutil.copy(old, os.path.join("data/games_old", os.path.basename(old)))
                open(old, "w", encoding="utf-8").write(body)
                done += 1
            else:
                skipped += 1
                print("  kept the old file for", gid)

        print(f"replaced {done}, kept {skipped}")
        return

    from playwright.sync_api import sync_playwright

    ids = a.ids or find_ids(a.games)
    ids = [i for i in ids if not os.path.exists(os.path.join(a.out, f"game_{i}.pgn"))]

    if a.probe:
        ids = ids[:1]
    elif a.limit:
        ids = ids[:a.limit]

    probe = os.path.join(a.out, "_probe")
    os.makedirs(a.out, exist_ok=True)
    failed = []

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(a.cdp)
        pages = [pg for c in browser.contexts for pg in c.pages if "chess.com" in pg.url]

        if not pages:
            raise SystemExit("open the chess.com variants archive in the Chrome you started, then run again")

        page = next((pg for pg in pages if "variants" in pg.url), pages[0])
        print("using the tab:", page.url)
        page.evaluate(HOOK)

        for n, gid in enumerate(ids, 1):
            print(f"[{n}/{len(ids)}] {gid}", flush=True)

            try:
                page.bring_to_front()           # the page only answers when it is in front

                if a.via == "goto":
                    # the same tab, straight to the game (a second tab closes itself)
                    page.goto(GAME.format(gid), wait_until="domcontentloaded", timeout=45000)
                    time.sleep(4)
                else:
                    box = page.get_by_placeholder("Username or Game #").first

                    if not box.is_visible():
                        page.get_by_text("Archive", exact=True).first.click(timeout=8000)
                        time.sleep(1.5)
                        box = page.get_by_placeholder("Username or Game #").first

                    box.fill(gid)
                    box.press("Enter")
                    time.sleep(2.5)
                    shot(page, probe, "1_search", a.probe)

                    if a.probe:
                        dump(page, probe, "1_search")

                    # a result row does not show the number: take the game link,
                    # else the first row of the results
                    row = page.locator(f"a[href*='{gid}']")

                    if not row.count():
                        row = page.locator("a[href*='/game/']")

                    row.first.click(timeout=8000)

                time.sleep(2)
                shot(page, probe, "2_game", a.probe)
                try:
                    page.get_by_text("PGN4", exact=True).first.click(timeout=8000)
                except Exception:               # one retry: reload and wait longer
                    page.reload(wait_until="domcontentloaded")
                    time.sleep(6)
                    page.get_by_text("PGN4", exact=True).first.click(timeout=15000)
                time.sleep(1.5)
                page.evaluate(HOOK)
                shot(page, probe, "3_pgn", a.probe)

                if a.probe:
                    dump(page, probe, "3_pgn")

                copied = click_copy(page)
                time.sleep(0.8)
                text = pgn_text(page)
                print("  copy button:", "clicked" if copied else "not found", "| text:", "yes" if text else "no")
            except Exception as exc:
                print(f"  error: {str(exc)[:160]}")
                text = None

            if not text or gid not in text:
                failed.append(gid)
                continue

            body = re.search(r"\[Site .*", text, re.S).group(0).strip() + "\n"
            open(os.path.join(a.out, f"game_{gid}.pgn"), "w", encoding="utf-8").write(body)

            old = os.path.join(a.games, f"game_{gid}.txt")

            if a.replace and os.path.exists(old) and replaces_cleanly(body):
                os.makedirs("data/games_old", exist_ok=True)
                shutil.copy(old, os.path.join("data/games_old", os.path.basename(old)))
                open(old, "w", encoding="utf-8").write(body)
                print("  replaced", old)

            time.sleep(a.pause)

    print(f"done; {len(failed)} failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
