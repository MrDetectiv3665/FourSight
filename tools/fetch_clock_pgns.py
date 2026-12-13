"""Fetch the clock-annotated record (`{[%clk ..] [%ts ..]}` after every move)
of the games in data/games from chess.com, into a separate folder; the
existing files are not touched.

    pip install playwright; playwright install chromium
    python tools/fetch_clock_pgns.py --probe 114294384     # one game, headed: look at what it does
    python tools/fetch_clock_pgns.py                        # all of data/games, resumable

Variants games need a logged-in account, and Google refuses to sign in inside a
browser a script launched. So log in in a Chrome you start yourself, with a
debugging port and its own profile folder, and let the script attach to it:

    & "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe" --remote-debugging-port=9222 --user-data-dir=C:\\fs-chrome
    (log in to chess.com there as usual, open any variants game to check it shows)
    python tools/fetch_clock_pgns.py --cdp http://localhost:9222 --probe 114294384
    python tools/fetch_clock_pgns.py --cdp http://localhost:9222

The script only opens a tab in that Chrome; it reads nothing but the game
pages. The profile folder holds the login: delete it when finished.

Not tested against the live site (the sandbox it was written in cannot reach
chess.com): the game URL is the one in the record's [Site] tag
(https://www.chess.com/variants/game/<id>); the record is taken from a
network response that contains "[%clk" (so no guessing at the Share dialog's
markup), and if none shows up the Share > PGN dialog is tried as a fallback.
--probe saves the page, a screenshot and the list of responses so the
selectors can be fixed in one round. Files already fetched are skipped; a
pause between games keeps the load on the site small.
"""

import argparse
import glob
import os
import re
import sys
import time

URL = "https://www.chess.com/variants/game/{}"


def fetch(page, gid, debug_dir=None):
    seen = []

    def on_response(resp):
        try:
            if resp.request.resource_type in ("xhr", "fetch", "document"):
                body = resp.text()

                if "[%clk" in body:
                    seen.append(body)
        except Exception:
            pass

    page.on("response", on_response)
    page.goto(URL.format(gid), wait_until="networkidle", timeout=45000)
    time.sleep(2)

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        page.screenshot(path=os.path.join(debug_dir, f"{gid}.png"))
        open(os.path.join(debug_dir, f"{gid}.html"), "w", encoding="utf-8").write(page.content())

    page.remove_listener("response", on_response)

    if not seen:
        try:
            page.locator('button[aria-label*="Share" i], [data-cy*="share" i]').first.click(timeout=5000)
            page.get_by_text("PGN", exact=True).first.click(timeout=5000)
            time.sleep(1)
            area = page.locator("textarea")
            text = area.first.input_value() if area.count() else page.locator("pre").first.inner_text()

            if "[%clk" in text:
                seen.append(text)
        except Exception as exc:
            print(f"  share dialog: {exc}")

    if not seen:
        return None

    text = max(seen, key=len)
    match = re.search(r'\[Site "[^"]*"\].*', text, re.S)

    return (match.group(0) if match else text).strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--out", default="data/games_clock")
    ap.add_argument("--probe", metavar="ID")
    ap.add_argument("--limit", type=int, default=0,
                    help="fetch at most this many games (a sample is enough "
                         "for clock habits)")
    ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--cdp", metavar="URL",
                    help="use a Chrome you started yourself and logged in to, "
                         "e.g. http://localhost:9222 (see the docstring)")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    ids = [a.probe] if a.probe else [
        re.search(r"game_(\d+)\.txt$", f).group(1)
        for f in sorted(glob.glob(os.path.join(a.games, "game_*.txt")))
        if re.search(r"game_(\d+)\.txt$", f)]
    if a.limit:
        ids = ids[:a.limit]

    os.makedirs(a.out, exist_ok=True)
    failed = []

    with sync_playwright() as p:
        if a.cdp:
            browser = p.chromium.connect_over_cdp(a.cdp)
            context = browser.contexts[0] if browser.contexts else browser.new_context()
        else:
            browser = p.chromium.launch(headless=a.headless and not a.probe)
            context = browser.new_context()

        page = context.new_page()

        for i, gid in enumerate(ids, 1):
            path = os.path.join(a.out, f"game_{gid}.txt")

            if os.path.exists(path) and not a.probe:
                continue

            print(f"[{i}/{len(ids)}] {gid}", flush=True)

            try:
                text = fetch(page, gid, os.path.join(a.out, "_probe") if a.probe else None)
            except Exception as exc:
                text = None
                print(f"  error: {exc}")

            if text is None:
                failed.append(gid)
                continue

            open(path, "w", encoding="utf-8").write(text)
            time.sleep(a.pause)

        page.close()

        if not a.cdp:
            browser.close()

    print(f"done; {len(failed)} without a clock record: {' '.join(failed)}")
    sys.exit(1 if failed and not a.probe else 0)


if __name__ == "__main__":
    main()
