"""
Rename rating entries after the compiled search core became the default for
timed placement bots (2026-11-29).
    py tools/migrate_ratings_native.py [ratings.json]

  placement:auto:native...   ->  placement:auto...          (the new default)
  placement:auto...          ->  placement:auto:nonative... (still searched in Python)

Only `placement:auto...` names change. A backup is written to <file>.bak
first; running it twice is refused (a `nonative` entry means it was done).
"""

import argparse
import json
import shutil
import sys


def new_name(name):
    parts = name.split(":")

    if parts[:2] != ["placement", "auto"]:
        return name

    rest = parts[2:]

    if "native" in rest:
        return ":".join(parts[:2] + [x for x in rest if x != "native"])

    return ":".join(parts[:2] + rest + ["nonative"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="ratings.json")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)

    if any("nonative" in k.split(":") for k in data):
        sys.exit("already migrated (a `nonative` entry exists); nothing done")

    moved = {}

    for name, row in data.items():
        target = new_name(name)

        if target in moved:
            sys.exit(f"two entries would become {target!r}; nothing done")

        moved[target] = row

    shutil.copyfile(args.file, args.file + ".bak")

    with open(args.file, "w", encoding="utf-8") as f:
        json.dump(moved, f, indent=1, sort_keys=True)

    for name in data:
        if new_name(name) != name:
            print(f"{name}  ->  {new_name(name)}")

    print(f"\nbackup: {args.file}.bak")


if __name__ == "__main__":
    main()
