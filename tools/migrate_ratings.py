"""
One-time rename of rating entries after `saveall` became the default for
timed placement bots.   py tools/migrate_ratings.py [ratings.json]

  placement:auto:...:saveall:...   ->  the same without `saveall`  (the new default)
  placement:auto:...  (no save)    ->  the same with `nosave` added (the old default)
  placement:auto:...:save:...      ->  unchanged (depth-1 save, still explicit)

so placement:auto:saveall's 1583 becomes placement:auto, and the old
placement:auto's 1561 becomes placement:auto:nosave. A backup is written to
<file>.bak first; running it twice is refused.
"""

import argparse
import json
import os
import shutil
import sys


def new_name(name):
    parts = name.split(":")

    if parts[:2] != ["placement", "auto"]:
        return name

    rest = parts[2:]

    if "saveall" in rest:
        rest = [x for x in rest if x != "saveall"]
    elif "save" in rest or "nosave" in rest:
        pass
    else:
        rest = rest + ["nosave"]

    return ":".join(parts[:2] + rest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="ratings.json")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)

    if any("nosave" in k.split(":") for k in data):
        sys.exit("already migrated (a `nosave` entry exists); nothing done")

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
