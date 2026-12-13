"""
Rename rating entries after `tm2`, `book`, `mat1.0` and `temp14` became the
defaults for timed placement bots (2026-11-26).
    py tools/migrate_ratings_defaults.py [ratings.json]

  placement:auto:tm2:book:mat1.0:temp14   ->  placement:auto   (the new default)
  placement:auto                          ->  placement:auto:notm2:nobook:mat0.25:temp10
  placement:auto:book                     ->  placement:auto:notm2:mat0.25:temp10

Every `placement:auto...` name is rewritten to the spec that still plays the
same way: a missing tm2/book gets `notm2`/`nobook`, a missing mat/temp gets
`mat0.25`/`temp10`, and tokens equal to the new defaults are dropped. A
backup is written to <file>.bak first; running it twice is refused.
"""

import argparse
import json
import shutil
import sys

OLD_MAT, OLD_TEMP = "0.25", "10"
NEW_MAT, NEW_TEMP = 1.0, 14.0


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def new_name(name):
    parts = name.split(":")

    if parts[:2] != ["placement", "auto"]:
        return name

    rest, mat, temp = [], None, None
    tm2 = book = False

    for x in parts[2:]:
        if x == "tm2":
            tm2 = True
        elif x == "book":
            book = True
        elif x.startswith("mat") and _number(x[3:]) is not None:
            mat = x[3:]
        elif x.startswith("temp") and _number(x[4:]) is not None:
            temp = x[4:]
        else:
            rest.append(x)

    if not tm2:
        rest.append("notm2")

    if not book:
        rest.append("nobook")

    if mat is None:
        rest.append("mat" + OLD_MAT)
    elif _number(mat) != NEW_MAT:
        rest.append("mat" + mat)

    if temp is None:
        rest.append("temp" + OLD_TEMP)
    elif _number(temp) != NEW_TEMP:
        rest.append("temp" + temp)

    return ":".join(parts[:2] + rest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="ratings.json")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)

    if any({"notm2", "nobook"} & set(k.split(":")) for k in data):
        sys.exit("already migrated (a `notm2`/`nobook` entry exists); nothing done")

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
