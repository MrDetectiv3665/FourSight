# FourSight native core (Rust)

Milestones M0-M4: board, rules, evaluation, ordering and the whole search
(root scores and statistics identical to Python, about x40 faster), ported line
by line from the Python code. The Python code stays the reference; the
checks below compare the two.

## Build

    cd native
    cargo build --release

Output: `native/target/release/libfoursight_native.so` (Linux) or
`native\target\release\foursight_native.dll` (Windows). On Windows copy the
dll to `native\lib\` if you like; `foursight/native.py` looks in
`native/lib/` first and then `native/target/release/`.

No dependencies, so it builds offline. On Windows either install Rust with
the default MSVC toolchain (needs the Visual Studio C++ Build Tools) or the
GNU toolchain (`rustup default stable-x86_64-pc-windows-gnu`).

## Check

    py tools/native_check.py            # every game in data/games, ~1 min
    py tools/native_check.py --bench    # also times perft(3), Python vs native
    py -m pytest tests/test_native_m0.py

Without the library the tests are skipped and the engine runs unchanged.

## Use in the bot

Add the token `native` to a spec: `placement:auto:native`. It searches with the
library when the settings are the defaults of `placement:auto` (otherwise, or
when the library is missing, Python searches as before; a missing library
prints one warning). Compare at equal time:

    py tools\endgame_ab.py "placement:auto" "placement:auto:native" --positions 111 --processes 2

## Windows library without Rust

The workflow `.github/workflows/native.yml` builds `foursight_native.dll`
(Actions tab -> native -> Run workflow -> download the artifact). Put the dll in
`native\lib\`.

    py tools\native_check_m3.py --depth 2 --per-phase 10 --time
