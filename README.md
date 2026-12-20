<p align="center">
  <img src="assets/foursight_logo.png" alt="FourSight Logo" width="220" />
</p>

<h1 align="center">FourSight</h1>

<p align="center">
  <strong>A placement-driven 4-Player Chess (FFA) engine in Python + Rust</strong>
</p>

---

## Overview

**FourSight** is a custom search engine built for **4-Player Chess Free-For-All (FFA)** under standard Chess.com rules (`DeadKingWalking`, `PromoteTo=D`, elimination bonuses, and win claims).

Unlike traditional two-player chess engines that maximize raw material or centipawn advantage, FourSight optimizes directly for **expected final placement (1st–4th)** using a pairwise Bradley-Terry logistic model, multi-agent quiescence rules, and a parity-verified Rust search core that runs **~41x faster** than pure Python.

### Benchmarks & Track Record
* **Tetrarch:** Consistently outperforms [Tetrarch]([https://github.com](https://github.com/IchNukeDichWeg/Tetrarch)) in head-to-head FFA matches at equal time controls.
* **Fearsome Melee AI:** Capable of winning full 4-player FFA games against Fearsome-difficulty bots on Chess Melee (including comebacks from 20+ point deficits where only checkmate secures 1st place).
* **Empirical Calibration:** Tuned and backtested against a corpus of **450+ strong human games** across Rapid, Blitz, Bullet, and Hyperbullet pools.

---

## How It Works

### 1. Placement-First Evaluation (`foursight/placement.py`)
In 4-player FFA, winning by 50 points pays the exact same 1st-place finish as winning by 1, and trading pieces evenly with one opponent simply hands an advantage to the two players sitting out.
* Each active player's board state is converted into a point-equivalent **strength** combining banked points, discounted live material (`mat1.0`), piece development (`dev0.3`), check penalties, and optional endgame/king-cover terms.
* Strengths are mapped through a **pairwise Bradley-Terry logistic model** (`temp14`) to compute the probability that player j finishes ahead of player i:
  \[P(j \text{ ahead of } i) = \frac{1}{1 + \exp\left(-\frac{\text{strength}_j - \text{strength}_i}{T}\right)}\]
* The search maximizes \(-\mathbb{E}[\text{place}_i]\), naturally adapting strategy—playing solidly when protecting a lead, or hunting checkmate (`+20` bonus) when trailing in a 1v1 endgame.

### 2. Multi-Agent Search & Quiescence (`foursight/search.py`)
* **Multi-Player Quiescence:** Passing in a 4-player tree cannot stop tactical resolution because a piece ignored by Player 2 can still be captured by Player 3 or 4. `quiesce()` requires `active_players - 1` consecutive passes before standing pat, while modeling `most_threatened` escape assumptions (`qevade`).
* **Exact 2-Player Pruning (`CUT_SUM`):** Once two players remain and utilities sum to the two-player constant (`-3.0`), the search dynamically enables exact alpha-beta cutoffs.
* **Blunder & Exposure Filtering:** Static exchange evaluation (`exchange_loss`) prunes obvious one-move blunders and penalizes leaving pieces newly exposed (`savethreat`).

### 3. Python + Rust Hybrid Architecture (`foursight/native.py`, `native/`)
* Prototyping, arena harnesses, and statistical backtests live in clean Python.
* The hot path—Zobrist board state, 14×14 ray-based move generation, exchange evaluation, move ordering, quiescence, and iterative-deepening search—is ported to a zero-dependency **Rust `ctypes` library**, verified bit-for-bit against the Python reference across hundreds of thousands of positions (~41x search speedup, ~70x `perft` speedup).

---

## Quick Start

### Prerequisites
* **Python 3.10+** (CPython or PyPy)
* **Rust toolchain (`cargo`)** to compile the native search library

### 1. Build the Native Rust Core
```bash
cd native
cargo build --release
cd ..
```
*(On Windows, copy `native/target/release/foursight_native.dll` into `native/lib/` if needed, or let `foursight/native.py` load it directly from `target/release/`.)*

### 2. Play or Run an Arena Match
```bash
# Play a human vs. 3 FourSight bots in the terminal
python tools/play.py --players human,placement:auto,placement:auto,placement:auto

# List all available engine specs and personalities
python tools/play.py --list

# Run an automated 4-player arena match
python tools/arena.py --players placement:auto,placement:auto,greedy,random --games 20
```

### 3. Run the Test Suite & Parity Checks
```bash
pytest
python tools/native_check_m3.py
```

---

## Common Engine Spec Tokens

FourSight bots are configured via colon-separated spec strings (parsed in `foursight/botspecs.py`):

| Token | Description |
| :--- | :--- |
| `placement:auto` | Default competitive engine (`mat1.0:temp14:tm2:book:qevade:savenew:bud2` + Rust core) |
| `mt<sec>` | Fixed search time per move in seconds (e.g., `mt1`, `mt5`, `mt10`) |
| `mind<N>` | Minimum iterative-deepening depth before time-prediction stops (e.g., `mind5`) |
| `nobook` | Disable the human opening book prior |
| `noclaim` | Assume opponents do not claim wins at a 21+ point lead (useful for Melee bots) |
| `exactend` | Score terminal 1-player-left states by exact final ranking + faster-mate tie-break |
| `fastwin` / `margin` | Prefer forced wins found at shallower depths while minimizing exposed material |
| `kc<W>` | Enable king-cover strength weight (e.g., `kc3`) |
| `oppm` / `oppm2` | Rescore root replies using a calibrated conditional-logit human move model |
| `nonative` | Force the pure-Python search implementation |

---

## Project Layout

```text
foursight/          Core engine package (rules, movegen, placement eval, search, native bridge)
native/             Rust crate implementing the fast board, rules, and search core
tools/              CLI runners (play, arena, live site driver, A/B harnesses, backtests, audits)
tests/              Unit, rules, replay, and Python-vs-Rust equivalence tests
books/              Opening book data and filtered FEN4 start positions
```

---

## Contributing & Ideas Welcome

If you found this repo from YouTube or GitHub and want to experiment, PRs, issues, and tuning ideas are welcome! Current areas of exploration include:
* **Endgame conversion & king-boxing heuristics** (improving mate conversion when ahead or trailing in 1v1s).
* **King safety & opponent modeling** (testing `kc3` and pair-history / across-player alliance features in `oppm2`).
* **Search & move-ordering improvements** to push deeper into 5–7 ply multi-agent tactics.
