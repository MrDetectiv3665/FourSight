//! Milestone M3: the search (foursight/search.py: search, play_and_search,
//! quiesce, quiesce_evasions; treerules.py: chance nodes for walking kings;
//! transposition.py) for the default `placement:auto` settings.

use super::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

pub struct Timeout;
type R = Result<Val, Timeout>;

// With two players left the totals sum to -3 plus a hair (search.CUT_SUM).
const CUT_SUM: f64 = -3.0 + 0.002;

// ordering.py (search.py constants) for quiescence evasions
const CAPTURE_VALUES: [i32; 7] = [100, 300, 500, 500, 900, 2000, 400];
const MATERIAL_VALUES: [i32; 7] = [100, 300, 500, 500, 900, 100000, 900];

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub nodes: i64,
    pub evals: i64,
    pub tt_hits: i64,
    pub tt_stores: i64,
    pub pruned: i64,
    pub max_depth: i64,
}

#[derive(Clone)]
pub struct SearchCfg {
    pub beam: usize, // 0 = all moves
    /// beam per ply below the root (Game.beam_schedule): schedule[k] for the
    /// nodes k+1 plies below it, the last entry for all deeper ones. Empty =
    /// the fixed `beam`. Ignored when `beam` is 0.
    pub schedule: Vec<usize>,
    /// Put the best move the table remembers for a node (from an earlier,
    /// shallower search of it) first before the beam cuts the move list.
    /// Native only (the Python search has no counterpart). Off by default.
    pub tt_move: bool,
    /// Exchanges count only legal captures (Game.legal_exchange, token `legalx`).
    pub legal_exch: bool,
    /// Two-player root pruning (experimental, off by default): score_root
    /// gives each root move after the first the cutoff `CUT_SUM - best`
    /// already used at inner nodes, so a move that cannot beat the best so far
    /// is cut off and flagged not exact (`Search.root_exact`): its number is
    /// the score of the refuting reply found, which is not a bound on its own
    /// (the max-n reply that maximises the opponent's score can leave `me` a
    /// little more); what is known is that its exact score is at most
    /// `best - 0.001` of the moment, so below the best exact score.
    /// Only in a genuinely two-player position (see score_root).
    pub root_prune: bool,
    pub q_depth: i32,
    pub q_breadth: usize,
    pub prune: bool,
    pub escape: bool,
    pub q_evade: bool,
    pub cut_enabled: bool,
    pub repeat_penalty: f64,
}

impl Default for SearchCfg {
    fn default() -> SearchCfg {
        SearchCfg {
            beam: 8, schedule: Vec::new(), tt_move: false, legal_exch: false, root_prune: false, q_depth: 2, q_breadth: 3, prune: true, escape: true,
            q_evade: true, cut_enabled: true, repeat_penalty: 0.03,
        }
    }
}

#[derive(Default)]
pub struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u64);
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
pub struct TtKey {
    hash: u64,
    points: [i32; 4],
    active: u8,
    walking: u8,
}

pub struct Search {
    pub cfg: SearchCfg,
    pub tt: FxMap<TtKey, (i32, Val)>,
    pub stats: Stats,
    pub deadline: Option<Instant>,
    /// best move remembered per node (cfg.tt_move)
    pub ttmove: FxMap<TtKey, Mv>,
    /// set by search_moves just before it returns: the move that gave `best`
    pub best_mv: Option<Mv>,
    /// hist.len() at the root of the search (score_root sets it)
    pub root_len: usize,
    /// set to search_moves' `cut` at the end of a node: the value it returned
    /// is only a bound. score_root clears it before each root move.
    pub last_cut: bool,
    /// score_root: per move, true when the score is the exact search value,
    /// false when the move was cut off (see SearchCfg.root_prune).
    pub root_exact: Vec<bool>,
}

impl Search {
    pub fn new() -> Search {
        Search { cfg: SearchCfg::default(), tt: FxMap::default(), stats: Stats::default(), deadline: None, ttmove: FxMap::default(), best_mv: None, root_len: 0, last_cut: false, root_exact: Vec::new() }
    }
}

fn walkers_between(g: &Game, previous: u8, new: u8) -> Vec<u8> {
    let mut out = Vec::new();
    for step in 1..=4u8 {
        let c = (previous + step) % 4;
        if c == new && g.is_active(c) {
            break;
        }
        if g.pos.walking[c as usize] {
            out.push(c);
        }
    }
    out
}

fn average(vals: &[Val], mode: i32) -> Val {
    if vals.len() == 1 {
        return vals[0];
    }
    let mut tot = [0.0; 4];
    for c in 0..4 {
        let xs: Vec<f64> = vals.iter().map(|v| v.tot[c]).collect();
        tot[c] = psum(&xs, mode) / vals.len() as f64;
    }
    Val { place: [0.0; 4], pts: [0.0; 4], tot }
}

impl Game {
    fn any_walking(&self) -> bool {
        self.pos.walking.iter().any(|&w| w)
    }

    fn check_deadline(&self) -> Result<(), Timeout> {
        if let Some(d) = self.s.deadline {
            if self.s.stats.nodes & 63 == 0 && Instant::now() > d {
                return Err(Timeout);
            }
        }
        Ok(())
    }

    fn tt_key(&self) -> TtKey {
        TtKey { hash: self.pos.hash, points: self.points, active: self.active, walking: self.walking_mask() }
    }

    // ---------------------------------------------------------- quiescence

    pub fn quiesce(&mut self, plies: i32, passes: u32) -> R {
        self.s.stats.nodes += 1;
        self.check_deadline()?;
        if plies <= 0 || passes >= (self.n_active().saturating_sub(1)).max(1) {
            self.s.stats.evals += 1;
            return Ok(self.evaluate_leaf());
        }
        let mover = self.pos.turn;
        if self.s.cfg.q_evade && self.pos.in_check(mover) {
            return self.quiesce_evasions(plies, mover);
        }
        let captures = self.quick_captures(mover, self.s.cfg.q_breadth);
        if captures.is_empty() && !self.pos.has_legal(mover) {
            self.s.stats.evals += 1;
            return Ok(self.evaluate_dead_end());
        }
        let saved_turn = self.pos.turn;
        let saved_hash = self.pos.hash;
        let runner = if self.s.cfg.escape { self.most_threatened(mover) } else { None };
        let mut added: Option<u8> = None;
        if let Some(rs) = runner {
            let id = self.pos.cell[rs].id;
            if self.escaped & (1u64 << id) == 0 {
                self.escaped |= 1u64 << id;
                added = Some(id);
            }
        }
        self.next_turn();
        let r = self.quiesce(plies, passes + 1);
        self.pos.turn = saved_turn;
        self.pos.hash = saved_hash;
        if let Some(id) = added {
            self.escaped &= !(1u64 << id);
        }
        let mut best = r?;
        let mut best_score = best.tot[mover as usize];
        for mv in captures {
            self.make(mv);
            let r = self.after_capture(mover, plies);
            self.undo();
            let position = r?;
            let score = position.tot[mover as usize];
            if score > best_score {
                best = position;
                best_score = score;
            }
        }
        Ok(best)
    }

    fn after_capture(&mut self, mover: u8, plies: i32) -> R {
        let mated = self.mated_by_last_move(mover);
        if mated != 0 {
            self.s.stats.evals += 1;
            return Ok(self.evaluate_mate(mover, mated));
        }
        self.next_turn();
        self.quiesce(plies - 1, 0)
    }

    fn quiesce_evasions(&mut self, plies: i32, mover: u8) -> R {
        let mut moves = Vec::new();
        self.pos.legal(mover, &mut moves);
        if moves.is_empty() {
            self.s.stats.evals += 1;
            return Ok(self.evaluate_dead_end());
        }
        moves.sort_by_key(order::sort_key);
        let mut scored: Vec<(Mv, i64)> = moves
            .iter()
            .map(|&m| {
                let mut s: i64 = if m.promo { 100000 } else { 0 };
                if m.cap != NONE {
                    let v = self.pos.cell[m.cap as usize];
                    s += if v.zombie {
                        20
                    } else {
                        11 * CAPTURE_VALUES[v.kind as usize] as i64
                            - MATERIAL_VALUES[self.pos.cell[m.from as usize].kind as usize] as i64
                    };
                }
                (m, s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.cmp(&a.1));
        let mut best: Option<Val> = None;
        let mut best_score = f64::NEG_INFINITY;
        for (mv, _) in scored {
            self.make(mv);
            let r = self.after_capture(mover, plies);
            self.undo();
            let position = r?;
            let score = position.tot[mover as usize];
            if best.is_none() || score > best_score {
                best = Some(position);
                best_score = score;
            }
        }
        Ok(best.unwrap())
    }

    // ------------------------------------------------------------- search

    /// play_and_search: None = pruned as a blunder.
    pub fn play_and_search(&mut self, mv: Mv, depth: i32, prune: bool, cut: Option<f64>) -> Result<Option<Val>, Timeout> {
        let mover = self.pos.cell[mv.from as usize].color;
        let rules = self.cfg.rules;
        self.make(mv);
        if prune
            && (self.is_obvious_blunder() || self.leaves_piece_hanging_new())
            && self.mated_by_last_move(mover) == 0
        {
            self.s.stats.pruned += 1;
            self.undo();
            return Ok(None);
        }
        let saved = if rules {
            let l = self.hist.last().unwrap();
            let (cap, kind) = (l.u.captured, l.u.piece.kind);
            Some(self.step_counters(cap, mover, kind))
        } else {
            None
        };
        let r = self.after_made(mover, depth, cut);
        if let Some(s) = saved {
            self.restore_counters(s);
        }
        self.undo();
        r.map(Some)
    }

    fn after_made(&mut self, mover: u8, depth: i32, cut: Option<f64>) -> R {
        let rules = self.cfg.rules;
        let mated = self.mated_by_last_move(mover);
        if mated != 0 {
            self.s.stats.evals += 1;
            return Ok(self.evaluate_mate(mover, mated));
        }
        if rules && self.no_progress() {
            self.s.stats.evals += 1;
            return Ok(self.draw_position());
        }
        self.next_turn();
        let walkers = if rules && self.any_walking() { self.walkers_mated_by_last_move(mover) } else { 0 };
        if walkers != 0 {
            let wk = self.params.checkmate_points;
            let n = walkers.count_ones() as i32;
            let saved_walking = self.pos.walking;
            for c in 0..4 {
                if walkers & (1 << c) != 0 {
                    self.pos.walking[c] = false;
                }
            }
            self.points[mover as usize] += wk * n;
            let r = if self.any_walking() { self.after_move(mover, depth) } else { self.search(depth, cut) };
            self.pos.walking = saved_walking;
            self.points[mover as usize] -= wk * n;
            return r;
        }
        if rules && self.any_walking() {
            return self.after_move(mover, depth);
        }
        self.search(depth, cut)
    }

    // walking kings: chance nodes (treerules.after_move / _walk)

    fn after_move(&mut self, previous: u8, depth: i32) -> R {
        let walkers = if self.cfg.walking_kings_move {
            walkers_between(self, previous, self.pos.turn)
        } else {
            Vec::new()
        };
        if walkers.is_empty() {
            return self.search(depth, None);
        }
        self.walk(&walkers, depth)
    }

    fn go_on(&mut self, rest: &[u8], depth: i32) -> R {
        if !rest.is_empty() {
            return self.walk(rest, depth);
        }
        self.search(depth, None)
    }

    fn walk(&mut self, queue: &[u8], depth: i32) -> R {
        let walker = queue[0];
        let rest = &queue[1..];
        let target = self.pos.turn;
        let mut moves = Vec::new();
        self.pos.walking_king_moves(walker, &mut moves);
        if moves.is_empty() {
            return self.walker_out(walker, rest, depth);
        }
        let mut values = Vec::with_capacity(moves.len());
        for mv in moves {
            self.set_turn(walker);
            self.make(mv);
            // a walking king scores nothing
            let gained = self.hist.last().unwrap().gained;
            self.points[walker as usize] -= gained;
            self.hist.last_mut().unwrap().gained = 0;
            self.set_turn(target);
            let r = self.go_on(rest, depth);
            self.set_turn(walker);
            self.undo();
            self.set_turn(target);
            values.push(r?);
        }
        Ok(average(&values, self.params.sum_mode))
    }

    fn walker_out(&mut self, walker: u8, rest: &[u8], depth: i32) -> R {
        let mut bonus = [0i32; 4];
        if !self.pos.in_check(walker) {
            let n = self.n_active() as i32;
            let each = (self.cfg.walking_pool + n - 1) / n;
            for c in 0..4u8 {
                if self.is_active(c) {
                    bonus[c as usize] = each;
                }
            }
        }
        for c in 0..4 {
            self.points[c] += bonus[c];
        }
        self.pos.walking[walker as usize] = false;
        let r = self.go_on(rest, depth);
        self.pos.walking[walker as usize] = true;
        for c in 0..4 {
            self.points[c] -= bonus[c];
        }
        r
    }

    pub fn search(&mut self, depth: i32, cutoff: Option<f64>) -> R {
        self.s.stats.nodes += 1;
        self.check_deadline()?;
        let rules = self.cfg.rules;
        let mut volatile = false;
        let mut rep_key = None;
        let mut seen = 0u32;
        if rules {
            let rk = self.rep_key();
            seen = self.rep.get(&rk).copied().unwrap_or(0) + 1;
            if self.cfg.rep_limit != 0 && seen as i32 >= self.cfg.rep_limit {
                self.s.stats.evals += 1;
                return Ok(self.draw_position());
            }
            volatile = seen >= 2
                || (self.cfg.no_progress_limit != 0
                    && self.anchor >= 0
                    && self.anchor_count + depth >= self.cfg.no_progress_limit);
            rep_key = Some(rk);
        }
        let key = self.tt_key();
        if !volatile {
            if let Some(&(d, v)) = self.s.tt.get(&key) {
                if d >= depth {
                    self.s.stats.tt_hits += 1;
                    return Ok(v);
                }
            }
        }
        self.s.stats.max_depth = self.s.stats.max_depth.max(depth as i64);

        if depth == 0 {
            let mut position = if self.s.cfg.q_depth > 0 {
                self.quiesce(self.s.cfg.q_depth, 0)?
            } else {
                self.s.stats.evals += 1;
                self.evaluate_leaf()
            };
            if rules && rep_key.is_some() && seen >= 2 && self.s.cfg.repeat_penalty != 0.0 {
                position = position.penalized(self.s.cfg.repeat_penalty);
            }
            return Ok(position);
        }

        let current = self.pos.turn;
        let mut moves = Vec::new();
        self.pos.legal(current, &mut moves);
        if moves.is_empty() {
            self.s.stats.evals += 1;
            return Ok(self.evaluate_dead_end());
        }
        self.order_tiered(&mut moves);
        if self.s.cfg.tt_move && !volatile {
            if let Some(&m) = self.s.ttmove.get(&key) {
                if let Some(i) = moves.iter().position(|x| *x == m) {
                    if i > 0 {
                        let mv = moves.remove(i);
                        moves.insert(0, mv);
                    }
                }
            }
        }
        if self.s.cfg.beam != 0 {
            let mut beam = self.s.cfg.beam;
            let sched = &self.s.cfg.schedule;
            if !sched.is_empty() {
                let level = self.hist.len().saturating_sub(self.s.root_len + 1);
                beam = sched[level.min(sched.len() - 1)];
            }
            moves.truncate(beam);
        }

        let can_cut = self.s.cfg.cut_enabled && !self.any_walking() && self.n_active() == 2;
        if rules && self.claim_extra().is_some() {
            let e = self.claim_extra().unwrap();
            return Ok(self.final_position(&e));
        }
        if let Some(rk) = rep_key {
            self.rep.insert(rk, seen);
        }
        let prune = self.s.cfg.prune && !self.pos.in_check(current);
        let r = self.search_moves(&moves, depth, prune, can_cut, cutoff, current);
        if let Some(rk) = rep_key {
            if seen > 1 {
                self.rep.insert(rk, seen - 1);
            } else {
                self.rep.remove(&rk);
            }
        }
        let (best, cut) = r?;
        self.s.last_cut = cut;
        if self.s.cfg.tt_move && !volatile {
            if let Some(m) = self.s.best_mv {
                self.s.ttmove.insert(key, m);
            }
        }
        if !volatile && !cut {
            let replace = match self.s.tt.get(&key) {
                Some(&(d, _)) => d <= depth,
                None => true,
            };
            if replace {
                self.s.tt.insert(key, (depth, best));
            }
            self.s.stats.tt_stores += 1;
        }
        Ok(best)
    }

    fn search_moves(
        &mut self, moves: &[Mv], depth: i32, prune: bool, can_cut: bool, cutoff: Option<f64>, current: u8,
    ) -> Result<(Val, bool), Timeout> {
        let mut best: Option<Val> = None;
        let mut best_mv: Option<Mv> = None;
        let mut best_score = f64::NEG_INFINITY;
        let mut skipped: Vec<Mv> = Vec::new();
        for &mv in moves {
            let cut_arg = if can_cut && best_score > f64::NEG_INFINITY { Some(CUT_SUM - best_score) } else { None };
            let r = self.play_and_search(mv, depth - 1, prune, cut_arg)?;
            let position = match r {
                None => {
                    skipped.push(mv);
                    continue;
                }
                Some(p) => p,
            };
            let score = position.tot[current as usize];
            if score > best_score {
                best_score = score;
                best = Some(position);
                best_mv = Some(mv);
                if let Some(c) = cutoff {
                    if best_score >= c {
                        self.s.best_mv = best_mv;
                        return Ok((best.unwrap(), true));
                    }
                }
            }
        }
        if best.is_none() {
            for mv in skipped {
                let position = self.play_and_search(mv, depth - 1, false, None)?.unwrap();
                let score = position.tot[current as usize];
                if score > best_score {
                    best_score = score;
                    best = Some(position);
                    best_mv = Some(mv);
                }
            }
        }
        self.s.best_mv = best_mv;
        Ok((best.unwrap(), false))
    }

    /// arena._score_root: the score for the mover of each root move.
    ///
    /// With cfg.root_prune, in a genuinely two-player position (cut_enabled,
    /// no walking king, exactly two active players: the test inner nodes use),
    /// each move after the first exact one is searched with the cutoff
    /// `CUT_SUM - best`. A move whose reply refutes it past that comes back
    /// flagged (`root_exact[i]` false) with the refuting reply's score; its
    /// exact score would be below the best exact one by at least 0.001. The
    /// best score and every move that could still tie or beat it stay exact.
    /// A blunder (-inf) counts as exact.
    pub fn score_root(&mut self, moves: &[Mv], depth: i32) -> Result<Vec<f64>, Timeout> {
        let me = self.pos.turn;
        self.s.root_len = self.hist.len();
        let prune = self.s.cfg.prune && !self.pos.in_check(me);
        let bounded = self.s.cfg.root_prune && self.s.cfg.cut_enabled && !self.any_walking() && self.n_active() == 2;
        let mut scores = Vec::with_capacity(moves.len());
        let mut exact = Vec::with_capacity(moves.len());
        let mut best = f64::NEG_INFINITY;
        for &mv in moves {
            let cut = if bounded && best > f64::NEG_INFINITY { Some(CUT_SUM - best) } else { None };
            self.s.last_cut = false;
            match self.play_and_search(mv, (depth - 1).max(0), prune, cut)? {
                None => {
                    scores.push(f64::NEG_INFINITY);
                    exact.push(true);
                }
                Some(p) => {
                    let sc = p.tot[me as usize];
                    let is_exact = !(cut.is_some() && self.s.last_cut);
                    if is_exact && sc > best {
                        best = sc;
                    }
                    scores.push(sc);
                    exact.push(is_exact);
                }
            }
        }
        if prune && scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max) == f64::NEG_INFINITY {
            scores.clear();
            exact.clear();
            for &mv in moves {
                let p = self.play_and_search(mv, (depth - 1).max(0), false, None)?.unwrap();
                scores.push(p.tot[me as usize]);
                exact.push(true);
            }
        }
        self.s.root_exact = exact;
        Ok(scores)
    }

    /// Values of the opponent's replies after the root move `mv`, for the
    /// opponent-model option: for each reply in `replies` (the legal replies of
    /// the player who moves next, supplied by the caller), the full max-n value
    /// after it searched `depth` more plies (as the normal search would) and
    /// the mover's score after a 1-ply look (the "shallow" score the model
    /// reads). Returns None when the position after `mv` is not an ordinary
    /// node (mate, no-progress draw, walking kings, a claim): the caller then
    /// keeps the normal score. A reply the blunder test prunes gets a value of
    /// minus infinity for its mover.
    pub fn reply_values(
        &mut self, mv: Mv, replies: &[Mv], depth: i32, deep_n: usize,
    ) -> Result<Option<Vec<([f64; 4], f64)>>, Timeout> {
        let mover = self.pos.cell[mv.from as usize].color;
        let rules = self.cfg.rules;
        self.make(mv);
        let saved = if rules {
            let l = self.hist.last().unwrap();
            let (cap, kind) = (l.u.captured, l.u.piece.kind);
            Some(self.step_counters(cap, mover, kind))
        } else {
            None
        };
        let r = self.reply_values_inner(mover, replies, depth, deep_n);
        if let Some(s) = saved {
            self.restore_counters(s);
        }
        self.undo();
        r
    }

    fn reply_values_inner(
        &mut self, mover: u8, replies: &[Mv], depth: i32, deep_n: usize,
    ) -> Result<Option<Vec<([f64; 4], f64)>>, Timeout> {
        let rules = self.cfg.rules;
        if self.mated_by_last_move(mover) != 0 {
            return Ok(None);
        }
        if rules && self.no_progress() {
            return Ok(None);
        }
        self.next_turn();
        if rules && self.any_walking() {
            return Ok(None);
        }
        if rules && self.claim_extra().is_some() {
            return Ok(None);
        }
        let current = self.pos.turn;
        let prune = self.s.cfg.prune && !self.pos.in_check(current);
        let mut out = Vec::with_capacity(replies.len());
        for (i, &rep) in replies.iter().enumerate() {
            // the shallow score is what score_root(depth 2) gives the replier
            let shallow = self.play_and_search(rep, 1, prune, None)?;
            let sh = shallow.map(|v| v.tot[current as usize]).unwrap_or(f64::NEG_INFINITY);
            let mut t = [0.0f64; 4];
            if i < deep_n {
                match self.play_and_search(rep, depth.max(0), prune, None)? {
                    Some(d) => t = d.tot,
                    None => t[current as usize] = f64::NEG_INFINITY,
                }
            } else {
                t[current as usize] = f64::NAN; // not searched deeply: the beam
            }
            out.push((t, sh));
        }
        Ok(Some(out))
    }
}
