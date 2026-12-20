//! Milestone M1: the game state around the board and the rules the search
//! tree sees (foursight/game.py, treerules.py, draws.py, scoring.py and the
//! mate / walking-king parts of search.py).
//!
//! A `Game` is a `Pos` plus points, who is still playing, who walks, the
//! 50-move counter and the history of the moves made, so the same calls
//! can be made and taken back as in Python. Everything here is checked
//! against the Python functions by tools/native_check_m1.py.

use super::*;
use std::collections::HashMap;

mod eval;
mod order;
mod search;
mod tactics;
use eval::*;
use search::*;

struct GUndo {
    u: Undo,
    gained: i32,
    prev_turn: u8,
}

#[derive(Clone)]
struct Config {
    rep_limit: i32,
    no_progress_limit: i32,
    claim_lead: i32,
    /// -1: any player may claim the win in the tree; else only this colour
    /// (spec `noclaim`, set by fs_set_claim_only AFTER fs_set_config)
    claim_only: i32,
    live_king_points: i32,
    draw_points: i32,
    walking_pool: i32,
    walking_kings_move: bool,
    insufficient_draw: bool,
    rules: bool,
    // [double, triple][non-queen, queen]
    check_pts: [[i32; 2]; 2],
    cap_pts: [i32; 7],
}

impl Default for Config {
    fn default() -> Config {
        Config {
            rep_limit: 3,
            no_progress_limit: 50,
            claim_lead: 21,
            claim_only: -1,
            live_king_points: 20,
            draw_points: 10,
            walking_pool: 20,
            walking_kings_move: true,
            insufficient_draw: true,
            rules: true,
            check_pts: [[1, 1], [5, 5]],
            cap_pts: [1, 3, 5, 5, 9, 20, 1],
        }
    }
}

struct Game {
    pos: Pos,
    points: [i32; 4],
    active: u8, // bit mask of the colours still playing
    anchor: i8, // colour whose turns count for the 50-move rule, -1 = none
    anchor_count: i32,
    cfg: Config,
    params: Params,
    s: Search,
    prune_min_loss: i32,
    hist: Vec<GUndo>,
    rep: HashMap<(u64, u8, u8), u32>,
    escaped: u64, // piece ids assumed to have run away (quiescence)
}


fn exact_places(p: &[i32; 4]) -> [f64; 4] {
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&c| -p[c]); // stable, like Python's sorted
    let mut places = [0.0f64; 4];
    let mut i = 0;
    while i < 4 {
        let mut j = i;
        while j < 4 && p[order[j]] == p[order[i]] {
            j += 1;
        }
        for k in i..j {
            places[order[k]] = (i + 1 + j) as f64 / 2.0;
        }
        i = j;
    }
    places
}

impl Pos {
    /// is_square_attacked(board, square, attacker_color): any live piece of
    /// `attacker` attacks `s`. Quirk kept: a piece that is not a pawn does
    /// not attack a square holding its own side's piece.
    fn attacked_by_color(&self, s: usize, attacker: u8) -> bool {
        let g = geo();
        for &src in g.pawn_src[attacker as usize][s].iter() {
            let p = &self.cell[src as usize];
            if p.color == attacker && p.kind == PAWN && !p.zombie {
                return true;
            }
        }
        if self.cell[s].color == attacker {
            return false;
        }
        for &src in g.knight[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == attacker && p.kind == KNIGHT && !p.zombie {
                return true;
            }
        }
        for &src in g.king[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == attacker && p.kind == KING && !p.zombie {
                return true;
            }
        }
        for line in g.rook_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == attacker && (p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        return true;
                    }
                    break;
                }
            }
        }
        for line in g.bishop_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == attacker && (p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        return true;
                    }
                    break;
                }
            }
        }
        false
    }

    /// Does `color` have at least one legal move? (stops at the first)
    fn has_legal(&mut self, color: u8) -> bool {
        let mut tmp: Vec<Mv> = Vec::with_capacity(32);
        let has_king = self.king[color as usize] >= 0;
        let in_check = self.in_check(color);
        for s in 0..NSQ {
            let p = self.cell[s];
            if p.color != color || !p.active {
                continue;
            }
            tmp.clear();
            self.pseudo(s, &mut tmp);
            if !has_king {
                if !tmp.is_empty() {
                    return true;
                }
                continue;
            }
            let king = self.king[color as usize];

            for i in 0..tmp.len() {
                let mv = tmp[i];
                if self.surely_safe(&mv, p.kind, king, in_check) {
                    return true;
                }
                let u = self.make(mv);
                let bad = self.in_check(color)
                    || (p.kind == KING && self.next_to_walking_king(mv.to as usize, color));
                self.undo(&u);
                if !bad {
                    return true;
                }
            }
            if p.kind == KING && !in_check && !p.moved && !tmp.is_empty() {
                let mut c = Vec::new();
                self.castling(color, &mut c);
                if !c.is_empty() {
                    return true;
                }
            }
        }
        false
    }

    /// Legal steps of the walking king of `color` (treerules.walking_king_moves).
    fn walking_king_moves(&mut self, color: u8, out: &mut Vec<Mv>) {
        let k = self.king[color as usize];
        if k < 0 {
            return;
        }
        let k = k as usize;
        let g = geo();
        for &t in g.king[k].iter() {
            let t = t as usize;
            if !g.playable[t] {
                continue;
            }
            let cap = if self.cell[t].color != NONE { t as u8 } else { NONE };
            let mv = Mv { from: k as u8, to: t as u8, cap, ..Default::default() };
            let u = self.make(mv);
            let safe = !self.in_check(color);
            self.undo(&u);
            if safe {
                out.push(mv);
            }
        }
    }
}

impl Game {
    fn new() -> Game {
        Game {
            pos: Pos {
                cell: [EMPTY; NSQ],
                ep_pass: [-1; 4],
                ep_pawn: [-1; 4],
                hash: 0,
                turn: 0,
                walking: [false; 4],
                king: [-1; 4],
                next_seq: 1000,
            },
            points: [0; 4],
            active: 15,
            anchor: -1,
            anchor_count: 0,
            cfg: Config::default(),
            params: Params::default(),
            s: Search::new(),
            prune_min_loss: 2,
            hist: Vec::new(),
            rep: HashMap::new(),
            escaped: 0,
        }
    }

    fn walking_mask(&self) -> u8 {
        let mut m = 0;
        for c in 0..4 {
            if self.pos.walking[c] {
                m |= 1 << c;
            }
        }
        m
    }

    fn is_active(&self, c: u8) -> bool {
        self.active & (1 << c) != 0
    }

    fn n_active(&self) -> u32 {
        self.active.count_ones()
    }

    // ---- turn

    fn set_turn(&mut self, c: u8) {
        let k = keys();
        self.pos.hash ^= k.turn[self.pos.turn as usize];
        self.pos.turn = c;
        self.pos.hash ^= k.turn[c as usize];
    }

    /// Game.next_turn: the next colour in order that is still active.
    fn next_turn(&mut self) {
        let c = next_color(self.pos.turn, self.active);
        self.set_turn(c);
    }

    // ---- make / undo with points

    /// Points for leaving two or three opponents' kings in check.
    fn multi_check_points(&self, mover: u8, kind: u8) -> i32 {
        let mut checked = 0;
        for c in 0..4u8 {
            if c == mover || !self.is_active(c) {
                continue;
            }
            let k = self.pos.king[c as usize];
            if k >= 0 && self.pos.attacked_by_color(k as usize, mover) {
                checked += 1;
            }
        }
        if checked < 2 {
            return 0;
        }
        let row = if checked >= 3 { 1 } else { 0 };
        let queen = kind == QUEEN || kind == DQUEEN;
        self.cfg.check_pts[row][queen as usize]
    }

    fn make(&mut self, mv: Mv) -> usize {
        let mover = self.pos.cell[mv.from as usize].color;
        let prev_turn = self.pos.turn;
        let cap = if mv.cap != NONE { self.pos.cell[mv.cap as usize] } else { EMPTY };
        let mut gained = if cap.color == NONE || cap.zombie || cap.kind == KING {
            0 // a king taken is a checkmate, scored as one (placement evaluator)
        } else {
            self.cfg.cap_pts[cap.kind as usize]
        };
        let u = self.pos.make(mv);
        self.points[mover as usize] += gained;
        if self.cfg.rules {
            let kind = self.pos.cell[mv.to as usize].kind;
            let bonus = self.multi_check_points(mover, kind);
            gained += bonus;
            self.points[mover as usize] += bonus;
        }
        self.hist.push(GUndo { u, gained, prev_turn });
        self.hist.len()
    }

    fn undo(&mut self) {
        let g = self.hist.pop().unwrap();
        let k = keys();
        self.pos.hash ^= k.turn[self.pos.turn as usize];
        self.pos.turn = g.prev_turn;
        self.pos.hash ^= k.turn[g.prev_turn as usize];
        let mover = g.u.piece.color as usize;
        self.pos.undo(&g.u);
        self.points[mover] -= g.gained;
    }

    fn last_captured(&self) -> Piece {
        match self.hist.last() {
            Some(g) => g.u.captured,
            None => EMPTY,
        }
    }

    // ---- mates

    /// mated_by_last_move: the colours the move just made by `mover` has
    /// checkmated (a king taken counts), as a bit mask.
    fn mated_by_last_move(&mut self, mover: u8) -> u8 {
        let mut mated = 0u8;
        let t = self.last_captured();
        if t.color != NONE && t.kind == KING && !t.zombie && t.color != mover && self.is_active(t.color) {
            mated |= 1 << t.color;
        }
        for c in 0..4u8 {
            if !self.is_active(c) || c == mover || mated & (1 << c) != 0 {
                continue;
            }
            if self.pos.king[c as usize] >= 0 && self.pos.in_check(c) && !self.pos.has_legal(c) {
                mated |= 1 << c;
            }
        }
        mated
    }

    /// walkers_mated_by_last_move: walking kings the move just made has
    /// mated or taken, as a bit mask.
    fn walkers_mated_by_last_move(&mut self, mover: u8) -> u8 {
        let mut out = 0u8;
        if !self.pos.walking.iter().any(|&w| w) {
            return 0;
        }
        let t = self.last_captured();
        let mut moves = Vec::new();
        for c in 0..4u8 {
            if !self.pos.walking[c as usize] || c == mover {
                continue;
            }
            if t.color != NONE && t.kind == KING && t.color == c {
                out |= 1 << c;
                continue;
            }
            if self.pos.king[c as usize] >= 0 && self.pos.in_check(c) {
                moves.clear();
                self.pos.walking_king_moves(c, &mut moves);
                if moves.is_empty() {
                    out |= 1 << c;
                }
            }
        }
        out
    }

    // ---- 50-move counter

    /// step_counters for the move just made; returns the old state.
    fn step_counters(&mut self, captured: Piece, mover: u8, kind_after: u8) -> (i8, i32) {
        let saved = (self.anchor, self.anchor_count);
        if (captured.color != NONE && !captured.zombie) || kind_after == PAWN {
            self.anchor = mover as i8;
            self.anchor_count = 0;
        } else if mover as i8 == self.anchor {
            self.anchor_count += 1;
        }
        saved
    }

    fn restore_counters(&mut self, s: (i8, i32)) {
        self.anchor = s.0;
        self.anchor_count = s.1;
    }

    fn no_progress(&self) -> bool {
        self.cfg.no_progress_limit != 0
            && self.anchor >= 0
            && self.anchor_count >= self.cfg.no_progress_limit
    }

    // ---- draws and game-over positions

    fn insufficient_material(&self) -> bool {
        let mut n = 0;
        let mut first = 0u8;
        let mut knights = 0;
        for s in 0..NSQ {
            let p = &self.pos.cell[s];
            if p.color == NONE || !self.is_active(p.color) || p.kind == KING || p.zombie {
                continue;
            }
            n += 1;
            if n == 1 {
                first = p.kind;
            }
            if p.kind == KNIGHT {
                knights += 1;
            }
        }
        if n == 0 {
            return true;
        }
        if self.n_active() != 2 {
            return false;
        }
        if n == 1 {
            return first == KNIGHT || first == BISHOP;
        }
        n == 2 && knights == 2
    }

    /// final_position: (totals, exact places) with `extra` added to the points.
    fn final_totals(&self, extra: &[i32; 4]) -> ([i32; 4], [f64; 4]) {
        let mut t = [0; 4];
        for c in 0..4 {
            t[c] = self.points[c] + extra[c];
        }
        (t, exact_places(&t))
    }

    fn draw_extra(&self) -> [i32; 4] {
        let mut e = [0; 4];
        for c in 0..4u8 {
            if self.is_active(c) {
                e[c as usize] = self.cfg.draw_points;
            }
        }
        e
    }

    /// claim_position: the extra points of the position after the player to
    /// move claims the win, or None.
    fn claim_extra(&self) -> Option<[i32; 4]> {
        if self.n_active() != 2 || !self.is_active(self.pos.turn) {
            return None;
        }
        let mover = self.pos.turn as usize;
        if self.cfg.claim_only >= 0 && mover as i32 != self.cfg.claim_only {
            return None;
        }
        let mut best = i32::MIN;
        for c in 0..4 {
            if c != mover {
                best = best.max(self.points[c]);
            }
        }
        if self.points[mover] - best < self.cfg.claim_lead {
            return None;
        }
        let mut e = [0; 4];
        for c in 0..4u8 {
            if self.is_active(c) && c as usize != mover {
                e[c as usize] = self.cfg.live_king_points;
            }
        }
        Some(e)
    }

    fn rep_key(&self) -> (u64, u8, u8) {
        (self.pos.hash, self.active, self.walking_mask())
    }
}

// ------------------------------------------------------------------ FFI

fn unpack(h: &Game, from: u32, to: u32, cap: u32, flags: u32, rook: u32) -> Mv {
    let _ = h;
    Mv {
        from: from as u8,
        to: to as u8,
        cap: cap as u8,
        promo: flags & 1 != 0,
        castle: flags & 2 != 0,
        ep: flags & 4 != 0,
        rook_from: (rook & 255) as u8,
        rook_to: ((rook >> 8) & 255) as u8,
    }
}

#[no_mangle]
pub extern "C" fn fs_new() -> *mut Game {
    Box::into_raw(Box::new(Game::new()))
}

#[no_mangle]
pub extern "C" fn fs_free(h: *mut Game) {
    if !h.is_null() {
        unsafe { drop(Box::from_raw(h)) };
    }
}

/// cfg: rep_limit, no_progress_limit, claim_lead, live_king_points,
/// draw_points, walking_pool, walking_kings_move, insufficient_draw, rules,
/// check points (double non-queen, double queen, triple non-queen, triple
/// queen), capture points of the 7 kinds.
#[no_mangle]
pub extern "C" fn fs_set_config(h: *mut Game, cfg: *const i32) {
    let g = unsafe { &mut *h };
    let c = unsafe { std::slice::from_raw_parts(cfg, 20) };
    g.cfg = Config {
        rep_limit: c[0],
        no_progress_limit: c[1],
        claim_lead: c[2],
        claim_only: -1,
        live_king_points: c[3],
        draw_points: c[4],
        walking_pool: c[5],
        walking_kings_move: c[6] != 0,
        insufficient_draw: c[7] != 0,
        rules: c[8] != 0,
        check_pts: [[c[9], c[10]], [c[11], c[12]]],
        cap_pts: [c[13], c[14], c[15], c[16], c[17], c[18], c[19]],
    };
}

/// Load a position. points: 4 ints; anchor -1 for none.
#[no_mangle]
pub extern "C" fn fs_set_state(
    h: *mut Game, cells: *const u8, ep: *const i16, hash: u64, turn: u8, walking: u8,
    active: u8, points: *const i32, anchor: i32, anchor_count: i32,
) {
    let g = unsafe { &mut *h };
    g.pos = read_pos(cells, ep, hash, turn, walking);
    g.active = active;
    let p = unsafe { std::slice::from_raw_parts(points, 4) };
    g.points = [p[0], p[1], p[2], p[3]];
    g.anchor = anchor as i8;
    g.anchor_count = anchor_count;
    g.hist.clear();
    g.escaped = 0;
}

/// Make a move (as the Python Game.make_move does). Returns the history length.
#[no_mangle]
pub extern "C" fn fs_make(h: *mut Game, from: u32, to: u32, cap: u32, flags: u32, rook: u32) -> i32 {
    let g = unsafe { &mut *h };
    let mv = unpack(g, from, to, cap, flags, rook);
    g.make(mv) as i32
}

#[no_mangle]
pub extern "C" fn fs_undo(h: *mut Game) {
    unsafe { &mut *h }.undo();
}

#[no_mangle]
pub extern "C" fn fs_next_turn(h: *mut Game) {
    unsafe { &mut *h }.next_turn();
}

/// out: hash (as f64 bits are lossy, so two u32 halves), turn, 4 points,
/// anchor, anchor_count, history length.
#[no_mangle]
pub extern "C" fn fs_state(h: *mut Game, out_hash: *mut u64, out: *mut i32) {
    let g = unsafe { &*h };
    unsafe {
        *out_hash = g.pos.hash;
        *out.add(0) = g.pos.turn as i32;
        for c in 0..4 {
            *out.add(1 + c) = g.points[c];
        }
        *out.add(5) = g.anchor as i32;
        *out.add(6) = g.anchor_count;
        *out.add(7) = g.hist.len() as i32;
    }
}

#[no_mangle]
pub extern "C" fn fs_mated_by_last_move(h: *mut Game, mover: u8) -> i32 {
    unsafe { &mut *h }.mated_by_last_move(mover) as i32
}

#[no_mangle]
pub extern "C" fn fs_walkers_mated(h: *mut Game, mover: u8) -> i32 {
    unsafe { &mut *h }.walkers_mated_by_last_move(mover) as i32
}

#[no_mangle]
pub extern "C" fn fs_has_legal(h: *mut Game, color: u8) -> i32 {
    unsafe { &mut *h }.pos.has_legal(color) as i32
}

/// Walking king moves of `color`, packed from | to << 8; returns the count.
#[no_mangle]
pub extern "C" fn fs_walking_moves(h: *mut Game, color: u8, out: *mut u32, cap: usize) -> i32 {
    let g = unsafe { &mut *h };
    let mut v = Vec::new();
    g.pos.walking_king_moves(color, &mut v);
    for (i, m) in v.iter().enumerate().take(cap) {
        unsafe { *out.add(i) = m.from as u32 | (m.to as u32) << 8 };
    }
    v.len() as i32
}

#[no_mangle]
pub extern "C" fn fs_insufficient(h: *mut Game) -> i32 {
    unsafe { &*h }.insufficient_material() as i32
}

/// 50-move counter step for the last move made; returns the counter state in out[0..2].
#[no_mangle]
pub extern "C" fn fs_step_counters(h: *mut Game, out: *mut i32) -> i32 {
    let g = unsafe { &mut *h };
    let last = g.hist.last().unwrap();
    let mover = last.u.piece.color;
    let cap = last.u.captured;
    let to = last.u.mv.to as usize;
    let kind = last.u.piece.kind; // before any promotion: it moved a pawn
    let _ = to;
    g.step_counters(cap, mover, kind);
    unsafe {
        *out.add(0) = g.anchor as i32;
        *out.add(1) = g.anchor_count;
    }
    g.no_progress() as i32
}

/// kind 0 = claim, 1 = draw. out: 4 totals then 4 places. Returns 1 if it exists.
#[no_mangle]
pub extern "C" fn fs_terminal(h: *mut Game, kind: i32, out: *mut f64) -> i32 {
    let g = unsafe { &*h };
    let extra = if kind == 0 {
        match g.claim_extra() {
            Some(e) => e,
            None => return 0,
        }
    } else {
        g.draw_extra()
    };
    let (t, p) = g.final_totals(&extra);
    for c in 0..4 {
        unsafe {
            *out.add(c) = t[c] as f64;
            *out.add(4 + c) = p[c];
        }
    }
    1
}

#[no_mangle]
pub extern "C" fn fs_set_counters(h: *mut Game, anchor: i32, count: i32) {
    let g = unsafe { &mut *h };
    g.anchor = anchor as i8;
    g.anchor_count = count;
}

/// The board as the 4 bytes per square of fs_set_state (colour, kind,
/// flags, id), then ep (4 x 2 int16 as bytes are not used: see fs_dump_ep).
#[no_mangle]
pub extern "C" fn fs_dump(h: *mut Game, out: *mut u8) {
    let g = unsafe { &*h };
    for s in 0..NSQ {
        let p = &g.pos.cell[s];
        let flags = (p.moved as u8) | (p.zombie as u8) << 1 | (p.promoted as u8) << 2 | (p.active as u8) << 3;
        unsafe {
            *out.add(s * 4) = p.color;
            *out.add(s * 4 + 1) = if p.color == NONE { 0 } else { p.kind };
            *out.add(s * 4 + 2) = if p.color == NONE { 0 } else { flags };
            *out.add(s * 4 + 3) = if p.color == NONE { 0 } else { p.id };
        }
    }
}

#[no_mangle]
pub extern "C" fn fs_dump_ep(h: *mut Game, out: *mut i16) {
    let g = unsafe { &*h };
    for c in 0..4 {
        unsafe {
            *out.add(c * 2) = g.pos.ep_pass[c];
            *out.add(c * 2 + 1) = g.pos.ep_pawn[c];
        }
    }
}

/// params: temperature, material_weight, development_weight, check_penalty,
/// mating_weight, checkmate_points, stalemate_points, sum_mode.
#[no_mangle]
pub extern "C" fn fs_set_params(h: *mut Game, p: *const f64) {
    let g = unsafe { &mut *h };
    let p = unsafe { std::slice::from_raw_parts(p, 8) };
    g.params = Params {
        temperature: p[0],
        material_weight: p[1],
        development_weight: p[2],
        check_penalty: p[3],
        mating_weight: p[4],
        checkmate_points: p[5] as i32,
        stalemate_points: p[6] as i32,
        sum_mode: p[7] as i32,
        exact_end: false,
        pawn_weight: 0.0,
    };
}

/// Evaluations, for checking: what = 0 leaf, 1 stand, 2 mate (a = mover, b = mated mask),
/// 3 dead end, 4 draw position, 5 evaluate_placement(extra = out[..4] on input, a = out mask).
/// Writes the utilities of the four colours to out[0..4], places to out[4..8].
#[no_mangle]
pub extern "C" fn fs_eval(h: *mut Game, what: i32, a: i32, b: i32, extra: *const i32, out: *mut f64) {
    let g = unsafe { &*h };
    let e = unsafe { std::slice::from_raw_parts(extra, 4) };
    let e = [e[0], e[1], e[2], e[3]];
    let v = match what {
        0 => g.evaluate_leaf(),
        1 => g.stand(),
        2 => g.evaluate_mate(a as u8, b as u8),
        3 => g.evaluate_dead_end(),
        4 => g.draw_position(),
        _ => g.evaluate_placement(&e, a as u8),
    };
    for c in 0..4 {
        unsafe {
            *out.add(c) = v.tot[c];
            *out.add(4 + c) = v.place[c];
        }
    }
}

/// Tactical tests, for checking. what = 0 exchange_loss of the piece on
/// square a (b unused), 1 is_obvious_blunder of the last move made,
/// 2 leaves_piece_hanging(new_only) of the last move made, 3 most_threatened
/// of colour a (returns the square or -1).
#[no_mangle]
pub extern "C" fn fs_tactics(h: *mut Game, what: i32, a: i32) -> i32 {
    let g = unsafe { &mut *h };
    match what {
        0 => {
            let p = g.pos.cell[a as usize];
            g.exchange_loss(a as usize, p.id, p.kind, p.color)
        }
        1 => g.is_obvious_blunder() as i32,
        2 => g.leaves_piece_hanging_new() as i32,
        _ => g.most_threatened(a as u8).map_or(-1, |s| s as i32),
    }
}

#[no_mangle]
pub extern "C" fn fs_set_escaped(h: *mut Game, mask: u64) {
    unsafe { &mut *h }.escaped = mask;
}

fn pack_mv(m: &Mv) -> u32 {
    m.from as u32 | (m.to as u32) << 8 | (m.promo as u32) << 16 | (m.castle as u32) << 17 | (m.ep as u32) << 18
}

/// The legal moves of the player to move in tiered order, packed like
/// fs_legal, with their scores. Returns the count.
#[no_mangle]
pub extern "C" fn fs_order_tiered(h: *mut Game, out: *mut u32, scores: *mut f64, cap: usize) -> i32 {
    let g = unsafe { &mut *h };
    let mut moves = Vec::new();
    let color = g.pos.turn;
    g.pos.legal(color, &mut moves);
    let sc = g.order_tiered(&mut moves);
    for (i, m) in moves.iter().enumerate().take(cap) {
        unsafe {
            *out.add(i) = pack_mv(m);
            *scores.add(i) = sc[i];
        }
    }
    moves.len() as i32
}

/// quick_captures of `color` (best first), packed; returns the count.
#[no_mangle]
pub extern "C" fn fs_quick_captures(h: *mut Game, color: u8, breadth: usize, out: *mut u32, cap: usize) -> i32 {
    let g = unsafe { &mut *h };
    let v = g.quick_captures(color, breadth);
    for (i, m) in v.iter().enumerate().take(cap) {
        unsafe { *out.add(i) = pack_mv(m) };
    }
    v.len() as i32
}

/// ints: beam (0 = all), q_depth, q_breadth, prune, escape, q_evade, cut_enabled;
/// repeat_penalty.
#[no_mangle]
pub extern "C" fn fs_set_search(h: *mut Game, ints: *const i32, repeat_penalty: f64) {
    let g = unsafe { &mut *h };
    let v = unsafe { std::slice::from_raw_parts(ints, 7) };
    g.s.cfg = SearchCfg {
        beam: v[0] as usize, schedule: Vec::new(), tt_move: false, legal_exch: false, root_prune: false, q_depth: v[1], q_breadth: v[2] as usize, prune: v[3] != 0,
        escape: v[4] != 0, q_evade: v[5] != 0, cut_enabled: v[6] != 0, repeat_penalty,
    };
}

/// Beam per ply below the root (Game.beam_schedule); n = 0 clears it.
/// Call after fs_set_search, which resets it.
#[no_mangle]
pub extern "C" fn fs_set_schedule(h: *mut Game, n: usize, beams: *const i32) {
    let g = unsafe { &mut *h };
    g.s.cfg.schedule = if n == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(beams, n) }.iter().map(|&b| b.max(0) as usize).collect()
    };
}

/// Order each node's remembered best move first before the beam (native only,
/// off by default). Call after fs_set_search, which resets it.
/// Two-player root pruning on/off (SearchCfg.root_prune); fs_set_search resets it.
#[no_mangle]
pub extern "C" fn fs_set_rootprune(h: *mut Game, on: i32) {
    let g = unsafe { &mut *h };
    g.s.cfg.root_prune = on != 0;
}

/// After fs_score_root: out[i] = 1 when score i is exact, 0 when only an upper
/// bound. Returns how many were written (0 when there was no such call).
#[no_mangle]
pub extern "C" fn fs_root_exact(h: *mut Game, out: *mut u8, n: usize) -> usize {
    let g = unsafe { &*h };
    let k = g.s.root_exact.len().min(n);
    for i in 0..k {
        unsafe { *out.add(i) = g.s.root_exact[i] as u8 };
    }
    k
}

/// Spec `noclaim`: only colour `c` (the root player) may claim the win below
/// the root; -1 lets everyone. fs_set_config resets it, so call this after.
/// PlacementParams.exact_end (spec `exactend`). fs_set_params resets it, so
/// call this after.
#[no_mangle]
pub extern "C" fn fs_set_exact_end(h: *mut Game, on: i32) {
    let g = unsafe { &mut *h };
    g.params.exact_end = on != 0;
}

/// PlacementParams.pawn_weight (spec `pawnadv`). fs_set_params resets it.
#[no_mangle]
pub extern "C" fn fs_set_pawn_weight(h: *mut Game, w: f64) {
    let g = unsafe { &mut *h };
    g.params.pawn_weight = w;
}

#[no_mangle]
pub extern "C" fn fs_set_claim_only(h: *mut Game, c: i32) {
    let g = unsafe { &mut *h };
    g.cfg.claim_only = c;
}

#[no_mangle]
pub extern "C" fn fs_set_legalx(h: *mut Game, on: i32) {
    let g = unsafe { &mut *h };
    g.s.cfg.legal_exch = on != 0;
}

#[no_mangle]
pub extern "C" fn fs_set_ttmove(h: *mut Game, on: i32) {
    let g = unsafe { &mut *h };
    g.s.cfg.tt_move = on != 0;
}

/// The positions played in the real game: (hash, active mask, walking mask, count).
#[no_mangle]
pub extern "C" fn fs_set_rep(h: *mut Game, n: usize, hashes: *const u64, masks: *const u8, counts: *const u32) {
    let g = unsafe { &mut *h };
    let hs = unsafe { std::slice::from_raw_parts(hashes, n) };
    let ms = unsafe { std::slice::from_raw_parts(masks, n * 2) };
    let cs = unsafe { std::slice::from_raw_parts(counts, n) };
    g.rep.clear();
    for i in 0..n {
        g.rep.insert((hs[i], ms[i * 2], ms[i * 2 + 1]), cs[i]);
    }
}

#[no_mangle]
pub extern "C" fn fs_reset_search(h: *mut Game, clear_table: i32) {
    let g = unsafe { &mut *h };
    g.s.stats = Stats::default();
    if clear_table != 0 {
        g.s.tt.clear();
        g.s.ttmove.clear();
    }
}

/// Score each root move (5 u32 per move: from, to, cap, flags, rook) searching `depth`
/// plies. `seconds` > 0 is a time limit. stats: nodes, evals, tt_hits, tt_stores, pruned,
/// max_depth. Returns 0, or 1 when the time ran out (the position is unchanged).
#[no_mangle]
pub extern "C" fn fs_score_root(
    h: *mut Game, n: usize, moves: *const u32, depth: i32, seconds: f64, scores: *mut f64, stats: *mut i64,
) -> i32 {
    let g = unsafe { &mut *h };
    let m = unsafe { std::slice::from_raw_parts(moves, n * 5) };
    let mvs: Vec<Mv> = (0..n).map(|i| unpack(g, m[i * 5], m[i * 5 + 1], m[i * 5 + 2], m[i * 5 + 3], m[i * 5 + 4])).collect();
    g.s.deadline = if seconds > 0.0 {
        Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(seconds))
    } else {
        None
    };
    let r = g.score_root(&mvs, depth);
    g.s.deadline = None;
    let st = g.s.stats;
    unsafe {
        let o = std::slice::from_raw_parts_mut(stats, 6);
        o.copy_from_slice(&[st.nodes, st.evals, st.tt_hits, st.tt_stores, st.pruned, st.max_depth]);
    }
    match r {
        Ok(v) => {
            for (i, x) in v.iter().enumerate() {
                unsafe { *scores.add(i) = *x };
            }
            0
        }
        Err(_) => 1,
    }
}


/// Values of the opponent's replies after one root move (see Search::reply_values).
/// `mv` is 5 u32; `replies` n x 5 u32. Writes vals (n x 4 f64) and shallow (n f64).
/// Returns 0 on success, 1 on a timeout, 2 when the position after `mv` is not an
/// ordinary node (the caller keeps the normal score).
#[no_mangle]
pub extern "C" fn fs_reply_values(
    h: *mut Game, mv: *const u32, n: usize, replies: *const u32, depth: i32, deep_n: usize, seconds: f64,
    vals: *mut f64, shallow: *mut f64,
) -> i32 {
    let g = unsafe { &mut *h };
    let m = unsafe { std::slice::from_raw_parts(mv, 5) };
    let root = unpack(g, m[0], m[1], m[2], m[3], m[4]);
    let r = unsafe { std::slice::from_raw_parts(replies, n * 5) };
    let reps: Vec<Mv> = (0..n).map(|i| unpack(g, r[i * 5], r[i * 5 + 1], r[i * 5 + 2], r[i * 5 + 3], r[i * 5 + 4])).collect();
    g.s.deadline = if seconds > 0.0 {
        Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(seconds))
    } else {
        None
    };
    let res = g.reply_values(root, &reps, depth, deep_n);
    g.s.deadline = None;
    match res {
        Err(_) => 1,
        Ok(None) => 2,
        Ok(Some(v)) => {
            for (i, (t, sh)) in v.iter().enumerate() {
                unsafe {
                    for c in 0..4 {
                        *vals.add(i * 4 + c) = t[c];
                    }
                    *shallow.add(i) = *sh;
                }
            }
            0
        }
    }
}

/// quiesce from the loaded position (for checking). Returns 0, utilities in out[0..4].
#[no_mangle]
pub extern "C" fn fs_quiesce(h: *mut Game, plies: i32, passes: u32, stats: *mut i64, out: *mut f64) -> i32 {
    let g = unsafe { &mut *h };
    let r = g.quiesce(plies, passes);
    let st = g.s.stats;
    unsafe {
        let o = std::slice::from_raw_parts_mut(stats, 6);
        o.copy_from_slice(&[st.nodes, st.evals, st.tt_hits, st.tt_stores, st.pruned, st.max_depth]);
    }
    match r {
        Ok(v) => {
            for c in 0..4 {
                unsafe { *out.add(c) = v.tot[c] };
            }
            0
        }
        Err(_) => 1,
    }
}