//! Milestone M2, part 1: the placement evaluation (foursight/placement.py,
//! endgame.py mating bonus) for the default `placement:auto` parameters
//! (hanging, king cover and king pressure off, exact_end off).

use super::*;

pub const TIE_POINTS: f64 = 1e-5;
const PIECE_VALUE: [i32; 7] = [100, 300, 500, 500, 900, 0, 900];

const BOX_SIZE: f64 = 100.0;
const FAR: f64 = 14.0;
const MAX_TARGET_PAWNS: i32 = 2;
const KING_WEIGHT: f64 = 2.0;
const ROOK_SAFE_WEIGHT: f64 = 0.3;
const KING_APPROACH: f64 = 0.4;

#[derive(Clone)]
pub struct Params {
    pub temperature: f64,
    pub material_weight: f64,
    pub development_weight: f64,
    pub check_penalty: f64,
    pub mating_weight: f64,
    pub checkmate_points: i32,
    pub stalemate_points: i32,
    /// 1 = CPython 3.12+ sum() (compensated), 0 = plain (PyPy, CPython <= 3.11)
    pub sum_mode: i32,
    /// the end of the game (one player left) is scored by the final ranking
    /// (PlacementParams.exact_end, spec token `exactend`; fs_set_exact_end)
    pub exact_end: bool,
    /// PlacementParams.pawn_weight (spec `pawnadv`; fs_set_pawn_weight)
    pub pawn_weight: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            temperature: 14.0,
            material_weight: 1.0,
            development_weight: 0.3,
            check_penalty: 1.0,
            mating_weight: 6.0,
            checkmate_points: 20,
            stalemate_points: 20,
            sum_mode: 1,
            exact_end: false,
            pawn_weight: 0.0,
        }
    }
}

/// A position's value: per colour the expected place and the points (the
/// utility is -place + TIE_POINTS * points), or just the utility (`mean`).
#[derive(Clone, Copy)]
pub struct Val {
    pub place: [f64; 4],
    pub pts: [f64; 4],
    pub tot: [f64; 4],
}

impl Val {
    pub fn new(place: [f64; 4], pts: [f64; 4]) -> Val {
        let mut tot = [0.0; 4];
        for c in 0..4 {
            tot[c] = -place[c] + TIE_POINTS * pts[c];
        }
        Val { place, pts, tot }
    }

    /// penalize(): every expected place `amount` worse.
    pub fn penalized(&self, amount: f64) -> Val {
        let mut p = self.place;
        for c in 0..4 {
            p[c] += amount;
        }
        Val::new(p, self.pts)
    }
}

/// Python's sum() of floats.
pub fn psum(xs: &[f64], mode: i32) -> f64 {
    if mode == 0 {
        let mut s = 0.0;
        for &x in xs {
            s += x;
        }
        return s;
    }
    let mut f = 0.0f64;
    let mut c = 0.0f64;
    for &x in xs {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

pub fn expected_places(strengths: &[f64; 4], temperature: f64, mode: i32) -> [f64; 4] {
    let mut places = [0.0; 4];
    for i in 0..4 {
        let mut terms = [0.0f64; 3];
        let mut n = 0;
        for j in 0..4 {
            if j != i {
                let mut x = (strengths[j] - strengths[i]) / temperature;
                if x > 60.0 {
                    x = 60.0;
                } else if x < -60.0 {
                    x = -60.0;
                }
                terms[n] = 1.0 / (1.0 + (-x).exp());
                n += 1;
            }
        }
        places[i] = 1.0 + psum(&terms, mode);
    }
    places
}

fn home(color: usize, s: usize) -> bool {
    let (r, c) = (s as i32 / N, s as i32 % N);
    match color {
        0 => r == 0 && (c == 4 || c == 5 || c == 8 || c == 9),
        1 => c == 0 && (r == 4 || r == 5 || r == 8 || r == 9),
        2 => r == 13 && (c == 4 || c == 5 || c == 8 || c == 9),
        _ => c == 13 && (r == 4 || r == 5 || r == 8 || r == 9),
    }
}

impl Pos {
    /// attack_map(board, attackers, transparent): squares attacked by the
    /// live pieces of the colours in `mask`, except those of `skip`.
    fn attack_map(&self, mask: u8, transparent: usize, out: &mut [bool; NSQ]) {
        let g = geo();
        for s in 0..NSQ {
            let p = self.cell[s];
            if p.color == NONE || p.zombie || mask & (1 << p.color) == 0 {
                continue;
            }
            match p.kind {
                QUEEN | DQUEEN | ROOK | BISHOP => {
                    let rook = p.kind != BISHOP;
                    let bishop = p.kind != ROOK;
                    for pass in 0..2 {
                        if (pass == 0 && !rook) || (pass == 1 && !bishop) {
                            continue;
                        }
                        let rays = if pass == 0 { &g.rook_rays[s] } else { &g.bishop_rays[s] };
                        for line in rays.iter() {
                            for &t in line.iter() {
                                let t = t as usize;
                                out[t] = true;
                                if self.cell[t].color != NONE && t != transparent {
                                    break;
                                }
                            }
                        }
                    }
                }
                PAWN => {
                    let (r, c) = (s as i32 / N, s as i32 % N);
                    for &(dr, dc) in PAWN_CAPTURES[p.color as usize].iter() {
                        let (nr, nc) = (r + dr, c + dc);
                        if inside(nr, nc) && g.playable[sq(nr, nc)] {
                            out[sq(nr, nc)] = true;
                        }
                    }
                }
                KNIGHT | _ => {
                    let list = if p.kind == KNIGHT { &g.knight[s] } else { &g.king[s] };
                    for &t in list.iter() {
                        if g.playable[t as usize] {
                            out[t as usize] = true;
                        }
                    }
                }
            }
        }
    }

    /// king_area: squares the king on `ks` can reach, one step at a time,
    /// never onto an attacked square or a live piece (itself counted).
    fn king_area(&self, ks: usize, attackers: u8) -> i32 {
        let g = geo();
        let mut attacked = [false; NSQ];
        self.attack_map(attackers, ks, &mut attacked);
        let mut seen = [false; NSQ];
        let mut stack = vec![ks];
        seen[ks] = true;
        let mut n = 1;
        while let Some(s) = stack.pop() {
            for &t in g.king[s].iter() {
                let t = t as usize;
                if !g.playable[t] || seen[t] || attacked[t] {
                    continue;
                }
                let o = self.cell[t];
                if o.color != NONE && !o.zombie {
                    continue;
                }
                seen[t] = true;
                n += 1;
                stack.push(t);
            }
        }
        n
    }
}

fn cheb(a: usize, b: usize) -> i32 {
    let (ar, ac) = (a as i32 / N, a as i32 % N);
    let (br, bc) = (b as i32 / N, b as i32 % N);
    (ar - br).abs().max((ac - bc).abs())
}

impl Game {
    /// placement._pawn_advance: hundredths of a point per colour for the pawns
    /// of `playing` with a clear road to the promotion square.
    pub fn pawn_advance(&self, playing: u8) -> [i32; 4] {
        const ADV: [i32; 7] = [0, 800, 512, 288, 128, 32, 0];
        // (row step, column step, promotion row or column), per colour
        const ROAD: [(i32, i32, i32); 4] = [(1, 0, 7), (0, 1, 7), (-1, 0, 6), (0, -1, 6)];
        let mut out = [0i32; 4];
        for s in 0..NSQ {
            let p = self.pos.cell[s];
            if p.color == NONE || p.zombie || p.kind != PAWN || playing & (1 << p.color) == 0 {
                continue;
            }
            let c = p.color as usize;
            let (dr, dc, goal) = ROAD[c];
            let (r, col) = ((s / 14) as i32, (s % 14) as i32);
            let steps = if dr != 0 { (goal - r) * dr } else { (goal - col) * dc };
            if !(1..=5).contains(&steps) {
                continue;
            }
            let mut clear = true;
            for k in 1..=steps {
                let t = ((r + dr * k) * 14 + (col + dc * k)) as usize;
                if self.pos.cell[t].color != NONE {
                    clear = false;
                    break;
                }
            }
            if clear {
                out[c] += ADV[steps as usize];
            }
        }
        out
    }

    /// endgame.mating_bonus(game, color, weight, targets)
    pub fn mating_bonus(&self, color: u8, weight: f64, targets: u8) -> f64 {
        let pos = &self.pos;
        let mut force = false;
        let mut rooks: Vec<usize> = Vec::new();
        for s in 0..NSQ {
            let p = pos.cell[s];
            if p.color == color && !p.zombie && (p.kind == QUEEN || p.kind == DQUEEN || p.kind == ROOK) {
                force = true;
                if p.kind == ROOK {
                    rooks.push(s);
                }
            }
        }
        if !force {
            return 0.0;
        }
        let mut best: Option<(i32, usize)> = None;
        for target in 0..4u8 {
            if !self.is_active(target) || target == color || targets & (1 << target) == 0 {
                continue;
            }
            let mut pawns = 0;
            let mut others = 0;
            for s in 0..NSQ {
                let p = pos.cell[s];
                if p.color == target && !p.zombie {
                    if p.kind == PAWN {
                        pawns += 1;
                    } else if p.kind != KING {
                        others += 1;
                    }
                }
            }
            let k = pos.king[target as usize];
            // (the king taken is not on the board; a zombie king has no area)
            if k < 0 || pos.cell[k as usize].zombie || others > 0 || pawns > MAX_TARGET_PAWNS {
                continue;
            }
            let attackers = self.active & !(1 << target);
            let area = pos.king_area(k as usize, attackers);
            let in_check = pos.attacked_by_color(k as usize, color);
            if area <= 1 && !in_check {
                continue;
            }
            if best.is_none() || area < best.unwrap().0 {
                best = Some((area, k as usize));
            }
        }
        let (area, tk) = match best {
            Some(b) => b,
            None => return 0.0,
        };
        let a = (BOX_SIZE - area as f64) / BOX_SIZE;
        let boxv = if 0.0 > a { 0.0 } else { a };
        let ok = pos.king[color as usize];
        let mut near = 0.0;
        if ok >= 0 {
            let v = (FAR - cheb(ok as usize, tk) as f64) / FAR;
            near = if 0.0 > v { 0.0 } else { v };
        }
        let mut safe = 0.0;
        if !rooks.is_empty() {
            let m = rooks.iter().map(|&r| cheb(r, tk)).min().unwrap().min(3);
            safe = m as f64 / 3.0;
        }
        weight * (boxv * (1.0 + KING_WEIGHT * near + ROOK_SAFE_WEIGHT * safe) + KING_APPROACH * near)
    }

    /// strengths_of(game, params, extra_points, out) for all four colours.
    pub fn strengths_of(&self, extra: &[i32; 4], out: u8) -> [f64; 4] {
        let prm = &self.params;
        let playing = self.active & !out;
        let mut s = [0.0f64; 4];
        for c in 0..4 {
            s[c] = (self.points[c] + extra[c]) as f64;
        }
        let mut developed = [0i32; 4];
        let mut material = [0i32; 4];
        let mut heavy = [0i32; 4];
        for i in 0..NSQ {
            let p = &self.pos.cell[i];
            if p.color == NONE || p.zombie {
                continue;
            }
            let c = p.color as usize;
            if playing & (1 << c) == 0 {
                continue;
            }
            material[c] += PIECE_VALUE[p.kind as usize];
            if p.kind != KING && p.kind != PAWN {
                heavy[c] += 1;
            }
            if (p.kind == KNIGHT || p.kind == BISHOP) && !home(c, i) {
                developed[c] += 1;
            }
        }
        let mut bare = 0u8;
        for c in 0..4 {
            if playing & (1 << c) != 0 && heavy[c] == 0 {
                bare |= 1 << c;
            }
        }
        let mut advance = [0i32; 4];
        let mut scale = 0.0f64;
        if prm.pawn_weight != 0.0 {
            advance = self.pawn_advance(playing);
            let total: i32 = (0..4).filter(|&c| playing & (1 << c) != 0).map(|c| heavy[c]).sum();
            let factor = ((10 - total) as f64 / 6.0).min(1.0).max(0.0);
            scale = prm.pawn_weight * factor / 100.0;
        }
        for c in 0..4u8 {
            if playing & (1 << c) == 0 {
                continue;
            }
            let ci = c as usize;
            s[ci] += prm.material_weight * material[ci] as f64 / 100.0
                + prm.development_weight * developed[ci] as f64;
            if prm.pawn_weight != 0.0 {
                s[ci] += scale * advance[ci] as f64;
            }
            if self.pos.in_check(c) {
                s[ci] -= prm.check_penalty;
            }
            if prm.mating_weight != 0.0 && bare != 0 {
                let targets = bare & !(1 << c);
                if targets != 0 {
                    s[ci] += self.mating_bonus(c, prm.mating_weight, targets);
                }
            }
        }
        s
    }

    pub fn val_from_totals(&self, extra: &[i32; 4], places: [f64; 4]) -> Val {
        let mut pts = [0.0; 4];
        for c in 0..4 {
            pts[c] = (self.points[c] + extra[c]) as f64;
        }
        Val::new(places, pts)
    }

    /// evaluate_placement(game, params, extra_points, out)
    pub fn evaluate_placement(&self, extra: &[i32; 4], out: u8) -> Val {
        if self.params.exact_end {
            let left = (0..4u8)
                .filter(|&c| self.is_active(c) && out & (1 << c) == 0)
                .count();
            if left <= 1 {
                // a win that comes sooner is better (placement.evaluate_placement)
                let (_, mut places) = self.final_totals(extra);
                let late = 1e-3 * self.hist.len().saturating_sub(self.s.root_len) as f64;
                for p in places.iter_mut() {
                    *p += late;
                }
                return self.val_from_totals(extra, places);
            }
        }
        let s = self.strengths_of(extra, out);
        let places = expected_places(&s, self.params.temperature, self.params.sum_mode);
        self.val_from_totals(extra, places)
    }

    /// final_position(game, extra_points): exact places.
    pub fn final_position(&self, extra: &[i32; 4]) -> Val {
        let (_, places) = self.final_totals(extra);
        self.val_from_totals(extra, places)
    }

    /// _stand: the position as it is (a draw by material scores the draw points).
    pub fn stand(&self) -> Val {
        if self.cfg.rules && self.cfg.insufficient_draw && self.insufficient_material() {
            return self.evaluate_placement(&self.draw_extra(), 0);
        }
        self.evaluate_placement(&[0; 4], 0)
    }

    /// evaluate_leaf (claim_always)
    pub fn evaluate_leaf(&self) -> Val {
        if self.cfg.rules {
            if let Some(e) = self.claim_extra() {
                return self.final_position(&e);
            }
        }
        self.stand()
    }

    /// evaluate_mate: `mover` gets the checkmate points, `mated` are out.
    pub fn evaluate_mate(&self, mover: u8, mated: u8) -> Val {
        let mut e = [0; 4];
        e[mover as usize] = self.params.checkmate_points * mated.count_ones() as i32;
        self.evaluate_placement(&e, mated)
    }

    /// evaluate_terminal: the player to move has no legal move.
    pub fn evaluate_dead_end(&self) -> Val {
        let mover = self.pos.turn;
        let mut e = [0; 4];
        if self.pos.in_check(mover) {
            if let Some(h) = self.hist.last() {
                let credit = h.u.piece.color;
                if credit != mover && self.is_active(credit) {
                    e[credit as usize] = self.params.checkmate_points;
                }
            }
        } else {
            e[mover as usize] = self.params.stalemate_points;
        }
        self.evaluate_placement(&e, 1 << mover)
    }

    pub fn draw_position(&self) -> Val {
        self.final_position(&self.draw_extra())
    }
}
