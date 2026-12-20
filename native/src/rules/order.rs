//! Milestone M2, part 3: move ordering (foursight/ordering.py): the tiered
//! order used at every node, and the quick capture order of quiescence.

use super::*;
use std::sync::OnceLock;

const MATE: f64 = 10_000_000.0;
const CAPTURE: f64 = 2_000_000.0;
const FREE_CAPTURE: f64 = 500_000.0;
const CHECK: f64 = 1_000_000.0;
const CHECK_PER_KING: f64 = 100_000.0;
const PROMOTION: f64 = 900_000.0;
const ATTACK: f64 = 500_000.0;
const ESCAPE: f64 = 400_000.0;
const DEVELOP: f64 = 10_000.0;
const DEAD_CAPTURE: f64 = 5_000.0;
const BLUNDER: f64 = -100_000.0;

const CENTRE_W: [f64; 7] = [1.0, 3.0, 3.0, 1.0, 2.0, -2.0, 2.0];
// mobility weights: None = not a mobility piece
const MOBILITY_W: [Option<f64>; 7] = [None, Some(0.5), Some(1.0), Some(0.5), Some(0.5), None, Some(0.5)];
const CASTLE_BONUS: f64 = 8.0;
const KING_MOVE_PENALTY: f64 = 6.0;

static NAME_RANK: OnceLock<[u16; NSQ]> = OnceLock::new();

/// Rank of each square when the names ("a1", "a10", "a2", ...) are sorted as
/// strings, which is how the Python ordering breaks ties.
pub fn name_rank() -> &'static [u16; NSQ] {
    NAME_RANK.get_or_init(|| {
        let mut names: Vec<(String, usize)> = (0..NSQ)
            .map(|s| (format!("{}{}", (b'a' + (s as u8 % 14)) as char, s / 14 + 1), s))
            .collect();
        names.sort();
        let mut r = [0u16; NSQ];
        for (i, (_, s)) in names.iter().enumerate() {
            r[*s] = i as u16;
        }
        r
    })
}

pub fn sort_key(m: &Mv) -> (u16, u16, bool) {
    let r = name_rank();
    (r[m.from as usize], r[m.to as usize], m.promo)
}

fn centre_distance(s: usize) -> f64 {
    let (r, c) = ((s as i32 / N) as f64, (s as i32 % N) as f64);
    (r - 6.5).abs().max((c - 6.5).abs())
}

struct Feat {
    mate: bool,
    checked: i32,
    blunder: bool,
    kind: u8,
    piece_points: i32,
    gain: i32,
    live_victim: bool,
    dead_victim: bool,
    promotion: bool,
    castle: bool,
    from_loss: i32,
    to_loss: i32,
    threat: i32,
    centre_gain: f64,
    mobility_gain: i32,
}

impl Game {
    /// _best_threat for the piece (just moved) on `s`.
    fn best_threat(&self, s: usize) -> i32 {
        let me = self.pos.cell[s];
        let mine = self.pts(me.kind);
        let mut best = 0;
        let mut targets = Vec::new();
        self.pos.attacked_squares(s, &mut targets);
        for &t in targets.iter() {
            let o = self.pos.cell[t as usize];
            if o.color == NONE || o.zombie || o.color == me.color || o.kind == KING {
                continue;
            }
            let value = self.pts(o.kind);
            if value <= best {
                continue;
            }
            let mut defended = false;
            self.pos.attackers(t as usize, o.color, |p| {
                if p.id != o.id {
                    defended = true;
                }
            });
            if !defended || value > mine {
                best = value;
            }
        }
        best
    }

    fn move_features(&mut self, mv: Mv) -> Feat {
        let from = mv.from as usize;
        let to = mv.to as usize;
        let piece = self.pos.cell[from];
        let mover = piece.color;
        let is_king = piece.kind == KING;
        let from_loss = if is_king { 0 } else { self.exchange_loss(from, piece.id, piece.kind, mover) };
        let mut scratch = Vec::new();
        let mobility_before = if MOBILITY_W[piece.kind as usize].is_some() {
            self.pos.attacked_squares(from, &mut scratch);
            scratch.len() as i32
        } else {
            0
        };
        let victim = if mv.cap != NONE { self.pos.cell[mv.cap as usize] } else { EMPTY };
        let live_victim = victim.color != NONE && !victim.zombie;
        let blank = |mate: bool, checked: i32| Feat {
            mate, checked, blunder: false, kind: piece.kind, piece_points: 0, gain: 0,
            live_victim: false, dead_victim: false, promotion: false, castle: false,
            from_loss: 0, to_loss: 0, threat: 0, centre_gain: 0.0, mobility_gain: 0,
        };
        if live_victim && victim.kind == KING {
            return blank(true, 1);
        }
        let centre_gain = centre_distance(from) - centre_distance(to);
        self.make(mv);
        let mut checked = 0;
        let mut mate = false;
        let mut checked_colors = [false; 4];
        for c in 0..4u8 {
            if c == mover || !self.is_active(c) {
                continue;
            }
            let k = self.pos.king[c as usize];
            if k >= 0 && self.pos.attacked_by_color(k as usize, mover) {
                checked += 1;
                checked_colors[c as usize] = true;
            }
        }
        for c in 0..4u8 {
            if checked_colors[c as usize] && !self.pos.has_legal(c) {
                mate = true;
                break;
            }
        }
        if mate {
            self.undo();
            return blank(true, checked);
        }
        let blunder = self.is_obvious_blunder();
        let after = self.pos.cell[to];
        let to_loss = if is_king { 0 } else { self.exchange_loss(to, after.id, after.kind, mover) };
        let mobility_after = if MOBILITY_W[after.kind as usize].is_some() {
            self.pos.attacked_squares(to, &mut scratch);
            scratch.len() as i32
        } else {
            0
        };
        let threat = if is_king { 0 } else { self.best_threat(to) };
        self.undo();
        Feat {
            mate: false,
            checked,
            blunder,
            kind: piece.kind,
            piece_points: self.pts(piece.kind),
            gain: if live_victim { self.pts(victim.kind) } else { 0 },
            live_victim,
            dead_victim: victim.color != NONE && !live_victim,
            promotion: mv.promo,
            castle: mv.castle,
            from_loss,
            to_loss,
            threat,
            centre_gain,
            mobility_gain: mobility_after - mobility_before,
        }
    }

    fn combine(&self, f: &Feat) -> f64 {
        if f.mate {
            return MATE + 1000.0 * f.checked as f64;
        }
        let k = f.kind as usize;
        let mut small = CENTRE_W[k] * f.centre_gain;
        if let Some(w) = MOBILITY_W[k] {
            small += w * f.mobility_gain as f64;
        }
        if f.castle {
            small += CASTLE_BONUS;
        } else if f.kind == KING {
            small -= KING_MOVE_PENALTY;
        }
        if f.live_victim {
            let gain = f.gain as f64;
            if f.blunder {
                return BLUNDER + 10.0 * gain;
            }
            let mut score = CAPTURE + 1100.0 * gain - f.piece_points as f64 * 10.0;
            if f.to_loss == 0 {
                score += FREE_CAPTURE;
            } else {
                score -= 1000.0 * (0.max(f.to_loss - f.gain)) as f64;
            }
            return score + small;
        }
        if f.blunder && !f.promotion {
            return BLUNDER + small;
        }
        if f.checked != 0 {
            return CHECK + CHECK_PER_KING * f.checked as f64 + small - 1000.0 * f.to_loss as f64;
        }
        if f.promotion {
            return PROMOTION + small;
        }
        if f.threat != 0 {
            return ATTACK + 100.0 * f.threat as f64 + small;
        }
        if f.from_loss > f.to_loss {
            return ESCAPE + 100.0 * (f.from_loss - f.to_loss) as f64 + small;
        }
        if f.dead_victim {
            return DEAD_CAPTURE + small;
        }
        DEVELOP + small
    }

    /// order_tiered: sorts `moves` in place, best first; returns the scores
    /// in the same order.
    pub fn order_tiered(&mut self, moves: &mut Vec<Mv>) -> Vec<f64> {
        moves.sort_by_key(sort_key);
        let mut scored: Vec<(Mv, f64)> = Vec::with_capacity(moves.len());
        for i in 0..moves.len() {
            let mv = moves[i];
            let f = self.move_features(mv);
            scored.push((mv, self.combine(&f)));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()); // stable
        for (i, (m, _)) in scored.iter().enumerate() {
            moves[i] = *m;
        }
        scored.iter().map(|x| x.1).collect()
    }

    /// order_captures_quick: sorts best first, fills `nets` (in sorted order).
    pub fn order_captures_quick(&self, caps: &mut Vec<Mv>) -> Vec<i32> {
        caps.sort_by_key(sort_key);
        let mut scored: Vec<(Mv, i32, i32)> = Vec::with_capacity(caps.len());
        for &m in caps.iter() {
            let victim = if m.cap != NONE { self.pos.cell[m.cap as usize] } else { EMPTY };
            let gain = if victim.color != NONE { self.pts(victim.kind) } else { 0 };
            let mp = self.pos.cell[m.from as usize];
            let cost = self.pts(mp.kind);
            let mut defended = false;
            for c in 0..4u8 {
                if c != mp.color && self.is_active(c) && self.pos.has_attacker(m.to as usize, c) {
                    defended = true;
                    break;
                }
            }
            let net = gain - if defended { cost } else { 0 };
            scored.push((m, net, net * 1000 + gain * 10 - cost));
        }
        scored.sort_by(|a, b| b.2.cmp(&a.2));
        for (i, x) in scored.iter().enumerate() {
            caps[i] = x.0;
        }
        scored.iter().map(|x| x.1).collect()
    }

    /// The live captures of `mover`, pseudo-legal.
    pub fn pseudo_live_captures(&self, mover: u8, out: &mut Vec<Mv>) {
        let mut tmp = Vec::with_capacity(32);
        for s in 0..NSQ {
            let p = self.pos.cell[s];
            if p.color != mover || !p.active {
                continue;
            }
            tmp.clear();
            self.pos.pseudo(s, &mut tmp);
            for m in tmp.iter() {
                if m.cap == NONE {
                    continue;
                }
                let v = self.pos.cell[m.cap as usize];
                if v.color != NONE && !v.zombie {
                    out.push(*m);
                }
            }
        }
    }

    /// is_legal_capture: no king of the mover left in check.
    fn legal_capture(&mut self, mv: Mv, mover: u8) -> bool {
        if self.pos.king[mover as usize] < 0 {
            return true;
        }
        let kind = self.pos.cell[mv.from as usize].kind;
        let u = self.pos.make(mv);
        let bad = self.pos.in_check(mover)
            || (kind == KING && self.pos.next_to_walking_king(mv.to as usize, mover));
        self.pos.undo(&u);
        !bad
    }

    /// search.quick_captures: the best (at most `breadth`) legal live captures.
    pub fn quick_captures(&mut self, mover: u8, breadth: usize) -> Vec<Mv> {
        let mut caps = Vec::new();
        self.pseudo_live_captures(mover, &mut caps);
        if self.escaped != 0 {
            let esc = self.escaped;
            let cells = &self.pos.cell;
            caps.retain(|m| esc & (1u64 << cells[m.cap as usize].id) == 0);
        }
        let nets = self.order_captures_quick(&mut caps);
        let mut found = Vec::new();
        for (i, m) in caps.iter().enumerate() {
            if nets[i] < 0 {
                continue;
            }
            if self.legal_capture(*m, mover) {
                found.push(*m);
                if found.len() >= breadth {
                    break;
                }
            }
        }
        found
    }
}
