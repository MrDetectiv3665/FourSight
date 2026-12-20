//! Milestone M2, part 2: exchange_loss, the blunder tests, most_threatened
//! (foursight/blunders.py, rules.attackers_of, search.most_threatened).

use super::*;

pub const CHECK_EXCUSE: i32 = 3;

fn is_slider(k: u8) -> bool {
    k == BISHOP || k == ROOK || k == QUEEN || k == DQUEEN
}

fn between(a: usize, b: usize, c: usize) -> bool {
    let (ar, ac) = (a as i32 / N, a as i32 % N);
    let (br, bc) = (b as i32 / N, b as i32 % N);
    let (cr, cc) = (c as i32 / N, c as i32 % N);
    let (dr, dc) = (br - ar, bc - ac);
    if dr != 0 && dc != 0 && dr.abs() != dc.abs() {
        return false;
    }
    if (cr - ar) * dc != (cc - ac) * dr {
        return false;
    }
    let steps = dr.abs().max(dc.abs());
    let sr = (dr > 0) as i32 - (dr < 0) as i32;
    let sc = (dc > 0) as i32 - (dc < 0) as i32;
    for i in 1..steps {
        if (ar + i * sr, ac + i * sc) == (cr, cc) {
            return true;
        }
    }
    false
}

impl Pos {
    /// attackers_of(board, s, color): every live piece of `color` attacking
    /// `s` (a piece "attacks" a square holding its own side's piece too).
    pub fn attackers<F: FnMut(&Piece)>(&self, s: usize, color: u8, mut f: F) {
        let g = geo();
        for &src in g.pawn_src[color as usize][s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == PAWN && !p.zombie {
                f(p);
            }
        }
        for &src in g.knight[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KNIGHT && !p.zombie {
                f(p);
            }
        }
        for &src in g.king[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KING && !p.zombie {
                f(p);
            }
        }
        for line in g.rook_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        f(p);
                    }
                    break;
                }
            }
        }
        for line in g.bishop_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        f(p);
                    }
                    break;
                }
            }
        }
    }

    /// `attackers` with the square of each attacker.
    pub fn attackers_at<F: FnMut(usize, &Piece)>(&self, s: usize, color: u8, mut f: F) {
        let g = geo();
        for &src in g.pawn_src[color as usize][s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == PAWN && !p.zombie {
                f(src as usize, p);
            }
        }
        for &src in g.knight[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KNIGHT && !p.zombie {
                f(src as usize, p);
            }
        }
        for &src in g.king[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KING && !p.zombie {
                f(src as usize, p);
            }
        }
        for line in g.rook_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        f(src as usize, p);
                    }
                    break;
                }
            }
        }
        for line in g.bishop_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        f(src as usize, p);
                    }
                    break;
                }
            }
        }
    }

    /// The lowest `pts[kind]` among the live pieces of `color` attacking `s`
    /// (None if there are none); stops as soon as it reaches `floor`, the
    /// lowest value any kind has.
    pub fn cheapest_attacker(&self, s: usize, color: u8, pts: &[i32; 7], floor: i32) -> Option<i32> {
        let g = geo();
        let mut best: Option<i32> = None;
        macro_rules! see {
            ($p:expr) => {{
                let v = pts[$p.kind as usize];
                if best.map_or(true, |m| v < m) {
                    best = Some(v);
                    if v <= floor {
                        return best;
                    }
                }
            }};
        }
        for &src in g.pawn_src[color as usize][s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == PAWN && !p.zombie {
                see!(p);
            }
        }
        for &src in g.knight[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KNIGHT && !p.zombie {
                see!(p);
            }
        }
        for &src in g.king[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KING && !p.zombie {
                see!(p);
            }
        }
        for line in g.rook_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        see!(p);
                    }
                    break;
                }
            }
        }
        for line in g.bishop_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        see!(p);
                    }
                    break;
                }
            }
        }
        best
    }

    /// Does a live piece of `color` attack `s`? (stops at the first)
    pub fn has_attacker(&self, s: usize, color: u8) -> bool {
        self.attacker_other_than(s, color, 255)
    }

    /// Does a live piece of `color` other than the one with id `skip`
    /// attack `s`? (stops at the first; the `attackers` order)
    pub fn attacker_other_than(&self, s: usize, color: u8, skip: u8) -> bool {
        let g = geo();
        for &src in g.pawn_src[color as usize][s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == PAWN && !p.zombie && p.id != skip {
                return true;
            }
        }
        for &src in g.knight[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KNIGHT && !p.zombie && p.id != skip {
                return true;
            }
        }
        for &src in g.king[s].iter() {
            let p = &self.cell[src as usize];
            if p.color == color && p.kind == KING && !p.zombie && p.id != skip {
                return true;
            }
        }
        for line in g.rook_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color == color && (p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN)
                        && !p.zombie && p.id != skip
                    {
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
                    if p.color == color && (p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN)
                        && !p.zombie && p.id != skip
                    {
                        return true;
                    }
                    break;
                }
            }
        }
        false
    }

    /// attacks.attacked_squares(board, piece): squares the piece on `s`
    /// attacks (occupied ones included, rays end at the first piece).
    pub fn attacked_squares(&self, s: usize, out: &mut Vec<u8>) {
        out.clear();
        let g = geo();
        let p = self.cell[s];
        match p.kind {
            PAWN => {
                let (r, c) = (s as i32 / N, s as i32 % N);
                for &(dr, dc) in PAWN_CAPTURES[p.color as usize].iter() {
                    let (nr, nc) = (r + dr, c + dc);
                    if inside(nr, nc) && g.playable[sq(nr, nc)] {
                        out.push(sq(nr, nc) as u8);
                    }
                }
            }
            KNIGHT => {
                for &t in g.knight[s].iter() {
                    if g.playable[t as usize] {
                        out.push(t);
                    }
                }
            }
            KING => {
                for &t in g.king[s].iter() {
                    if g.playable[t as usize] {
                        out.push(t);
                    }
                }
            }
            _ => {
                let rook = p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN;
                let bishop = p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN;
                for pass in 0..2 {
                    if (pass == 0 && !rook) || (pass == 1 && !bishop) {
                        continue;
                    }
                    let rays = if pass == 0 { &g.rook_rays[s] } else { &g.bishop_rays[s] };
                    for line in rays.iter() {
                        for &t in line.iter() {
                            out.push(t);
                            if self.cell[t as usize].color != NONE {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Game {
    pub fn pts(&self, kind: u8) -> i32 {
        self.cfg.cap_pts[kind as usize]
    }

    /// Does any active colour but `color` attack `s`? (attacked_by_any over
    /// the opponents)
    pub fn attacked_by_opponents(&self, s: usize, color: u8) -> bool {
        for c in 0..4u8 {
            if c != color && self.is_active(c) && self.pos.attacked_by_color(s, c) {
                return true;
            }
        }
        false
    }

    /// blunders.exchange_loss(game, square, piece, mover); the piece has
    /// id `pid` and kind `pkind`.
    pub fn exchange_loss(&self, s: usize, pid: u8, pkind: u8, mover: u8) -> i32 {
        if self.s.cfg.legal_exch {
            return self.exchange_loss_legal(s, pid, pkind, mover);
        }
        let floor = *self.cfg.cap_pts.iter().min().unwrap();
        let mut cheapest: Option<i32> = None;
        for c in 0..4u8 {
            if c == mover || !self.is_active(c) {
                continue;
            }
            if let Some(v) = self.pos.cheapest_attacker(s, c, &self.cfg.cap_pts, floor) {
                if cheapest.map_or(true, |m| v < m) {
                    cheapest = Some(v);
                }
                if v <= floor {
                    break;
                }
            }
        }
        let cheapest = match cheapest {
            Some(c) => c,
            None => return 0,
        };
        let defended = self.pos.attacker_other_than(s, mover, pid);
        if !defended {
            return self.pts(pkind);
        }
        (self.pts(pkind) - cheapest).max(0)
    }

    /// Would the piece on `from` (of `color`, whose king is in check) taking
    /// on `s` leave the king safe? (_resolves_check: a piece with no move
    /// there counts as able.)
    fn capture_resolves(&self, from: usize, s: usize, color: u8) -> bool {
        let mut moves = Vec::new();
        self.pos.pseudo(from, &mut moves);
        for m in moves.iter() {
            if m.to as usize == s {
                let mut p2 = self.pos.clone();
                let _u = p2.make(*m);
                return !p2.in_check(color);
            }
        }
        true
    }

    /// False if the piece on `a` of `color` is pinned to its king and `s`
    /// is not on the pin line (rules._find_pins: the squares from the king
    /// out to and including the pinning slider).
    fn pin_allows(&self, color: u8, a: usize, s: usize) -> bool {
        let k = self.pos.king[color as usize];
        if k < 0 {
            return true;
        }
        let g = geo();
        for (rays, rook) in [(&g.rook_rays[k as usize], true), (&g.bishop_rays[k as usize], false)] {
            for line in rays.iter() {
                let mut blocker: i32 = -1;
                let mut idx = 0usize;
                for &sq in line.iter() {
                    let p = &self.pos.cell[sq as usize];
                    if p.color != NONE {
                        if blocker < 0 {
                            if p.color != color {
                                break;
                            }
                            blocker = sq as i32;
                        } else {
                            let slider = if rook {
                                p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN
                            } else {
                                p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN
                            };
                            if p.color != color && !p.zombie && slider && blocker == a as i32 {
                                return line.iter().take(idx + 1).any(|&x| x as usize == s);
                            }
                            break;
                        }
                    }
                    idx += 1;
                }
            }
        }
        true
    }

    /// blunders._capturers: the kinds of the pieces of `color` that could
    /// legally take on `s` (the piece with id `victim` stands there).
    pub fn capturers(&self, s: usize, color: u8, victim: u8, defending: bool, n_opp: usize) -> Vec<u8> {
        let mut found: Vec<(usize, u8, u8)> = Vec::new();
        self.pos.attackers_at(s, color, |src, p| found.push((src, p.kind, p.id)));
        let mut out = Vec::new();
        if found.is_empty() {
            return out;
        }
        let has_king = self.pos.king[color as usize] >= 0;
        let mut in_check: Option<bool> = None;
        for (src, kind, id) in found {
            if id == victim {
                continue;
            }
            if !has_king {
                out.push(kind);
                continue;
            }
            if kind == KING {
                if defending {
                    if n_opp <= 1 {
                        out.push(kind);
                    }
                } else {
                    let mut guarded = false;
                    for c in 0..4u8 {
                        if c == color || !self.is_active(c) {
                            continue;
                        }
                        if self.pos.attacker_other_than(s, c, victim) {
                            guarded = true;
                            break;
                        }
                    }
                    if !guarded {
                        out.push(kind);
                    }
                }
                continue;
            }
            let chk = match in_check {
                Some(v) => v,
                None => {
                    let v = self.pos.in_check(color);
                    in_check = Some(v);
                    v
                }
            };
            if chk && !defending {
                if self.capture_resolves(src, s, color) {
                    out.push(kind);
                }
                continue;
            }
            if self.pin_allows(color, src, s) {
                out.push(kind);
            }
        }
        out
    }

    /// blunders._exchange_loss_legal (spec `legalx`).
    fn exchange_loss_legal(&self, s: usize, pid: u8, pkind: u8, mover: u8) -> i32 {
        let mut cheapest: Option<i32> = None;
        let mut n_opp = 0usize;
        for c in 0..4u8 {
            if c == mover || !self.is_active(c) {
                continue;
            }
            for kind in self.capturers(s, c, pid, false, 0) {
                n_opp += 1;
                let v = self.cfg.cap_pts[kind as usize];
                if cheapest.map_or(true, |m| v < m) {
                    cheapest = Some(v);
                }
            }
        }
        let cheapest = match cheapest {
            Some(c) => c,
            None => return 0,
        };
        if self.capturers(s, mover, pid, true, n_opp).is_empty() {
            return self.pts(pkind);
        }
        (self.pts(pkind) - cheapest).max(0)
    }

    fn gives_checkmate(&mut self, mover: u8) -> bool {
        for c in 0..4u8 {
            if !self.is_active(c) || c == mover {
                continue;
            }
            if self.pos.king[c as usize] >= 0 && self.pos.in_check(c) && !self.pos.has_legal(c) {
                return true;
            }
        }
        false
    }

    /// _had_safe_flight: the last move is undone and made again.
    fn had_safe_flight(&mut self) -> bool {
        let last = self.hist.last().unwrap();
        let mv = last.u.mv;
        let pid = last.u.piece.id;
        let mover = last.u.piece.color;
        self.undo();
        let mut safe = false;
        let mut moves = Vec::new();
        self.pos.pseudo(mv.from as usize, &mut moves);
        for i in 0..moves.len() {
            let f = moves[i];
            if f.to == mv.to {
                continue;
            }
            let u = self.pos.make(f);
            let bad = self.pos.in_check(mover);
            let kind = self.pos.cell[f.to as usize].kind;
            let loss = if bad { 0 } else { self.exchange_loss(f.to as usize, pid, kind, mover) };
            self.pos.undo(&u);
            if !bad && loss < self.prune_min_loss {
                safe = true;
                break;
            }
        }
        self.make(mv);
        safe
    }

    /// _uncovers_attack(game, move, net) for the move just made.
    fn uncovers_attack(&self, net: i32) -> bool {
        let last = self.hist.last().unwrap();
        let mover = last.u.piece.color;
        let from = last.u.mv.from as usize;
        let pid = last.u.piece.id;
        let mut targets = Vec::new();
        for a in 0..NSQ {
            let ap = self.pos.cell[a];
            if ap.color != mover || ap.id == pid || ap.zombie || !is_slider(ap.kind) {
                continue;
            }
            self.pos.attacked_squares(a, &mut targets);
            for &t in targets.iter() {
                let other = self.pos.cell[t as usize];
                if other.color == NONE || other.zombie || other.color == mover
                    || other.kind == KING || other.kind == PAWN
                    || self.pts(other.kind) < net.max(3)
                    || !between(a, t as usize, from)
                {
                    continue;
                }
                if self.exchange_loss(t as usize, other.id, other.kind, other.color) >= net {
                    return true;
                }
            }
        }
        false
    }

    /// is_obvious_blunder for the move just made.
    pub fn is_obvious_blunder(&mut self) -> bool {
        let last = self.hist.last().unwrap();
        let mv = last.u.mv;
        let mover = last.u.piece.color;
        let pid = last.u.piece.id;
        let taken = last.u.captured;
        let from = mv.from as usize;
        let to = mv.to as usize;
        let kind = self.pos.cell[to].kind;
        if kind == KING || mv.castle || mv.promo {
            return false;
        }
        if taken.color != NONE && taken.kind == KING && !taken.zombie {
            return false;
        }
        if !self.attacked_by_opponents(to, mover) {
            return false;
        }
        let gain = if taken.color != NONE && !taken.zombie { self.pts(taken.kind) } else { 0 };
        let loss = self.exchange_loss(to, pid, kind, mover);
        let net = loss - gain;
        if net < self.prune_min_loss {
            return false;
        }
        if self.gives_checkmate(mover) {
            return false;
        }
        if self.exchange_loss(from, pid, kind, mover) >= loss && !self.had_safe_flight() {
            return false;
        }
        for c in 0..4u8 {
            if c == mover || !self.is_active(c) {
                continue;
            }
            let k = self.pos.king[c as usize];
            if net <= CHECK_EXCUSE && k >= 0 && self.pos.attacked_by_color(k as usize, mover) {
                return false;
            }
        }
        let mut taker = 0u8;
        for c in 0..4u8 {
            if c != mover && self.is_active(c) && (if self.s.cfg.legal_exch {
                !self.capturers(to, c, pid, false, 0).is_empty()
            } else {
                self.pos.has_attacker(to, c)
            }) {
                taker |= 1 << c;
            }
        }
        let mut targets = Vec::new();
        self.pos.attacked_squares(to, &mut targets);
        for &t in targets.iter() {
            let other = self.pos.cell[t as usize];
            if other.color != NONE && !other.zombie && other.color != mover
                && taker & (1 << other.color) == 0
                && other.kind != KING
                && self.pts(other.kind) >= net
                && self.exchange_loss(t as usize, other.id, other.kind, other.color) >= net
            {
                return false;
            }
        }
        if self.uncovers_attack(net) {
            return false;
        }
        true
    }

    /// leaves_piece_hanging(game, move, new_only=True) for the move just made.
    pub fn leaves_piece_hanging_new(&mut self) -> bool {
        let last = self.hist.last().unwrap();
        let mv = last.u.mv;
        let mover = last.u.piece.color;
        let pid = last.u.piece.id;
        let victim = last.u.captured;
        let mut worst = 0;
        for s in 0..NSQ {
            let o = self.pos.cell[s];
            if o.color != mover || o.id == pid || o.zombie || o.kind == KING || o.kind == PAWN {
                continue;
            }
            if !self.attacked_by_opponents(s, mover) {
                continue;
            }
            worst = worst.max(self.exchange_loss(s, o.id, o.kind, mover));
        }
        if worst < self.prune_min_loss {
            return false;
        }
        // _new_hanging_loss: judge only what the move newly exposes
        self.undo();
        let mut before = [false; NSQ];
        let mut any = false;
        for s in 0..NSQ {
            let o = self.pos.cell[s];
            if o.color != mover || o.id == pid || o.zombie || o.kind == KING || o.kind == PAWN {
                continue;
            }
            if self.attacked_by_opponents(s, mover) {
                before[s] = true;
                any = true;
            }
        }
        self.make(mv);
        if any {
            let mut new_worst = 0;
            for s in 0..NSQ {
                let o = self.pos.cell[s];
                if o.color != mover || o.id == pid || o.zombie || before[s]
                    || o.kind == KING || o.kind == PAWN
                {
                    continue;
                }
                if self.attacked_by_opponents(s, mover) {
                    new_worst = new_worst.max(self.exchange_loss(s, o.id, o.kind, mover));
                }
            }
            worst = new_worst;
        }
        if worst < self.prune_min_loss {
            return false;
        }
        if victim.color != NONE && !victim.zombie && self.pts(victim.kind) >= worst {
            return false;
        }
        for c in 0..4u8 {
            if c == mover || !self.is_active(c) {
                continue;
            }
            let k = self.pos.king[c as usize];
            if worst <= CHECK_EXCUSE && k >= 0 && self.pos.attacked_by_color(k as usize, mover) {
                return false;
            }
        }
        true
    }

    /// search.most_threatened(game, color): the square of the piece (a knight
    /// or better, not already escaped) with the biggest exchange loss, if any.
    pub fn most_threatened(&self, color: u8) -> Option<usize> {
        let mut worst = self.prune_min_loss - 1;
        let mut found: Option<usize> = None;
        let all_four = self.n_active() == 4;
        for s in 0..NSQ {
            let p = self.pos.cell[s];
            if p.color != color || p.zombie || p.kind == KING || self.escaped & (1u64 << p.id) != 0 {
                continue;
            }
            if self.pts(p.kind) < worst {
                continue;
            }
            let attacked = if all_four {
                self.pos.attacked_by_other(s, color)
            } else {
                self.attacked_by_opponents(s, color)
            };
            if !attacked {
                continue;
            }
            let loss = self.exchange_loss(s, p.id, p.kind, color);
            // a tie goes to the lowest square (squares are visited in order)
            if loss > worst {
                worst = loss;
                found = Some(s);
            }
        }
        found
    }
}
