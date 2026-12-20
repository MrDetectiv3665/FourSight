#![allow(private_interfaces)]  // the handle type is opaque to C
//! FourSight native core, milestone M0: board, legal move generation,
//! make/undo and Zobrist hashing, a line-by-line port of the Python rules
//! (foursight/board.py, movegen.py, rules.py, castling.py, game.py).
//!
//! The Python code is the reference: tests/test_native_m0.py and
//! tools/native_check.py compare the two on real-game positions.
//!
//! Square index = row * 14 + col, row = rank - 1, col = file (a = 0).
//! Colours: 0 Red, 1 Blue, 2 Yellow, 3 Green (the order of Python's Color).
//! Kinds: 0 pawn, 1 knight, 2 bishop, 3 rook, 4 queen, 5 king, 6 denoted
//! queen (the order of Python's PieceType).

use std::sync::OnceLock;

mod rules;

const N: i32 = 14;
const NSQ: usize = 196;
const NONE: u8 = 255;

const PAWN: u8 = 0;
const KNIGHT: u8 = 1;
const BISHOP: u8 = 2;
const ROOK: u8 = 3;
const QUEEN: u8 = 4;
const KING: u8 = 5;
const DQUEEN: u8 = 6;

#[derive(Clone, Copy)]
struct Piece {
    color: u8, // NONE = empty square
    kind: u8,
    moved: bool,
    zombie: bool,
    promoted: bool,
    active: bool,
    id: u8, // stable identity of the piece (for the `escaped` set)
    seq: u32, // place in Python's piece dict: a restored piece goes last
}

const EMPTY: Piece = Piece {
    color: NONE,
    kind: 0,
    moved: false,
    zombie: false,
    promoted: false,
    active: false,
    id: 0,
    seq: 0,
};

// ---------------------------------------------------------------- tables

struct Keys {
    piece: Vec<u64>,  // [color][kind][sq]
    castle: Vec<u64>, // [color][sq]
    ep: Vec<u64>,     // [color][sq]
    turn: [u64; 4],
}

/// A short list of squares stored in place (no pointer to chase).
#[derive(Clone, Copy)]
struct Small<const K: usize> {
    n: u8,
    v: [u8; K],
}

impl<const K: usize> Small<K> {
    const fn new() -> Self {
        Small { n: 0, v: [0; K] }
    }

    fn push(&mut self, x: u8) {
        self.v[self.n as usize] = x;
        self.n += 1;
    }

    #[inline(always)]
    fn iter(&self) -> std::slice::Iter<'_, u8> {
        // n <= K by construction
        unsafe { self.v.get_unchecked(..self.n as usize) }.iter()
    }
}

type Near = Small<8>;
type Line = Small<13>;

struct Geo {
    playable: [bool; NSQ],
    knight: Vec<Near>,
    king: Vec<Near>,
    pawn_src: [Vec<Small<2>>; 4], // squares where a pawn of colour would attack sq
    rook_rays: Vec<[Line; 4]>,
    bishop_rays: Vec<[Line; 4]>,
}

static KEYS: OnceLock<Keys> = OnceLock::new();
static GEO: OnceLock<Geo> = OnceLock::new();

const KNIGHT_OFFSETS: [(i32, i32); 8] = [
    (2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2),
];
const KING_DIRS: [(i32, i32); 8] = [
    (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
];
const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

// Pawn captures per colour (dr, dc) and forward step.
const PAWN_CAPTURES: [[(i32, i32); 2]; 4] = [
    [(1, -1), (1, 1)],   // red
    [(-1, 1), (1, 1)],   // blue
    [(-1, -1), (-1, 1)], // yellow
    [(-1, -1), (1, -1)], // green
];
const PAWN_FORWARD: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

// castling: (king_home, rook_home, king_to, rook_to) as (row, col)
const CASTLING: [[((i32, i32), (i32, i32), (i32, i32), (i32, i32)); 2]; 4] = [
    // red: h1 k1 j1 i1 ; h1 d1 f1 g1
    [((0, 7), (0, 10), (0, 9), (0, 8)), ((0, 7), (0, 3), (0, 5), (0, 6))],
    // blue: a7 a4 a5 a6 ; a7 a11 a9 a8
    [((6, 0), (3, 0), (4, 0), (5, 0)), ((6, 0), (10, 0), (8, 0), (7, 0))],
    // yellow: g14 d14 e14 f14 ; g14 k14 i14 h14
    [((13, 6), (13, 3), (13, 4), (13, 5)), ((13, 6), (13, 10), (13, 8), (13, 7))],
    // green: n8 n11 n10 n9 ; n8 n4 n6 n7
    [((7, 13), (10, 13), (9, 13), (8, 13)), ((7, 13), (3, 13), (5, 13), (6, 13))],
];

fn sq(r: i32, c: i32) -> usize {
    (r * N + c) as usize
}

fn inside(r: i32, c: i32) -> bool {
    r >= 0 && r < N && c >= 0 && c < N
}

fn is_playable(r: i32, c: i32) -> bool {
    !((r <= 2 && c <= 2) || (r >= 11 && c <= 2) || (r <= 2 && c >= 11) || (r >= 11 && c >= 11))
}

fn build_geo() -> Geo {
    let mut g = Geo {
        playable: [false; NSQ],
        knight: vec![Near::new(); NSQ],
        king: vec![Near::new(); NSQ],
        pawn_src: [
            vec![Small::<2>::new(); NSQ], vec![Small::<2>::new(); NSQ],
            vec![Small::<2>::new(); NSQ], vec![Small::<2>::new(); NSQ],
        ],
        rook_rays: Vec::new(),
        bishop_rays: Vec::new(),
    };
    for r in 0..N {
        for c in 0..N {
            g.playable[sq(r, c)] = is_playable(r, c);
        }
    }
    let ray = |r: i32, c: i32, dr: i32, dc: i32, g: &Geo| -> Line {
        let mut out = Line::new();
        let (mut rr, mut cc) = (r + dr, c + dc);
        while inside(rr, cc) && g.playable[sq(rr, cc)] {
            out.push(sq(rr, cc) as u8);
            rr += dr;
            cc += dc;
        }
        out
    };
    for r in 0..N {
        for c in 0..N {
            let s = sq(r, c);
            for color in 0..4 {
                for &(dr, dc) in PAWN_CAPTURES[color].iter() {
                    if inside(r - dr, c - dc) {
                        g.pawn_src[color][s].push(sq(r - dr, c - dc) as u8);
                    }
                }
            }
            for &(dr, dc) in KNIGHT_OFFSETS.iter() {
                if inside(r + dr, c + dc) {
                    g.knight[s].push(sq(r + dr, c + dc) as u8);
                }
            }
            for &(dr, dc) in KING_DIRS.iter() {
                if inside(r + dr, c + dc) {
                    g.king[s].push(sq(r + dr, c + dc) as u8);
                }
            }
            let rr = [
                ray(r, c, ROOK_DIRS[0].0, ROOK_DIRS[0].1, &g),
                ray(r, c, ROOK_DIRS[1].0, ROOK_DIRS[1].1, &g),
                ray(r, c, ROOK_DIRS[2].0, ROOK_DIRS[2].1, &g),
                ray(r, c, ROOK_DIRS[3].0, ROOK_DIRS[3].1, &g),
            ];
            let bb = [
                ray(r, c, BISHOP_DIRS[0].0, BISHOP_DIRS[0].1, &g),
                ray(r, c, BISHOP_DIRS[1].0, BISHOP_DIRS[1].1, &g),
                ray(r, c, BISHOP_DIRS[2].0, BISHOP_DIRS[2].1, &g),
                ray(r, c, BISHOP_DIRS[3].0, BISHOP_DIRS[3].1, &g),
            ];
            g.rook_rays.push(rr);
            g.bishop_rays.push(bb);
        }
    }
    g
}

fn geo() -> &'static Geo {
    GEO.get_or_init(build_geo)
}

fn keys() -> &'static Keys {
    KEYS.get().expect("fs_init not called")
}

// ------------------------------------------------------------- position

#[derive(Clone)]
struct Pos {
    cell: [Piece; NSQ],
    ep_pass: [i16; 4], // -1 = none
    ep_pawn: [i16; 4],
    hash: u64,
    turn: u8,
    walking: [bool; 4],
    king: [i16; 4], // -1 = no king
    next_seq: u32,
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Mv {
    from: u8,
    to: u8,
    cap: u8, // square of the captured piece, NONE = no capture
    promo: bool,
    castle: bool,
    ep: bool,
    rook_from: u8,
    rook_to: u8,
}

struct Undo {
    mv: Mv,
    piece: Piece,
    captured: Piece,
    rook: Piece,
    prev_ep: (i16, i16),
}

fn ph(p: &Piece, s: usize) -> u64 {
    let k = keys();
    let mut h = k.piece[(p.color as usize * 7 + p.kind as usize) * NSQ + s];
    if (p.kind == KING || p.kind == ROOK) && !p.moved {
        h ^= k.castle[p.color as usize * NSQ + s];
    }
    h
}

impl Pos {
    fn set_ep(&mut self, color: usize, target: Option<(i16, i16)>) {
        let k = keys();
        if self.ep_pass[color] >= 0 {
            self.hash ^= k.ep[color * NSQ + self.ep_pass[color] as usize];
            self.ep_pass[color] = -1;
            self.ep_pawn[color] = -1;
        }
        if let Some((pass, pawn)) = target {
            self.ep_pass[color] = pass;
            self.ep_pawn[color] = pawn;
            self.hash ^= k.ep[color * NSQ + pass as usize];
        }
    }

    // Board.move_piece: the hash is taken out at the old square and put
    // back at the new one; the piece counts as moved.
    fn move_piece(&mut self, from: usize, to: usize) {
        let mut p = self.cell[from];
        self.hash ^= ph(&p, from);
        self.cell[from] = EMPTY;
        p.moved = true;
        self.cell[to] = p;
        self.hash ^= ph(&p, to);
        if p.kind == KING {
            self.king[p.color as usize] = to as i16;
        }
    }

    fn make(&mut self, mv: Mv) -> Undo {
        let from = mv.from as usize;
        let to = mv.to as usize;
        let piece = self.cell[from];
        let mover = piece.color as usize;
        let mut undo = Undo {
            mv,
            piece,
            captured: EMPTY,
            rook: EMPTY,
            prev_ep: (self.ep_pass[mover], self.ep_pawn[mover]),
        };
        if mv.cap != NONE {
            let cs = mv.cap as usize;
            let cp = self.cell[cs];
            undo.captured = cp;
            self.hash ^= ph(&cp, cs);
            self.cell[cs] = EMPTY;
            if cp.kind == KING {
                self.king[cp.color as usize] = -1;
            }
        }
        self.move_piece(from, to);
        if mv.castle {
            undo.rook = self.cell[mv.rook_from as usize];
            self.move_piece(mv.rook_from as usize, mv.rook_to as usize);
        }
        if mv.promo {
            let mut p = self.cell[to];
            self.hash ^= ph(&p, to);
            p.kind = DQUEEN;
            p.promoted = true;
            self.cell[to] = p;
            self.hash ^= ph(&p, to);
        }
        let mut new_ep = None;
        if piece.kind == PAWN {
            let (r0, c0) = (from as i32 / N, from as i32 % N);
            let (r1, c1) = (to as i32 / N, to as i32 % N);
            if (r1 - r0).abs() == 2 || (c1 - c0).abs() == 2 {
                new_ep = Some((sq((r0 + r1) / 2, (c0 + c1) / 2) as i16, to as i16));
            }
        }
        self.set_ep(mover, new_ep);
        undo
    }

    fn undo(&mut self, u: &Undo) {
        let k = keys();
        let mv = u.mv;
        let from = mv.from as usize;
        let to = mv.to as usize;
        let mover = u.piece.color as usize;
        // ep right back
        {
            let prev = if u.prev_ep.0 >= 0 { Some(u.prev_ep) } else { None };
            self.set_ep(mover, prev);
        }
        if mv.castle {
            let rf = mv.rook_from as usize;
            let rt = mv.rook_to as usize;
            self.move_piece(rt, rf);
            let mut r = self.cell[rf];
            r.moved = u.rook.moved;
            self.cell[rf] = r;
            if !r.moved {
                self.hash ^= k.castle[r.color as usize * NSQ + rf];
            }
        }
        // promotion back, before moving the piece
        let mut p = self.cell[to];
        if p.kind != u.piece.kind {
            self.hash ^= ph(&p, to);
            p.kind = u.piece.kind;
            self.cell[to] = p;
            self.hash ^= ph(&p, to);
        }
        p.promoted = u.piece.promoted;
        self.cell[to] = p;
        self.move_piece(to, from);
        let mut q = self.cell[from];
        q.moved = u.piece.moved;
        self.cell[from] = q;
        if !q.moved && (q.kind == KING || q.kind == ROOK) {
            self.hash ^= k.castle[q.color as usize * NSQ + from];
        }
        if u.captured.color != NONE {
            let cs = mv.cap as usize;
            let mut cp = u.captured;
            cp.seq = self.next_seq; // Python re-adds it at the end of its dict
            self.next_seq += 1;
            self.cell[cs] = cp;
            self.hash ^= ph(&u.captured, cs);
            if u.captured.kind == KING {
                self.king[u.captured.color as usize] = cs as i16;
            }
        }
    }

    // _attacked_by_any_other_color: does a live piece of any colour but
    // `own` attack `s`?
    fn attacked_by_other(&self, s: usize, own: u8) -> bool {
        let g = geo();
        for color in 0..4u8 {
            if color == own {
                continue;
            }
            for &src in g.pawn_src[color as usize][s].iter() {
                let p = &self.cell[src as usize];
                if p.color == color && p.kind == PAWN && !p.zombie {
                    return true;
                }
            }
        }
        for &src in g.knight[s].iter() {
            let p = &self.cell[src as usize];
            if p.color != NONE && p.color != own && p.kind == KNIGHT && !p.zombie {
                return true;
            }
        }
        for &src in g.king[s].iter() {
            let p = &self.cell[src as usize];
            if p.color != NONE && p.color != own && p.kind == KING && !p.zombie {
                return true;
            }
        }
        for line in g.rook_rays[s].iter() {
            for &src in line.iter() {
                let p = &self.cell[src as usize];
                if p.color != NONE {
                    if p.color != own && (p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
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
                    if p.color != own && (p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN) && !p.zombie {
                        return true;
                    }
                    break;
                }
            }
        }
        false
    }

    fn in_check(&self, color: u8) -> bool {
        let k = self.king[color as usize];
        k >= 0 && self.attacked_by_other(k as usize, color)
    }

    // next_to_walking_king
    fn next_to_walking_king(&self, s: usize, color: u8) -> bool {
        for other in 0..4usize {
            if !self.walking[other] || other as u8 == color {
                continue;
            }
            let k = self.king[other];
            if k < 0 {
                continue;
            }
            let (r, c) = (s as i32 / N, s as i32 % N);
            let (kr, kc) = (k as i32 / N, k as i32 % N);
            if (kr - r).abs().max((kc - c).abs()) == 1 {
                return true;
            }
        }
        false
    }

    fn pseudo(&self, from: usize, out: &mut Vec<Mv>) {
        let g = geo();
        let p = self.cell[from];
        let color = p.color;
        let (row, col) = (from as i32 / N, from as i32 % N);
        let push = |out: &mut Vec<Mv>, to: usize, cap: u8| {
            out.push(Mv { from: from as u8, to: to as u8, cap, ..Default::default() });
        };
        match p.kind {
            PAWN => {
                let ci = color as usize;
                let (dr, dc) = PAWN_FORWARD[ci];
                let (nr, nc) = (row + dr, col + dc);
                let promo_row = |r: i32, c: i32| match ci {
                    0 => r == 7,
                    2 => r == 6,
                    1 => c == 7,
                    _ => c == 6,
                };
                if inside(nr, nc) && g.playable[sq(nr, nc)] && self.cell[sq(nr, nc)].color == NONE {
                    let to = sq(nr, nc);
                    out.push(Mv { from: from as u8, to: to as u8, cap: NONE, promo: promo_row(nr, nc), ..Default::default() });
                    let start = match ci {
                        0 => row == 1,
                        2 => row == 12,
                        1 => col == 1,
                        _ => col == 12,
                    };
                    if start {
                        let (dr2, dc2) = (row + 2 * dr, col + 2 * dc);
                        if inside(dr2, dc2) && g.playable[sq(dr2, dc2)] && self.cell[sq(dr2, dc2)].color == NONE {
                            push(out, sq(dr2, dc2), NONE);
                        }
                    }
                }
                for &(cr, cc) in PAWN_CAPTURES[ci].iter() {
                    let (nr, nc) = (row + cr, col + cc);
                    if !inside(nr, nc) || !g.playable[sq(nr, nc)] {
                        continue;
                    }
                    let to = sq(nr, nc);
                    let occ = self.cell[to];
                    if occ.color == NONE {
                        for owner in 0..4usize {
                            if owner == ci || self.ep_pass[owner] != to as i16 {
                                continue;
                            }
                            let ps = self.ep_pawn[owner];
                            let victim = self.cell[ps as usize];
                            if victim.color == owner as u8 && victim.kind == PAWN && !victim.zombie {
                                out.push(Mv { from: from as u8, to: to as u8, cap: ps as u8, ep: true, promo: promo_row(nr, nc), ..Default::default() });
                            }
                        }
                    } else if occ.color != color {
                        out.push(Mv { from: from as u8, to: to as u8, cap: to as u8, promo: promo_row(nr, nc), ..Default::default() });
                    }
                }
            }
            KNIGHT | KING => {
                let list = if p.kind == KNIGHT { &g.knight[from] } else { &g.king[from] };
                for &t in list.iter() {
                    let t = t as usize;
                    if !g.playable[t] {
                        continue;
                    }
                    let occ = self.cell[t];
                    if occ.color == NONE {
                        push(out, t, NONE);
                    } else if occ.color != color {
                        push(out, t, t as u8);
                    }
                }
            }
            _ => {
                let rook_like = p.kind == ROOK || p.kind == QUEEN || p.kind == DQUEEN;
                let bishop_like = p.kind == BISHOP || p.kind == QUEEN || p.kind == DQUEEN;
                let walk = |lines: &[Line; 4], out: &mut Vec<Mv>| {
                    for line in lines.iter() {
                        for &t in line.iter() {
                            let t = t as usize;
                            let occ = self.cell[t];
                            if occ.color == NONE {
                                push(out, t, NONE);
                                continue;
                            }
                            if occ.color != color {
                                push(out, t, t as u8);
                            }
                            break;
                        }
                    }
                };
                if rook_like {
                    walk(&g.rook_rays[from], out);
                }
                if bishop_like {
                    walk(&g.bishop_rays[from], out);
                }
            }
        }
    }

    fn castling(&self, color: u8, out: &mut Vec<Mv>) {
        let ksq = self.king[color as usize];
        if ksq < 0 {
            return;
        }
        let kp = self.cell[ksq as usize];
        if kp.moved || kp.zombie || kp.kind != KING {
            return;
        }
        for &(kh, rh, kt, rt) in CASTLING[color as usize].iter() {
            let kh_s = sq(kh.0, kh.1);
            if ksq as usize != kh_s {
                continue;
            }
            let rh_s = sq(rh.0, rh.1);
            let rook = self.cell[rh_s];
            if rook.color != color || rook.kind != ROOK || rook.moved || rook.zombie {
                continue;
            }
            // squares strictly between king home and rook home empty
            let dr = (rh.0 > kh.0) as i32 - (rh.0 < kh.0) as i32;
            let dc = (rh.1 > kh.1) as i32 - (rh.1 < kh.1) as i32;
            let (mut r, mut c) = (kh.0 + dr, kh.1 + dc);
            let mut blocked = false;
            while (r, c) != rh {
                if self.cell[sq(r, c)].color != NONE {
                    blocked = true;
                    break;
                }
                r += dr;
                c += dc;
            }
            if blocked {
                continue;
            }
            let crossed = sq(kh.0 + (kt.0 > kh.0) as i32 - (kt.0 < kh.0) as i32,
                             kh.1 + (kt.1 > kh.1) as i32 - (kt.1 < kh.1) as i32);
            if self.attacked_by_other(crossed, color) || self.attacked_by_other(sq(kt.0, kt.1), color) {
                continue;
            }
            out.push(Mv {
                from: kh_s as u8,
                to: sq(kt.0, kt.1) as u8,
                cap: NONE,
                castle: true,
                rook_from: rh_s as u8,
                rook_to: sq(rt.0, rt.1) as u8,
                ..Default::default()
            });
        }
    }

    /// A move that cannot leave `color`'s king in check without a test: the
    /// king is not in check now, a piece that is not the king moves (not en
    /// passant, not castling), and it stands on no line through the king, so
    /// vacating its square opens nothing; what it lands on can only block.
    #[inline(always)]
    fn surely_safe(&self, mv: &Mv, kind: u8, king: i16, in_check: bool) -> bool {
        if in_check || kind == KING || mv.ep || mv.castle {
            return false;
        }
        let (fr, fc) = (mv.from as i32 / N, mv.from as i32 % N);
        let (kr, kc) = (king as i32 / N, king as i32 % N);
        let (dr, dc) = ((fr - kr).abs(), (fc - kc).abs());
        dr != 0 && dc != 0 && dr != dc
    }

    // generate_all_legal_moves for `color` (legality by make/undo)
    fn legal(&mut self, color: u8, out: &mut Vec<Mv>) {
        let mut tmp: Vec<Mv> = Vec::with_capacity(64);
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
                out.extend_from_slice(&tmp);
                continue;
            }
            let king = self.king[color as usize];

            for i in 0..tmp.len() {
                let mv = tmp[i];
                if self.surely_safe(&mv, p.kind, king, in_check) {
                    out.push(mv);
                    continue;
                }
                let u = self.make(mv);
                let bad = self.in_check(color)
                    || (p.kind == KING && self.next_to_walking_king(mv.to as usize, color));
                self.undo(&u);
                if !bad {
                    out.push(mv);
                }
            }
            if p.kind == KING && !in_check && !p.moved && !tmp.is_empty() {
                self.castling(color, out);
            }
        }
    }
}

// ------------------------------------------------------------------ FFI

fn read_pos(cells: *const u8, ep: *const i16, hash: u64, turn: u8, walking: u8) -> Pos {
    let mut pos = Pos {
        cell: [EMPTY; NSQ],
        ep_pass: [-1; 4],
        ep_pawn: [-1; 4],
        hash,
        turn,
        walking: [false; 4],
        king: [-1; 4],
        next_seq: 1000,
    };
    let cells = unsafe { std::slice::from_raw_parts(cells, NSQ * 4) };
    let ep = unsafe { std::slice::from_raw_parts(ep, 8) };
    for s in 0..NSQ {
        let color = cells[s * 4];
        if color == NONE {
            continue;
        }
        let flags = cells[s * 4 + 2];
        let p = Piece {
            color,
            kind: cells[s * 4 + 1],
            moved: flags & 1 != 0,
            zombie: flags & 2 != 0,
            promoted: flags & 4 != 0,
            active: flags & 8 != 0,
            id: cells[s * 4 + 3],
            seq: cells[s * 4 + 3] as u32,
        };
        pos.cell[s] = p;
        if p.kind == KING && pos.king[color as usize] < 0 {
            pos.king[color as usize] = s as i16;
        }
    }
    for c in 0..4 {
        pos.ep_pass[c] = ep[c * 2];
        pos.ep_pawn[c] = ep[c * 2 + 1];
        pos.walking[c] = walking & (1 << c) != 0;
    }
    pos
}

/// Give the library the Zobrist tables of the Python engine, so both
/// compute the same hashes. piece: 4*7*196, castle: 4*196, ep: 4*196, turn: 4.
#[no_mangle]
pub extern "C" fn fs_init(piece: *const u64, castle: *const u64, ep: *const u64, turn: *const u64) {
    let mk = |p: *const u64, n: usize| unsafe { std::slice::from_raw_parts(p, n).to_vec() };
    let t = unsafe { std::slice::from_raw_parts(turn, 4) };
    let _ = KEYS.set(Keys {
        piece: mk(piece, 4 * 7 * NSQ),
        castle: mk(castle, 4 * NSQ),
        ep: mk(ep, 4 * NSQ),
        turn: [t[0], t[1], t[2], t[3]],
    });
    geo();
}

/// The legal moves of `color`; each is packed as
/// from | to << 8 | promo << 16 | castle << 17 | ep << 18. Returns the
/// count (the output holds at most `cap`).
#[no_mangle]
pub extern "C" fn fs_legal(
    cells: *const u8, ep: *const i16, hash: u64, turn: u8, walking: u8,
    color: u8, out: *mut u32, cap: usize,
) -> i32 {
    let mut pos = read_pos(cells, ep, hash, turn, walking);
    let mut moves = Vec::new();
    pos.legal(color, &mut moves);
    for (i, m) in moves.iter().enumerate().take(cap) {
        let packed = m.from as u32 | (m.to as u32) << 8 | (m.promo as u32) << 16
            | (m.castle as u32) << 17 | (m.ep as u32) << 18;
        unsafe { *out.add(i) = packed };
    }
    moves.len() as i32
}

fn next_color(turn: u8, active: u8) -> u8 {
    for step in 1..=4u8 {
        let c = (turn + step) % 4;
        if active & (1 << c) != 0 {
            return c;
        }
    }
    (turn + 1) % 4
}

fn perft(pos: &mut Pos, depth: u32, active: u8, bufs: &mut Vec<Vec<Mv>>, sum: &mut u64) -> u64 {
    if depth == 0 {
        *sum = sum.wrapping_add(pos.hash);
        return 1;
    }
    let mut moves = std::mem::take(&mut bufs[depth as usize]);
    moves.clear();
    let color = pos.turn;
    pos.legal(color, &mut moves);
    let mut nodes = 0;
    let k = keys();
    for i in 0..moves.len() {
        let u = pos.make(moves[i]);
        let prev_turn = pos.turn;
        pos.hash ^= k.turn[prev_turn as usize];
        pos.turn = next_color(prev_turn, active);
        pos.hash ^= k.turn[pos.turn as usize];
        nodes += perft(pos, depth - 1, active, bufs, sum);
        pos.hash ^= k.turn[pos.turn as usize];
        pos.turn = prev_turn;
        pos.hash ^= k.turn[prev_turn as usize];
        pos.undo(&u);
    }
    bufs[depth as usize] = moves;
    nodes
}

/// Leaf count of the legal-move tree to `depth` plies (turns rotate over
/// the colours in the `active` bit mask); `checksum` receives the wrapping
/// sum of the leaf hashes.
#[no_mangle]
pub extern "C" fn fs_perft(
    cells: *const u8, ep: *const i16, hash: u64, turn: u8, walking: u8,
    active: u8, depth: u32, checksum: *mut u64,
) -> u64 {
    let mut pos = read_pos(cells, ep, hash, turn, walking);
    let mut bufs: Vec<Vec<Mv>> = (0..=depth as usize).map(|_| Vec::with_capacity(128)).collect();
    let mut sum = 0u64;
    let n = perft(&mut pos, depth, active, &mut bufs, &mut sum);
    unsafe { *checksum = sum };
    n
}
