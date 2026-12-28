//! The F- and R-symbol contractions of the Cartan engine
//! (`docs/gauge_cartan.md` §6). The gates on completed blocks (§7, gates 6
//! and 7) are in the rounding layer, [`crate::rounding::blocks`].
//!
//! The F-symbol is the contraction of four Clebsch–Gordan tensors over their
//! magnetic indices, leaving four outer multiplicity indices `[μ, ν, κ, λ]`
//! (SUNRepresentations.jl `sector.jl:_Fsymbol`, `:58-89`; the contraction wiring
//! and axis order match TensorKitSectors `sectors.jl:Fsymbol_from_fusiontensor`,
//! `:406-418`). The CGC are real, so conjugation is the identity and is elided.
//!
//! # Exact contraction: sparse joins in integers
//!
//! CGC are sparse, and each F/R element is a sum over matched magnetic-index
//! keys, so the contraction is a sequence of sparse joins over shared magnetic
//! indices, whose entries are grouped by index ([`Grouped`]). Every CGC entry
//! is `X·√(ρ_μ n^a n^b/n^c)` with an integer `X` (the exact channel,
//! `docs/gauge_cartan.md` §9), and with `n = ν g/Δ` the square roots of a
//! contraction factor out: the entry is an integer sum `S` under one radical
//! per leg ([`RadicalBlock`]). The sums are exact, so their order is free; the
//! block is rounded once, in the rounding layer.

mod accum;

use malachite_base::num::arithmetic::traits::Gcd;
use malachite_nz::natural::Natural;

use crate::exact::limbs::{mul_into, trimmed_words};
use crate::exact::radical::{RadicalBlock, Radicand};
use crate::lie::general::cgc::exact::{ColumnCoords, ExactCgc, HighestColumn, NormTable};
use accum::{choose, Bounds, JoinAcc, Plan, Side, Signed, SumAcc};

/// One nonzero entry of a sparse CGC channel: `value` at public magnetic
/// indices `(m1, m2, m3)` and outer-multiplicity `mu` (`docs/gauge_cartan.md`
/// §4.7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MEntry {
    /// 0-based magnetic index in the left factor.
    pub m1: u32,
    /// 0-based magnetic index in the right factor.
    pub m2: u32,
    /// 0-based magnetic index in the coupled irrep.
    pub m3: u32,
    /// 0-based outer-multiplicity index (trailing axis).
    pub mu: u32,
    /// The coefficient, rounded once.
    pub value: f64,
}

use crate::lie::LieError;

/// A rounded CGC, F or R value that failed a generation gate. The gates only
/// verify; a failing value is never repaired or returned.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum GateError {
    /// A CGC entry outside its index range or off its weight.
    Support,
    /// A nonfinite entry or residual in `gate`.
    NonFinite { gate: &'static str },
    /// The largest residual of `gate` exceeds its tolerance.
    Residual { gate: &'static str, residual: f64 },
}

impl std::fmt::Display for GateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Support => f.write_str("CGC entry outside its index range or weight"),
            Self::NonFinite { gate } => write!(f, "{gate} gate: nonfinite value"),
            Self::Residual { gate, residual } => {
                write!(f, "{gate} gate: residual {residual:e} exceeds tolerance")
            }
        }
    }
}

impl std::error::Error for GateError {}

// ---------------------------------------------------------------------------
// F (sector.jl:_Fsymbol, :58-89) and R (:91-110) in exact integers.
// ---------------------------------------------------------------------------

/// The inputs of one F block: the full channels `A = (a,b,e)` and
/// `C = (b,c,f)`, the seed columns `B = (e,c,d)` and `D = (a,f,d)` (engine
/// index 0 of `d`), the norm tables of `a, b, c, d` and the four
/// multiplicities.
pub(crate) struct FInputs<'a> {
    pub(crate) a: &'a ExactCgc,
    pub(crate) cb: &'a ExactCgc,
    pub(crate) b: &'a HighestColumn,
    pub(crate) d: &'a HighestColumn,
    pub(crate) norms: [&'a NormTable; 4],
    pub(crate) dims: [usize; 4],
}

/// The inputs of one R block: the seed columns of `(a,b,c)` and `(b,a,c)`,
/// the norm tables of `a, b, c` and `N^c_{ab}`.
pub(crate) struct RInputs<'a> {
    pub(crate) ab: &'a HighestColumn,
    pub(crate) ba: &'a HighestColumn,
    pub(crate) norms: [&'a NormTable; 3],
    pub(crate) n: usize,
}

/// Significant bits of little-endian words.
fn bit_len(w: &[u64]) -> u64 {
    let w = trimmed_words(w);
    w.last().map_or(0, |&top| {
        64 * w.len() as u64 - u64::from(top.leading_zeros())
    })
}

/// The most significant bits of any of `mags`.
fn widest<'a>(mags: impl Iterator<Item = &'a [u64]>) -> u64 {
    mags.map(bit_len).max().unwrap_or(0)
}

/// Entry `j` of `col`, read in place.
fn entry<'a>(col: &ColumnCoords<'a>, j: usize) -> Signed<'a> {
    Signed {
        neg: col.is_negative(j),
        mag: col.magnitude(j),
    }
}

/// The entries `(m_a, m_b, m_c, μ, X)` of an exact channel at the `m_c` that
/// the seeds `by_mc` reach.
fn channel_entries<'a, T: Copy>(
    ch: &'a ExactCgc,
    by_mc: &'a Grouped<T>,
) -> impl Iterator<Item = (u32, u32, u32, usize, Signed<'a>)> + Clone + 'a {
    (0..ch.column_ends().len())
        .map(|k| ch.column_coords(k))
        .filter(|col| !by_mc.get(col.mc() as u32).is_empty())
        .flat_map(|col| {
            let (mc, mu) = (col.mc() as u32, col.mu());
            (0..col.pairs().len()).map(move |j| {
                let (ma, mb) = col.pairs()[j];
                (ma, mb, mc, mu, entry(&col, j))
            })
        })
}

/// Every entry `(m_a, m_b, μ, X)` of a seed set.
fn seed_entries(
    s: &HighestColumn,
) -> impl Iterator<Item = (u32, u32, usize, Signed<'_>)> + Clone + '_ {
    (0..s.mult()).flat_map(move |mu| {
        let col = s.column_coords(mu);
        (0..col.pairs().len()).map(move |j| {
            let (ma, mb) = col.pairs()[j];
            (ma, mb, mu, entry(&col, j))
        })
    })
}

/// Items grouped by a magnetic index, each group in its input order.
struct Grouped<T> {
    /// The end of every group; a group starts where the one before it ends.
    ends: Vec<usize>,
    items: Vec<T>,
}

impl<T: Copy> Grouped<T> {
    /// `items` by `key`, below `n`: a counting sort, linear in both. It is
    /// stable, so grouping by one index and then by another sorts by both.
    fn new(n: usize, items: impl Iterator<Item = T> + Clone, key: impl Fn(&T) -> u32) -> Self {
        let mut ends = vec![0usize; n];
        for x in items.clone() {
            ends[key(&x) as usize] += 1;
        }
        let mut start = 0;
        for e in &mut ends {
            start += std::mem::replace(e, start);
        }
        let mut sorted: Vec<T> = items.clone().next().map_or(Vec::new(), |x| vec![x; start]);
        for x in items {
            let at = &mut ends[key(&x) as usize];
            sorted[*at] = x;
            *at += 1;
        }
        Self {
            ends,
            items: sorted,
        }
    }

    fn get(&self, k: u32) -> &[T] {
        let k = k as usize;
        let start = if k == 0 { 0 } else { self.ends[k - 1] };
        &self.items[start..self.ends[k]]
    }

    /// How many groups are nonempty.
    fn occupied(&self) -> u64 {
        (0..self.ends.len() as u32)
            .filter(|&k| !self.get(k).is_empty())
            .count() as u64
    }

    /// The items sorted by `key` and then by the present grouping.
    fn regroup(self, n: usize, key: impl Fn(&T) -> u32) -> Self {
        Self::new(n, self.items.iter().copied(), key)
    }
}

fn seed_vertices(s: &HighestColumn) -> Vec<Radicand> {
    (0..s.mult())
        .map(|mu| s.column_coords(mu).vertex().clone())
        .collect()
}

/// `v·w` into `v`, through `tmp`.
fn scale(v: &mut Vec<u64>, w: &[u64], tmp: &mut Vec<u64>) {
    tmp.clear();
    tmp.resize(v.len() + w.len(), 0);
    mul_into(v, w, tmp);
    let len = trimmed_words(tmp).len();
    tmp.truncate(len);
    std::mem::swap(v, tmp);
}

/// `Π_k ν_k[m_k]` into `out`.
fn weight(out: &mut Vec<u64>, parts: &[&[u64]], tmp: &mut Vec<u64>) {
    out.clear();
    out.push(1);
    for p in parts {
        scale(out, p, tmp);
    }
}

/// `ρ_common = (q·Π g / (Π Δ · p))²` for the top norm `p/q` of the coupled
/// label and the tables of the summed labels, reduced by one gcd.
fn common(top: &NormTable, summed: &[&NormTable]) -> Result<Radicand, LieError> {
    let (p, q) = top.norm[top.top as usize].magnitudes();
    let (mut num, mut den): (Natural, Natural) = (q.into_owned(), p.into_owned());
    for t in summed {
        num *= t.content();
        den *= t.den();
    }
    let g = (&num).gcd(&den);
    let (num, den) = (num / &g, den / &g);
    Radicand::new(&num * &num, &den * &den).ok_or(LieError::LabelOverflow)
}

/// `F^{abc}_d[e, f]` as an exact radical block (`docs/gauge_cartan.md` §9):
///
/// ```text
/// AB[(m_a,m_b,m_c)][μ,ν] = Σ_{m_e} X_A[m_a,m_b,m_e,μ]·X_B[m_e,m_c,ν]
/// CD[(m_a,m_b,m_c)][κ,λ] = Σ_{m_f} X_C[m_b,m_c,m_f,κ]·X_D[m_a,m_f,λ]
/// S[μ,ν,κ,λ]             = Σ_{(m_a,m_b,m_c)} ν_a ν_b ν_c·AB·CD
/// ```
///
/// with entry `sign(S)·√(S²·ρ_common·ρ_A[μ]ρ_B[ν]ρ_C[κ]ρ_D[λ])`. An empty
/// vertex gives the zero block of its dimensions (the reference semantics).
/// Allocates per block, never per term, unless a bound selects the
/// malachite path ([`accum::Plan::Big`]), which is slow.
pub(crate) fn f_exact(x: &FInputs<'_>) -> Result<RadicalBlock<4>, LieError> {
    let dims = x.dims;
    if dims.contains(&0) {
        return RadicalBlock::zeros(dims).ok_or(LieError::LabelOverflow);
    }
    let [n1, n2, n3, n4] = dims;
    let (n12, n34) = (n1 * n2, n3 * n4);
    let [na, nb, nc, nd] = x.norms;
    let ([da, db, de], [_, dc, df]) = (x.a.dims(), x.cb.dims());
    // B by m_e and D by m_f; then A by (m_b, m_a) and C by (m_b, m_c). Seeds
    // may reach little of a full channel, so only the entries of A and C that
    // share their m_e, m_a or m_f, m_c with one are copied.
    let b = Grouped::new(de, seed_entries(x.b), |t| t.0);
    let d = Grouped::new(df, seed_entries(x.d), |t| t.1);
    let (mut has_a, mut has_c) = (vec![false; da], vec![false; dc]);
    d.items.iter().for_each(|t| has_a[t.0 as usize] = true);
    b.items.iter().for_each(|t| has_c[t.1 as usize] = true);
    let a = channel_entries(x.a, &b).filter(|t| has_a[t.0 as usize]);
    let a = Grouped::new(da, a, |t| t.0).regroup(db, |t| t.1);
    let c = channel_entries(x.cb, &d).filter(|t| has_c[t.1 as usize]);
    let c = Grouped::new(dc, c, |t| t.1).regroup(db, |t| t.0);
    let plan = choose(&Bounds {
        sides: [
            Side::Joined {
                bits: [
                    widest(a.items.iter().map(|t| t.4.mag)),
                    widest(b.items.iter().map(|t| t.3.mag)),
                ],
                terms: b.occupied(),
            },
            Side::Joined {
                bits: [
                    widest(c.items.iter().map(|t| t.4.mag)),
                    widest(d.items.iter().map(|t| t.3.mag)),
                ],
                terms: d.occupied(),
            },
        ],
        w_bits: na.nu().max_bits() + nb.nu().max_bits() + nc.nu().max_bits(),
        // One product per key, and no more keys than products of `AB`; the
        // count only guards the lazy columns, so it needs no tighter bound.
        terms: a.items.iter().map(|t| b.get(t.2).len() as u64).sum(),
    });
    let mut ab = JoinAcc::new(&plan, 0);
    let mut cd = JoinAcc::new(&plan, 0);
    let w_on_left = !matches!(
        plan,
        Plan::Fixed {
            w_on_left: false,
            ..
        }
    );
    let mut sum = SumAcc::new(&plan, crate::lie::checked_size(dims)?);
    let (mut l, mut r) = (
        vec![(false, Vec::new()); n12],
        vec![(false, Vec::new()); n34],
    );
    let (mut w, mut tmp) = (Vec::new(), Vec::new());
    // One m_b at a time. AB meets its keys by m_a and CD meets them by m_c, so
    // the keys of one m_c are chained: `at_c` holds the newest and each key,
    // `(m_a, m_c, before)`, the one before it.
    const NONE: usize = usize::MAX;
    let mut keys: Vec<(u32, u32, usize)> = Vec::new();
    let (mut at_a, mut at_c) = (vec![NONE; da], vec![NONE; dc]);
    for mb in 0..db as u32 {
        for row in a.get(mb).chunk_by(|s, t| s.0 == t.0) {
            let first = keys.len();
            for &(ma, _, me, mu, sa) in row {
                for &(_, mc, nu, sb) in b.get(me) {
                    let at = &mut at_c[mc as usize];
                    if *at == NONE || *at < first {
                        keys.push((ma, mc, *at));
                        *at = keys.len() - 1;
                        ab.grow(crate::lie::checked_size([keys.len(), n12])?);
                    }
                    ab.add(*at * n12 + mu * n2 + nu, sa, sb);
                }
            }
        }
        cd.grow(crate::lie::checked_size([keys.len(), n34])?);
        for column in c.get(mb).chunk_by(|s, t| s.1 == t.1) {
            let newest = at_c[column[0].1 as usize];
            let mut i = newest;
            while let Some(&(ma, _, before)) = keys.get(i) {
                at_a[ma as usize] = i;
                i = before;
            }
            for &(_, _, mf, kappa, sc) in column {
                for &(ma, _, lambda, sd) in d.get(mf) {
                    let i = at_a[ma as usize];
                    if i != NONE {
                        cd.add(i * n34 + kappa * n4 + lambda, sc, sd);
                    }
                }
            }
            i = newest;
            while let Some(&(ma, _, before)) = keys.get(i) {
                at_a[ma as usize] = NONE;
                i = before;
            }
        }
        for (i, (ma, mc, _)) in keys.drain(..).enumerate() {
            at_c[mc as usize] = NONE;
            // Taking a cell clears it for the next m_b.
            for (c, (neg, mag)) in l.iter_mut().enumerate() {
                *neg = ab.take(i * n12 + c, mag);
            }
            for (c, (neg, mag)) in r.iter_mut().enumerate() {
                *neg = cd.take(i * n34 + c, mag);
            }
            if r.iter().all(|(_, m)| m.is_empty()) {
                continue;
            }
            let parts = [
                na.nu().magnitude(ma as usize),
                nb.nu().magnitude(mb as usize),
                nc.nu().magnitude(mc as usize),
            ];
            weight(&mut w, &parts, &mut tmp);
            for (_, mag) in if w_on_left { &mut l } else { &mut r } {
                scale(mag, &w, &mut tmp);
            }
            for (p, (ln, lm)) in l.iter().enumerate().filter(|(_, (_, m))| !m.is_empty()) {
                for (q, (rn, rm)) in r.iter().enumerate().filter(|(_, (_, m))| !m.is_empty()) {
                    sum.add(
                        p * n34 + q,
                        Signed { neg: *ln, mag: lm },
                        Signed { neg: *rn, mag: rm },
                    );
                }
            }
        }
    }
    let legs = [
        x.a.vertices().cloned().collect(),
        seed_vertices(x.b),
        x.cb.vertices().cloned().collect(),
        seed_vertices(x.d),
    ];
    RadicalBlock::from_legs(dims, sum.finish(), legs, common(nd, &[na, nb, nc])?)
        .ok_or(LieError::LabelOverflow)
}

/// `R^{ab}_c` as an exact radical block:
/// `T[μ,ν] = Σ_{(m_a,m_b)} ν_a ν_b·X_{ab}[m_a,m_b,μ]·X_{ba}[m_b,m_a,ν]` over
/// the seed pairs (engine index 0 of `c`), with entry
/// `sign(T)·√(T²·ρ_common·ρ_{ab}[μ]ρ_{ba}[ν])`. `N = 0` is the empty block.
pub(crate) fn r_exact(x: &RInputs<'_>) -> Result<RadicalBlock<2>, LieError> {
    let n = x.n;
    if n == 0 {
        return RadicalBlock::zeros([0, 0]).ok_or(LieError::LabelOverflow);
    }
    let [na, nb, nc] = x.norms;
    let bits = |s| widest(seed_entries(s).map(|t| t.3.mag));
    let plan = choose(&Bounds {
        sides: [
            Side::Direct { bits: bits(x.ab) },
            Side::Direct { bits: bits(x.ba) },
        ],
        w_bits: na.nu().max_bits() + nb.nu().max_bits(),
        // One product per pair, and no more pairs than entries.
        terms: seed_entries(x.ba).count() as u64,
    });
    let w_on_left = !matches!(
        plan,
        Plan::Fixed {
            w_on_left: false,
            ..
        }
    );
    // The side that `w` multiplies leads, so each of its entries is scaled
    // once; the other is sorted by the leader's pairs. The leader's pairs
    // ascend within one multiplicity index, so each search gallops from the
    // last. Why not `Grouped`: a seed column may have far fewer entries than
    // `a` and `b` have states.
    let ((lead, n1), (other, n2)) = if w_on_left {
        ((x.ab, na), (x.ba, nb))
    } else {
        ((x.ba, nb), (x.ab, na))
    };
    let mut other: Vec<_> = seed_entries(other).collect();
    other.sort_unstable_by_key(|t| (t.1, t.0));
    let mut sum = SumAcc::new(&plan, crate::lie::checked_size([n, n])?);
    let (mut w, mut tmp, mut side) = (Vec::new(), Vec::new(), Vec::new());
    let (mut at, mut last) = (0, (0, 0));
    for (m1, m2, i, s) in seed_entries(lead) {
        if (m1, m2) < last {
            at = 0;
        }
        last = (m1, m2);
        let mut step = 1;
        while other.get(at + step).is_some_and(|t| (t.1, t.0) < last) {
            at += step;
            step *= 2;
        }
        let end = other.len().min(at + step + 1);
        at += other[at..end].partition_point(|t| (t.1, t.0) < last);
        let list = &other[at..];
        let mut equal = list
            .iter()
            .take_while(|t| (t.1, t.0) == (m1, m2))
            .peekable();
        if equal.peek().is_none() {
            continue;
        }
        let parts = [
            n1.nu().magnitude(m1 as usize),
            n2.nu().magnitude(m2 as usize),
        ];
        weight(&mut w, &parts, &mut tmp);
        side.clear();
        side.extend_from_slice(trimmed_words(s.mag));
        scale(&mut side, &w, &mut tmp);
        let scaled = Signed {
            neg: s.neg,
            mag: &side,
        };
        for &(_, _, j, t) in equal {
            let cell = if w_on_left { i * n + j } else { j * n + i };
            sum.add(cell, scaled, t);
        }
    }
    let legs = [seed_vertices(x.ab), seed_vertices(x.ba)];
    RadicalBlock::from_legs([n, n], sum.finish(), legs, common(nc, &[na, nb])?)
        .ok_or(LieError::LabelOverflow)
}
