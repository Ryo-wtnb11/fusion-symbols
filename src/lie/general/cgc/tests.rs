//! Independent oracles (`docs/gauge_cartan.md` §8, oracles 3, 5, 7–9): the
//! Brauer–Klimyk counts of oracle 3, exact isometry and intertwining checked with
//! a separately written coproduct, CGC entries derived by hand, the
//! pentagon/hexagon/unitarity gates through `frcore`, and `κ_a` against the
//! sign of `F^{a ā a}_a[𝟙, 𝟙]`.

use super::exact::NormTable;
use super::*;
use crate::cache::Label;
use crate::category::{
    f_unitarity_residual, hexagon_residual, BraidingStyle, FBlock, FusionCategory, FusionStyle,
    RBlock, SymbolBlock,
};
use crate::lie::general::family::RequestModules;
use crate::lie::general::GeneralFamily;
use crate::rounding::cgc::{
    check_rounded, gate_bytes, gate_replaced, round_channel, support_runs, worst, BlockEntry,
    GateBlock, GateCounts, GATE_ALLOWANCE, SUPPORT_CHUNK_OVERRIDE, SUPPORT_SECTIONS,
};
#[cfg(feature = "lie-generated")]
use crate::rounding::cgc::{isometry_block, GateScratch};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

/// The exact channel and the rounded view of a fresh channel through the
/// production layers: the descent, the three norm tables and the one
/// column stage that writes and rounds, with no vertex sign and no gate.
pub(crate) fn fresh_channel(
    data: &CartanData,
    a: &Ladders,
    b: &Ladders,
    c: &Ladders,
    n: usize,
    mut exec: Option<&mut threadteam::Exec<'_>>,
) -> Result<(exact::ExactCgc, Vec<MEntry>), LieError> {
    let pending = exact_columns(data, a, b, c, n, false, exec.as_deref_mut())?;
    let norms = [NormTable::new(a)?, NormTable::new(b)?, NormTable::new(c)?];
    let (exact, view) = crate::lie::general::family::write_and_round(
        pending,
        [a.dim(), b.dim(), c.dim()],
        [&norms[0], &norms[1], &norms[2]],
        exec,
    );
    Ok((exact, view.entries.into_vec()))
}

/// The rounded view of [`fresh_channel`].
pub(crate) fn rounded_entries(
    data: &CartanData,
    a: &Ladders,
    b: &Ladders,
    c: &Ladders,
    n: usize,
    exec: Option<&mut threadteam::Exec<'_>>,
) -> Result<Vec<MEntry>, LieError> {
    Ok(fresh_channel(data, a, b, c, n, exec)?.1)
}

const G7: [i64; 2] = [1, 0];
const G14: [i64; 2] = [0, 1];
const G27: [i64; 2] = [2, 0];
const G64: [i64; 2] = [1, 1];
const G77: [i64; 2] = [0, 2];
const G77P: [i64; 2] = [3, 0];

fn unit(rank: usize, i: usize) -> Vec<i64> {
    let mut l = vec![0; rank];
    l[i] = 1;
    l
}

fn q(n: i64, d: i64) -> Q {
    Q::from(malachite_q::Rational::from_integers(n.into(), d.into()))
}

/// `x ↦ X x` with `X` from L2's stored `F` (a vector keyed by `(m_a, m_b)`).
type Vector = BTreeMap<(usize, usize), Q>;

fn add(v: &mut Vector, k: (usize, usize), x: Q) {
    let e = v.entry(k).or_insert_with(|| Q::from(0));
    *e += x;
    if e.is_zero() {
        v.remove(&k);
    }
}

/// `Δ(x) = x ⊗ 1 + 1 ⊗ x`, written independently of the engine's coproduct.
fn delta(op_a: &Op, op_b: &Op, v: &Vector) -> Vector {
    let mut out = Vector::new();
    for (&(p, r), x) in v {
        for (p2, y) in &op_a[p] {
            add(&mut out, (*p2, r), x * y);
        }
        for (r2, y) in &op_b[r] {
            add(&mut out, (p, *r2), x * y);
        }
    }
    out
}

fn as_vector(ch: &ExactChannel, c: &Ladders, mc: usize, mu: usize) -> Vector {
    let mut v = Vector::new();
    for (&pq, x) in ch.spaces[c.space[mc]].pairs.iter().zip(&ch.phi[mc][mu]) {
        if !x.is_zero() {
            v.insert(pq, x.clone());
        }
    }
    v
}

fn weight(m: &Ladders, i: usize) -> &[i64] {
    &m.module.weights[m.space[i]].mu
}

/// §8 oracle 5 for one channel: in the rational coordinates,
/// `⟨Φ'_μ b_m, Φ'_ν b_m′⟩ = δ_μν δ_mm′ N_μ n^c_m` with `Φ' = √N Φ`,
/// `Δ(x) Φ' = Φ' x` for every `e_j` and `f_j`, and the weight support rule.
fn check_channel(fam: &GeneralFamily, a: &[i64], b: &[i64], c: &[i64], n: usize) {
    let (ch, ma, mb, mc) = fam.channel(a, b, c).unwrap();
    assert_eq!(ch.mult, n, "§4.2 N gate for {a:?}⊗{b:?}→{c:?}");
    check_exact(&ch, &ma, &mb, &mc);
}

/// The exact identities of [`check_channel`] on a built channel, for any
/// basis of the three modules.
pub(crate) fn check_exact(ch: &ExactChannel, ma: &Ladders, mb: &Ladders, mc: &Ladders) {
    let n = ch.mult;
    let (a, b, c) = (
        &ma.module.weights[0].mu,
        &mb.module.weights[0].mu,
        &mc.module.weights[0].mu,
    );
    let phi: Vec<Vec<Vector>> = (0..mc.dim())
        .map(|m| (0..n).map(|mu| as_vector(ch, mc, m, mu)).collect())
        .collect();
    for (m, per_mu) in phi.iter().enumerate() {
        // Weight support.
        for v in per_mu {
            for &(p, r) in v.keys() {
                let sum: Vec<i64> = weight(ma, p)
                    .iter()
                    .zip(weight(mb, r))
                    .map(|(x, y)| x + y)
                    .collect();
                assert_eq!(sum, weight(mc, m));
            }
        }
        // Isometry: different weights have disjoint support, so compare within one.
        for (m2, per_mu2) in phi.iter().enumerate() {
            if mc.space[m] != mc.space[m2] {
                continue;
            }
            for (mu, x) in per_mu.iter().enumerate() {
                for (nu, y) in per_mu2.iter().enumerate() {
                    let got: Q = x
                        .iter()
                        .filter_map(|(k, u)| {
                            y.get(k).map(|w| u * w * &ma.norm[k.0] * &mb.norm[k.1])
                        })
                        .fold(Q::from(0), |acc, x| acc + x);
                    let want = if m == m2 && mu == nu {
                        &ch.seed_norms[mu] * &mc.norm[m]
                    } else {
                        Q::from(0)
                    };
                    assert_eq!(got, want);
                }
            }
        }
        // Intertwining for every generator, including candidates §3.2.3 dropped.
        for (ops_a, ops_b, ops_c) in [
            (&ma.lower, &mb.lower, &mc.lower),
            (&ma.raise, &mb.raise, &mc.raise),
        ] {
            for j in 0..ops_c.len() {
                for (mu, v) in per_mu.iter().enumerate() {
                    let lhs = delta(&ops_a[j], &ops_b[j], v);
                    let mut rhs = Vector::new();
                    for (m2, x) in &ops_c[j][m] {
                        for (k, y) in &phi[*m2][mu] {
                            add(&mut rhs, *k, x * y);
                        }
                    }
                    assert_eq!(lhs, rhs, "{a:?}⊗{b:?}→{c:?} gen {j} m {m} μ {mu}");
                }
            }
        }
    }
}

fn check_product(root: RootSystem, a: &[i64], b: &[i64]) {
    let fam = GeneralFamily::new(root);
    let outcomes: Vec<(Vec<i64>, u32)> = fam
        .product(a, b)
        .unwrap()
        .iter()
        .map(|(c, n)| (c.dynkin().to_vec(), *n))
        .collect();
    for (c, n) in outcomes {
        check_channel(&fam, a, b, &c, n as usize);
    }
}

/// §8 oracle 3, literal decompositions with dimensions from the spec.
fn decomposition(root: RootSystem, a: &[i64], b: &[i64]) -> Vec<(u64, u32)> {
    let fam = GeneralFamily::new(root);
    let product: Vec<(Vec<i64>, u32)> = fam
        .product(a, b)
        .unwrap()
        .iter()
        .map(|(c, n)| (c.dynkin().to_vec(), *n))
        .collect();
    let mut out: Vec<(u64, u32)> = product
        .into_iter()
        .map(|(c, n)| {
            let d = u64::try_from(&fam.data().weyl_dimension(&c).unwrap()).unwrap();
            (d, n)
        })
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn brauer_klimyk_counts_match_the_spec() {
    use RootSystem::G2;
    assert_eq!(
        decomposition(G2, &G7, &G7),
        [(1, 1), (7, 1), (14, 1), (27, 1)]
    );
    assert_eq!(decomposition(G2, &G7, &G14), [(7, 1), (27, 1), (64, 1)]);
    assert_eq!(
        decomposition(G2, &G14, &G14),
        [(1, 1), (14, 1), (27, 1), (77, 1), (77, 1)]
    );
    assert_eq!(
        decomposition(G2, &G27, &G27),
        [
            (1, 1),
            (7, 1),
            (14, 1),
            (27, 2),
            (64, 2),
            (77, 1),
            (77, 1),
            (182, 1),
            (189, 1)
        ]
    );
}

/// §8 oracle 5 for every channel of G2 7⊗7, 7⊗14 and 14⊗14 (the N gate runs inside
/// `descend`).
#[test]
fn g2_small_products_are_exact_isometric_intertwiners() {
    check_product(RootSystem::G2, &G7, &G7);
    check_product(RootSystem::G2, &G7, &G14);
    check_product(RootSystem::G2, &G14, &G14);
}

/// §8 oracle 5 for the multiplicity-2 channels G2 27⊗27 → 27, 64.
#[test]
fn g2_27x27_multiplicity_two_is_exact() {
    let fam = GeneralFamily::new(RootSystem::G2);
    for c in [G27, G64] {
        check_channel(&fam, &G27, &G27, &c, 2);
    }
}

/// §4.3 example: in G2 27⊗27 → 27 the pivots are `[0, 1]`, `Ψ_μ[p_{μ+1}] > 0`,
/// `Ψ_0[p_2] = 0` and `Ψ_1[p_1] ≠ 0`.
#[test]
fn g2_27x27_to_27_pivot_rule() {
    let fam = GeneralFamily::new(RootSystem::G2);
    let (ch, ..) = fam.channel(&G27, &G27, &G27).unwrap();
    assert_eq!(ch.pivots, [0, 1]);
    let psi = &ch.phi[0];
    assert!(psi[0][0].signum().is_gt() && psi[1][1].signum().is_gt());
    assert!(psi[0][1].is_zero());
    assert!(!psi[1][0].is_zero());
}

/// §8 oracle 5 on every channel of E6 `27 ⊗ 27̄ = 1 + 78 + 650`.
#[test]
fn e6_27x27bar_is_exact() {
    let (a, b) = (unit(6, 0), unit(6, 5));
    assert_eq!(
        decomposition(RootSystem::E6, &a, &b),
        [(1, 1), (78, 1), (650, 1)]
    );
    check_product(RootSystem::E6, &a, &b);
}

/// §8 oracle 5 on every channel of E6 `27 ⊗ 27 = 27̄ + 351 + 351′`.
#[test]
fn e6_27x27_is_exact() {
    let v = unit(6, 0);
    assert_eq!(
        decomposition(RootSystem::E6, &v, &v),
        [(27, 1), (351, 1), (351, 1)]
    );
    check_product(RootSystem::E6, &v, &v);
}

/// §8 oracle 5 on E6 `27 ⊗ 78 → 27`.
#[test]
fn e6_27x78_to_27_is_exact() {
    let fam = GeneralFamily::new(RootSystem::E6);
    check_channel(&fam, &unit(6, 0), &unit(6, 1), &unit(6, 0), 1);
}

/// §8 oracle 5 on the non-square F4 channel `26 ⊗ 52 → 26`.
#[test]
fn f4_26x52_to_26_is_exact() {
    let fam = GeneralFamily::new(RootSystem::F4);
    check_channel(&fam, &unit(4, 3), &unit(4, 0), &unit(4, 3), 1);
}

/// §8 oracle 5 on every channel of F4 `26 ⊗ 26 = 1 + 26 + 52 + 273 + 324`.
#[test]
fn f4_26x26_is_exact() {
    let v = unit(4, 3);
    assert_eq!(
        decomposition(RootSystem::F4, &v, &v),
        [(1, 1), (26, 1), (52, 1), (273, 1), (324, 1)]
    );
    check_product(RootSystem::F4, &v, &v);
}

/// §8 oracle 5 on every channel of E7 `56 ⊗ 56 = 1 + 133 + 1463 + 1539`.
#[test]
fn e7_56x56_is_exact() {
    let v = unit(7, 6);
    assert_eq!(
        decomposition(RootSystem::E7, &v, &v),
        [(1, 1), (133, 1), (1463, 1), (1539, 1)]
    );
    check_product(RootSystem::E7, &v, &v);
}

/// §8 oracle 5 on the cheap channels of E8 `248 ⊗ 248`: `→ 1` and `→ 248`.
#[test]
fn e8_248x248_to_1_and_248_is_exact() {
    let v = unit(8, 7);
    let fam = GeneralFamily::new(RootSystem::E8);
    check_channel(&fam, &v, &v, &[0; 8], 1);
    check_channel(&fam, &v, &v, &v, 1);
}

/// §8 oracle 5 on E8 `248 ⊗ 248 → 3875`.
#[test]
#[ignore = "light in release, slow in debug; release only; no CI job"]
fn e8_248x248_to_3875_is_exact() {
    let v = unit(8, 7);
    let fam = GeneralFamily::new(RootSystem::E8);
    check_channel(&fam, &v, &v, &unit(8, 0), 1);
}

/// Gate 2 in both directions: a declared multiplicity above or below the
/// exact nullity, including a declared `N = 0` for a present channel and
/// `N = 1` for an absent one (G2 has `7 ⊗ 7 ↛ 64`).
#[test]
fn nullity_gate_rejects_a_wrong_multiplicity() {
    let data = CartanData::new(RootSystem::G2);
    let m7 = Ladders::new(&data, &G7).unwrap();
    let m14 = Ladders::new(&data, &G14).unwrap();
    let m64 = Ladders::new(&data, &G64).unwrap();
    for (c, l, nullity, multiplicity) in [(&m14, G14, 1, 2), (&m14, G14, 1, 0), (&m64, G64, 0, 1)] {
        let err = ExactChannel::new(&data, &m7, &m7, c, multiplicity)
            .err()
            .unwrap();
        assert_eq!(
            err,
            LieError::from(CgcError::NullityMismatch {
                a: G7.to_vec(),
                b: G7.to_vec(),
                c: l.to_vec(),
                nullity,
                multiplicity
            })
        );
    }
}

/// Gate 3: a vanishing principal ladder is a typed failure, not a sign.
#[test]
fn principal_ladder_gate_rejects_a_zero_ladder() {
    let data = CartanData::new(RootSystem::E6);
    let lambda = unit(6, 0);
    let mut l = Ladders::new(&data, &lambda).unwrap();
    assert_eq!(l.principal_sign(&lambda), Ok(1));
    let low = l.dim() - 1;
    for op in &mut l.lower {
        for col in op.iter_mut() {
            col.retain(|&(t, _)| t != low);
        }
    }
    assert_eq!(
        l.principal_sign(&lambda),
        Err(CgcError::ZeroPrincipalLadder { lambda }.into())
    );
}

/// The product space of `nu` from a fresh scratch.
fn product_space(a: &Ladders, b: &Ladders, nu: &[i64]) -> ProductSpace {
    ProductSpace::new(a, b, nu, &mut ProductScratch::new(a, b))
}

/// The pairs of `a ⊗ b` with weight sum `nu`, enumerated over public indices
/// in a-slow order and returned at engine indices.
fn public_fibre(a: &Ladders, b: &Ladders, nu: &[i64]) -> Vec<(usize, usize)> {
    let (ea, eb) = (a.engine(), b.engine());
    let mut want = Vec::new();
    for &p in &ea {
        for &q in &eb {
            let sum: Vec<i64> = weight(a, p)
                .iter()
                .zip(weight(b, q))
                .map(|(x, y)| x + y)
                .collect();
            if sum == nu {
                want.push((p, q));
            }
        }
    }
    want
}

/// Every weight of `a ⊗ b` reached from `a`'s highest weight, then every
/// weight of `b` shifted down from `b`'s: both repeated and simple fibres.
/// Then the interior weight of both middle weight spaces, which meets many
/// weight-space pairs, and the empty fibre above the highest weight.
fn fibre_weights(a: &Ladders, b: &Ladders) -> Vec<Vec<i64>> {
    let add = |x: &[i64], y: &[i64]| -> Vec<i64> { x.iter().zip(y).map(|(u, v)| u + v).collect() };
    let (wa, wb) = (&a.module.weights, &b.module.weights);
    let mut out: Vec<Vec<i64>> = (wb.iter()).map(|w| add(&w.mu, &wa[0].mu)).collect();
    out.extend((wa.iter()).map(|w| add(&w.mu, &wb.last().unwrap().mu)));
    out.push(add(&wa[wa.len() / 2].mu, &wb[wb.len() / 2].mu));
    let mut above = add(&wa[0].mu, &wb[0].mu);
    above[0] += 1;
    out.push(above);
    out
}

/// The product states of a weight are exactly the pairs of that weight sum
/// in a-slow public order, and row arithmetic finds each at its position,
/// for the Gram–Schmidt (G2, B2) and Gelfand–Tsetlin (A2, A3) bases, unequal
/// and swapped factors, weight spaces of multiplicity above one, interior and
/// empty fibres, and one scratch reused across every fibre of a pair. Only
/// the Gelfand–Tsetlin fibres need the order sort.
#[test]
fn product_space_is_the_weight_fibre_in_a_slow_order() {
    let cases: [(RootSystem, &[i64], &[i64]); 4] = [
        (RootSystem::G2, &G7, &G27),
        (RootSystem::B(2), &[1, 1], &[0, 2]),
        (RootSystem::A(2), &[2, 1], &[1, 1]),
        (RootSystem::A(3), &[1, 0, 1], &[0, 1, 1]),
    ];
    for (root, x, y) in cases {
        let data = CartanData::new(root);
        let mx = Ladders::new(&data, x).unwrap();
        let my = Ladders::new(&data, y).unwrap();
        let repeated = |m: &Ladders| m.module.weights.iter().any(|w| w.norms.len() > 1);
        assert!(repeated(&mx) || repeated(&my), "{root:?}");
        // GT public indices are not the engine (depth) order, so the a-slow
        // sort and the public ranks are exercised; GS public is the identity.
        let identity = |m: &Ladders| m.public.iter().enumerate().all(|(i, &p)| p as usize == i);
        let gt = matches!(root, RootSystem::A(_));
        assert_eq!(identity(&mx) && identity(&my), !gt, "{root:?}");
        for (a, b) in [(&mx, &my), (&my, &mx), (&my, &my)] {
            let mut scratch = RowScratch::new(a);
            let mut product = ProductScratch::new(a, b);
            let weights = fibre_weights(a, b);
            assert!(public_fibre(a, b, weights.last().unwrap()).is_empty());
            FIBRE_SORTS.with(|n| n.set(0));
            for nu in weights {
                let want = public_fibre(a, b, &nu);
                let got = ProductSpace::new(a, b, &nu, &mut product);
                assert_eq!(got.pairs, want, "{root:?} {nu:?}");
                let rows = scratch.rows(&got, b);
                for (t, &pq) in want.iter().enumerate() {
                    assert_eq!(rows.at(pq), t, "{root:?} {nu:?}");
                }
            }
            // Gram–Schmidt fibres are emitted in order; GT ones are sorted.
            let sorts = FIBRE_SORTS.with(std::cell::Cell::get);
            assert_eq!(sorts > 0, gt, "{root:?}: {sorts} sorted fibres");
        }
    }
}

/// A product space costs one allocation, its pairs, when it is non-empty and
/// none when it is empty, whatever the number of weights scanned; a cold
/// scratch adds exactly its two buffers, which no fibre grows (GT basis, so
/// the order check and its fallback sort run too; `|W|` 7 and 61).
#[cfg(feature = "lie-generated")]
#[test]
fn product_space_allocates_only_its_pairs() {
    let calls = crate::audit_alloc::thread_allocation_calls;
    let data = CartanData::new(RootSystem::A(2));
    let mut sizes = Vec::new();
    for label in [[1, 1], [4, 4]] {
        let m = Ladders::new(&data, &label).unwrap();
        let weights = fibre_weights(&m, &m);
        let nonempty: Vec<bool> = (weights.iter())
            .map(|nu| !public_fibre(&m, &m, nu).is_empty())
            .collect();
        let interior = &weights[weights.len() - 2];
        let mut matched: Vec<(usize, usize)> = (public_fibre(&m, &m, interior).iter())
            .map(|&(p, q)| (m.space[p], m.space[q]))
            .collect();
        matched.sort_unstable();
        matched.dedup();
        // Enough matched weight spaces that a list grown from empty
        // reallocates more than once.
        assert!(matched.len() > 4, "{label:?}");

        let start = calls();
        let mut scratch = ProductScratch::new(&m, &m);
        let cold = ProductSpace::new(&m, &m, interior, &mut scratch);
        assert_eq!(calls() - start, 2 + 1, "{label:?}: cold");
        drop(cold);
        for (nu, &nonempty) in weights.iter().zip(&nonempty) {
            let start = calls();
            let space = ProductSpace::new(&m, &m, nu, &mut scratch);
            assert_eq!(calls() - start, usize::from(nonempty), "{label:?} {nu:?}");
            drop(space);
        }
        sizes.push(m.module.weights.len());
    }
    assert!(sizes[1] >= 8 * sizes[0], "{sizes:?}");
}

/// A pair outside the bound target fails loudly even when its left state
/// keeps a stale, in-range row start from an earlier target.
#[test]
#[should_panic(expected = "is not a coupling pair of the target weight")]
fn row_arithmetic_rejects_an_off_weight_pair() {
    let data = CartanData::new(RootSystem::A(2));
    let a = Ladders::new(&data, &[2, 1]).unwrap();
    let mut scratch = RowScratch::new(&a);
    let source = product_space(&a, &a, &[4, 2]);
    let stale = (0, 0);
    assert_eq!(source.pairs.first(), Some(&stale));
    let _ = scratch.rows(&source, &a);
    let target = product_space(&a, &a, &[2, -3]);
    // Left state 0 is absent, so its row start is not rewritten, and the
    // stale index lands inside the target on a different pair.
    assert!(target.pairs.iter().all(|&(p, _)| p != stale.0));
    let t = scratch.0[stale.0] + a.rank[stale.1] as usize;
    assert_eq!((t, target.len(), target.pairs[t]), (0, 10, (14, 1)));
    let _ = scratch.rows(&target, &a).at(stale);
}

/// The descent keeps an exact vector only through its readers: once the
/// channel is rounded no exact slot is live, and the live maximum stays within
/// two depth layers plus one weight's candidates, `N (B + H)` with
/// `B = max_ℓ (D_{ℓ−1} + D_ℓ)`, `D_ℓ = Σ_{depth w = ℓ} m_c(w) |P_w|` and
/// `H = max_w kept_w |P_w|` (`docs/gauge_cartan.md` §9), strictly below the
/// whole channel `N Σ_w m_c(w) |P_w|`. GT and Gram–Schmidt bases, `N = 2`.
#[test]
fn exact_vectors_live_only_through_their_readers() {
    for (root, x, y, z) in [
        (RootSystem::A(2), &[1, 1][..], &[1, 1][..], &[1, 1][..]),
        (
            RootSystem::A(3),
            &[1, 0, 1][..],
            &[1, 0, 1][..],
            &[1, 0, 1][..],
        ),
        (RootSystem::G2, &G27[..], &G27[..], &G27[..]),
        (RootSystem::G2, &G27[..], &G27[..], &G64[..]),
    ] {
        let data = CartanData::new(root);
        let [a, b, c] = [x, y, z].map(|l| Ladders::new(&data, l).unwrap());
        let n = data
            .label_multiplicity(Label::new(x), Label::new(y), z, None)
            .unwrap() as usize;
        assert_eq!(n, 2, "{root:?}");
        let weights = &c.module.weights;
        let depth = |w: usize| weights[w].k.iter().sum::<i64>() as usize;
        let mut layers = vec![0usize; depth(weights.len() - 1) + 1];
        let (mut whole, mut candidates) = (0, 0);
        for (w, s) in weights.iter().enumerate() {
            let pairs = product_space(&a, &b, &s.mu).len();
            layers[depth(w)] += s.norms.len() * pairs;
            whole += s.norms.len() * pairs;
            candidates = usize::max(candidates, s.kept.len() * pairs);
        }
        let two = layers.windows(2).map(|l| l[0] + l[1]).max().unwrap();
        let bound = n * (two + candidates);
        assert!(
            bound < n * whole,
            "{root:?}: the frontier bound must restrict"
        );

        LIVE_EXACT.with(|l| l.set([0, 0]));
        rounded_entries(&data, &a, &b, &c, n, None).unwrap();
        let [live, max] = LIVE_EXACT.with(std::cell::Cell::get);
        assert_eq!(live, 0, "{root:?}: an exact vector outlived the descent");
        assert!(max <= bound, "{root:?}: live {max} > frontier {bound}");
    }
}

/// A channel addresses its product spaces by row arithmetic alone: one
/// row-start write per left state of each bound target (the raising targets
/// of §4.2 and every descent space of §4.4), never a scan of all `d_a` slots.
#[test]
fn channel_writes_one_row_start_per_left_state() {
    let distinct = |s: &ProductSpace| s.pairs.chunk_by(|x, y| x.0 == y.0).count();
    for (root, x, y, z, n) in [
        (RootSystem::A(2), &[1, 1][..], &[1, 1][..], &[1, 1][..], 2),
        (RootSystem::G2, &G27[..], &G27[..], &G27[..], 2),
    ] {
        let data = CartanData::new(root);
        let (a, b, c) = (
            Ladders::new(&data, x).unwrap(),
            Ladders::new(&data, y).unwrap(),
            Ladders::new(&data, z).unwrap(),
        );
        ROW_WRITES.with(|w| w.set(0));
        let ch = ExactChannel::new(&data, &a, &b, &c, n).unwrap();
        let top = &c.module.weights[0].mu;
        let raising: usize = (0..top.len())
            .map(|i| {
                let nu: Vec<i64> = (0..top.len()).map(|k| top[k] + data.c(i, k)).collect();
                distinct(&product_space(&a, &b, &nu))
            })
            .sum();
        let descent: usize = ch.spaces[1..].iter().map(distinct).sum();
        assert_eq!(ROW_WRITES.with(|w| w.get()), raising + descent, "{root:?}");
        assert!(ch.spaces.iter().all(|s| distinct(s) <= s.len()));
    }
}

/// G2 7 (§3.2 by hand, Cartan rows α₀ = (2,−1), α₁ = (−3,2)): weights
/// m0 (1,0), m1 (−1,1), m2 (2,−1), m3 (0,0), m4 (−2,1), m5 (1,−1), m6 (−1,0),
/// one each, with norms 1, 1, 1, 2, 4, 4, 4. In the orthonormal basis
/// `f₀: u0→u1 (1), u2→u3 (√2), u3→u4 (√2), u5→u6 (1)` and
/// `f₁: u1→u2 (1), u4→u5 (1)`.
///
/// 7⊗7 → 7: P = [(0,3), (1,2), (2,1), (3,0)] (a-slow, §4.1).
/// `Δ(e₀) x = 0` gives `x₁ + √2 x₂ = 0`, `√2 x₃ + x₄ = 0`; `Δ(e₁) x = 0`
/// gives `x₂ + x₃ = 0`. So `Ψ = (1, −√2, √2, −1)/√6`, pivot row 0.
/// Lowering by `Δ(f₀)` (m_c = 1 is `f₀ u0` with entry 1):
/// `(√2 u0⊗u4 − u1⊗u3 + u3⊗u1 − √2 u4⊗u0)/√6`.
#[test]
fn g2_7x7_to_7_hand_entries_and_order() {
    let fam = GeneralFamily::new(RootSystem::G2);
    let (ch, ma, mb, mc) = fam.channel(&G7, &G7, &G7).unwrap();
    let got: Vec<_> = ch
        .exact_entries(&ma, &mb, &mc)
        .into_iter()
        .filter(|e| e.2 <= 1)
        .map(|(p, r, m, mu, x)| (p, r, m, mu, x.signed_square()))
        .collect();
    let want = vec![
        (0, 3, 0, 0, q(1, 6)),
        (1, 2, 0, 0, q(-1, 3)),
        (2, 1, 0, 0, q(1, 3)),
        (3, 0, 0, 0, q(-1, 6)),
        (0, 4, 1, 0, q(1, 3)),
        (1, 3, 1, 0, q(-1, 6)),
        (3, 1, 1, 0, q(1, 6)),
        (4, 0, 1, 0, q(-1, 3)),
    ]
    .into_iter()
    .map(|(p, r, m, mu, x)| (p, r, m, mu, x.to_rational()))
    .collect::<Vec<_>>();
    assert_eq!(got, want);
}

/// §4.7 order on a multiplicity-2 channel: `μ`, then `m_c`, then `(m_a, m_b)`.
#[test]
fn entry_order_is_mu_then_mc_then_a_slow() {
    let fam = GeneralFamily::new(RootSystem::G2);
    let e = fam
        .cgc_entries(Label::new(&G14), Label::new(&G14), Label::new(&G27), None)
        .unwrap();
    let keys: Vec<_> = e.iter().map(|x| (x.mu, x.m3, x.m1, x.m2)).collect();
    assert!(keys.windows(2).all(|w| w[0] < w[1]));
    assert!(e.iter().all(|x| x.value != 0.0));
}

/// §4.5: `1 ⊗ s → s` and `s ⊗ 1 → s` are exactly the identity.
#[test]
fn trivial_couplings_are_the_identity() {
    let fam = GeneralFamily::new(RootSystem::G2);
    let one = [0, 0];
    for s in [G7, G14, G27] {
        for (a, b) in [(&one[..], &s[..]), (&s[..], &one[..])] {
            let (ch, ma, mb, mc) = fam.channel(a, b, &s).unwrap();
            let got: Vec<_> = ch.exact_entries(&ma, &mb, &mc);
            assert_eq!(got.len(), mc.dim());
            for (m, (p, r, mcx, mu, x)) in got.into_iter().enumerate() {
                assert_eq!((p + r, mcx, mu), (m, m, 0));
                assert_eq!(x.signed_square(), malachite_q::Rational::from(1));
            }
        }
    }
}

/// §8 oracle 9 within one process: two independent families give the same bits.
#[test]
fn regeneration_is_byte_identical() {
    let bits = || {
        let fam = GeneralFamily::new(RootSystem::G2);
        let mut out = Vec::new();
        for c in [G7, G14, G27, [0, 0]] {
            let g7 = Label::new(&G7);
            for e in fam
                .cgc_entries(g7, g7, Label::new(&c), None)
                .unwrap()
                .iter()
            {
                out.push((e.m1, e.m2, e.m3, e.mu, e.value.to_bits()));
            }
        }
        out
    };
    assert_eq!(bits(), bits());
}

/// Entry-level drift check against the canonical-rational formula (§4.4,
/// §4.7) through the public exact type: every ordered `(m_a, m_b, m_c, μ)`
/// tuple, its exact value, and the `to_bits()` of the published rounded value,
/// including the `A_1` vertex sign applied once (§4.6).
fn check_radical_formation(root: RootSystem, a: &[i64], b: &[i64], c: &[i64]) {
    let fam = GeneralFamily::new(root);
    let (ch, ma, mb, mc) = fam.channel(a, b, c).unwrap();
    let mut want = Vec::new();
    for mu in 0..ch.mult {
        for m in mc.engine() {
            let scale = &ch.seed_norms[mu] * &mc.norm[m];
            for (&(pa, pb), x) in ch.spaces[mc.space[m]].pairs.iter().zip(&ch.phi[m][mu]) {
                if x.is_zero() {
                    continue;
                }
                let old = SignedSqrtRational::from_prefactor_radical(
                    x.to_rational(),
                    (&ma.norm[pa] * &mb.norm[pb] / &scale).to_rational(),
                );
                let (pa, pb, pc) = (ma.public[pa], mb.public[pb], mc.public[m]);
                want.push((pa as usize, pb as usize, pc as usize, mu, old));
            }
        }
    }
    assert!(ch.exact_entries(&ma, &mb, &mc) == want);

    let odd = root == RootSystem::A(1) && (a[0] + b[0] - c[0]) / 2 % 2 != 0;
    // The retained exact channel: each normalized signed square `X² ρ_μ` is
    // `x²/N_μ` with the sign of `x`, after the `A_1` vertex sign.
    let mut squares = Vec::new();
    for mu in 0..ch.mult {
        for m in mc.engine() {
            for (&(pa, pb), x) in ch.spaces[mc.space[m]].pairs.iter().zip(&ch.phi[m][mu]) {
                if x.is_zero() {
                    continue;
                }
                let sq = (x * x / &ch.seed_norms[mu]).to_rational();
                let negative = x.signum().is_lt() != odd;
                squares.push((
                    ma.public[pa],
                    mb.public[pb],
                    mc.public[m],
                    mu as u32,
                    if negative { -sq } else { sq },
                ));
            }
        }
    }
    let exact = fam
        .exact_channel(Label::new(a), Label::new(b), Label::new(c), None)
        .unwrap();
    assert_eq!(exact.mult(), ch.mult);
    assert!(exact.signed_squares() == squares);
    let want: Vec<_> = want
        .iter()
        .map(|(pa, pb, pc, mu, old)| {
            let v = old.to_f64();
            let v = if odd { -v } else { v };
            (*pa as u32, *pb as u32, *pc as u32, *mu as u32, v.to_bits())
        })
        .collect();
    let got: Vec<_> = fam
        .cgc_entries(Label::new(a), Label::new(b), Label::new(c), None)
        .unwrap()
        .iter()
        .map(|e| (e.m1, e.m2, e.m3, e.mu, e.value.to_bits()))
        .collect();
    assert!(got == want);
    eprintln!(
        "{root:?} {a:?}⊗{b:?}→{c:?}: N = {}, {} entries agree",
        ch.mult,
        want.len()
    );
}

#[test]
fn radical_formation_preserves_exact_entries() {
    for c in [G27, G64] {
        check_radical_formation(RootSystem::G2, &G27, &G27, &c);
    }
    for (root, a, c) in [
        (RootSystem::F4, unit(4, 3), unit(4, 2)),
        (RootSystem::E7, unit(7, 6), unit(7, 0)),
        (RootSystem::E8, unit(8, 7), unit(8, 7)),
    ] {
        check_radical_formation(root, &a, &a, &c);
    }
    check_radical_formation(RootSystem::E6, &unit(6, 0), &unit(6, 5), &[0; 6]);
    // GT bases (A_r), with N = 2 at A_2 (1,1)³ and A_3 [1,0,1]³.
    for (a, b, c) in [
        ([1, 1], [1, 1], [1, 1]),
        ([2, 0], [0, 2], [1, 1]),
        ([2, 1], [1, 2], [2, 2]),
    ] {
        check_radical_formation(RootSystem::A(2), &a, &b, &c);
    }
    let adj = [1, 0, 1];
    check_radical_formation(RootSystem::A(3), &adj, &adj, &adj);
    // A_1: odd and even vertex signs.
    for (a, b, c) in [(1, 1, 0), (2, 2, 2), (2, 1, 1), (1, 1, 2), (3, 2, 3)] {
        check_radical_formation(RootSystem::A(1), &[a], &[b], &[c]);
    }
}

#[test]
#[ignore = "heavy (large E8 channels); release only; no CI job"]
fn radical_formation_preserves_large_e8_entries() {
    let a = unit(8, 7);
    for b in [vec![0, 0, 0, 0, 0, 0, 0, 2], unit(8, 6)] {
        check_radical_formation(RootSystem::E8, &a, &b, &a);
    }
}

/// §9 nonzero counts for the multiplicity-2 channels, from the exact Python
/// prototype. §9 also bounds the radicands by 5-digit numerators and 7-digit
/// denominators; the extremes over both channels are pinned: numerator 33856
/// (`33856/268191`, in → 64) and denominator 7051968 (`18769/7051968`, in → 27).
/// The numerator 33856 is a tie (`33856/268191` and `33856/446985`);
/// `max_by_key` keeps the last maximum in entry order, which is the one pinned.
#[test]
fn g2_27x27_golden_counts() {
    let fam = GeneralFamily::new(RootSystem::G2);
    let mut radicands = Vec::new();
    for (c, count) in [(G27, 1354), (G64, 2904)] {
        let (ch, ma, mb, mc) = fam.channel(&G27, &G27, &c).unwrap();
        let e = ch.exact_entries(&ma, &mb, &mc);
        assert_eq!(e.len(), count);
        radicands.extend(e.into_iter().map(|x| x.4.radicand().clone()));
    }
    let max_numer = radicands
        .iter()
        .max_by_key(|r| r.numerator_ref().clone())
        .unwrap();
    let max_denom = radicands
        .iter()
        .max_by_key(|r| r.denominator_ref().clone())
        .unwrap();
    assert!(radicands.contains(&q(33856, 446985).to_rational()));
    assert_eq!(*max_numer, q(33856, 268191).to_rational());
    assert_eq!(*max_denom, q(18769, 7051968).to_rational());
}

// ---------------------------------------------------------------------------
// F/R gates and κ through frcore.
// ---------------------------------------------------------------------------

/// A test-only category over [`GeneralFamily`], so the generic residual
/// helpers of `category` can drive `frcore` (not a public surface).
#[derive(Clone)]
struct Cat {
    root: RootSystem,
    fam: GeneralFamily,
}
impl Cat {
    fn new(root: RootSystem) -> Self {
        Self {
            root,
            fam: GeneralFamily::new(root),
        }
    }
}
impl PartialEq for Cat {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root
    }
}
impl Eq for Cat {}
impl std::hash::Hash for Cat {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.root.hash(state);
    }
}
impl std::fmt::Debug for Cat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Cat({:?})", self.root)
    }
}
impl FusionCategory for Cat {
    type Object = Vec<i64>;
    type Scalar = f64;
    type FSymbol = FBlock<f64>;
    type RSymbol = RBlock<f64>;
    type Fusion<'a> = std::vec::IntoIter<(Vec<i64>, u32)>;
    type Error = LieError;
    fn fusion_style(&self) -> FusionStyle {
        FusionStyle::Generic
    }
    fn braiding_style(&self) -> BraidingStyle {
        BraidingStyle::Bosonic
    }
    fn unit(&self) -> Vec<i64> {
        vec![0; self.root.rank()]
    }
    fn dual(&self, a: &Vec<i64>) -> Vec<i64> {
        self.fam.data().dual(a).unwrap()
    }
    fn dim(&self, a: &Vec<i64>) -> f64 {
        u64::try_from(&self.fam.data().weyl_dimension(a).unwrap()).unwrap() as f64
    }
    fn frobenius_schur_phase(&self, a: &Vec<i64>) -> Result<f64, LieError> {
        self.fam
            .frobenius_schur_phase(Label::new(a), Label::new(&self.dual(a)))
            .map(f64::from)
    }
    fn frobenius_schur_indicator(&self, a: &Vec<i64>) -> f64 {
        if &self.dual(a) == a {
            self.frobenius_schur_phase(a).unwrap()
        } else {
            0.0
        }
    }
    fn twist(&self, _: &Vec<i64>) -> Result<f64, LieError> {
        Ok(1.0)
    }
    fn fusion<'a>(&'a self, a: &Vec<i64>, b: &Vec<i64>) -> Result<Self::Fusion<'a>, LieError> {
        Ok(self
            .fam
            .product(a, b)?
            .iter()
            .map(|(c, n)| (c.dynkin().to_vec(), *n))
            .collect::<Vec<_>>()
            .into_iter())
    }
    fn nsymbol(&self, a: &Vec<i64>, b: &Vec<i64>, c: &Vec<i64>) -> Result<u32, LieError> {
        Ok(self.fam.mult(Label::new(a), Label::new(b), Label::new(c))? as u32)
    }
    fn f_symbol(
        &self,
        a: &Vec<i64>,
        b: &Vec<i64>,
        c: &Vec<i64>,
        d: &Vec<i64>,
        e: &Vec<i64>,
        f: &Vec<i64>,
    ) -> Result<FBlock<f64>, LieError> {
        self.fam
            .f_symbol([a, b, c, d, e, f].map(|x| Label::new(x)), None)
    }
    fn r_symbol(&self, a: &Vec<i64>, b: &Vec<i64>, c: &Vec<i64>) -> Result<RBlock<f64>, LieError> {
        self.fam.r_symbol([a, b, c].map(|x| Label::new(x)))
    }
}

const TOL: f64 = 1e-12;

fn timed(gate: &str, run: impl FnOnce() -> Result<f64, LieError>) -> f64 {
    let t = Instant::now();
    let r = run().unwrap();
    eprintln!("{gate} residual {r:e} in {:?}", t.elapsed());
    r
}

#[test]
#[ignore = "medium; release only; CI release_checks job"]
fn e6_27_unitarity_and_hexagon_through_frcore() {
    let e6 = Cat::new(RootSystem::E6);
    let (v, w) = (unit(6, 0), unit(6, 5));
    assert!(timed("F", || f_unitarity_residual(&e6, &v, &w, &v, &v)) <= TOL);
    assert!(timed("H", || hexagon_residual(&e6, &v, &v, &w)) <= TOL);
}

/// `sign(d_a F^{a ā a}_a[𝟙, 𝟙])` through `frcore`, the §8 oracle 8 oracle for `κ_a`.
fn kappa_from_f(cat: &Cat, a: &[i64]) -> f64 {
    let a = a.to_vec();
    let dual = cat.dual(&a);
    let one = cat.unit();
    let f = cat.f_symbol(&a, &dual, &a, &a, &one, &one).unwrap();
    let x = f.as_slice()[0] * cat.dim(&a);
    assert!((x.abs() - 1.0).abs() <= 1e-12, "|d_a F| = 1, got {x}");
    x.signum()
}

/// §8 oracle 8 literals: G2 irreps real (+1); E7 56 pseudo-real (−1); E6 27, 78 and
/// both 351 pairs +1 with their duals.
fn kappa(fam: &GeneralFamily, l: &[i64]) -> i8 {
    fam.frobenius_schur_phase(Label::new(l), Label::new(&fam.data().dual(l).unwrap()))
        .unwrap()
}

#[test]
fn frobenius_schur_phase_literals() {
    let g2 = GeneralFamily::new(RootSystem::G2);
    for l in [G7, G14, G27, G64, G77, G77P] {
        assert_eq!(kappa(&g2, &l), 1, "{l:?}");
    }
    let e7 = GeneralFamily::new(RootSystem::E7);
    assert_eq!(kappa(&e7, &unit(7, 6)), -1);
    let e6 = GeneralFamily::new(RootSystem::E6);
    for l in [
        unit(6, 0),
        unit(6, 5),
        unit(6, 1),
        unit(6, 2),
        unit(6, 4),
        vec![2, 0, 0, 0, 0, 0],
        vec![0, 0, 0, 0, 0, 2],
    ] {
        assert_eq!(kappa(&e6, &l), 1, "{l:?}");
    }
}

#[test]
fn frobenius_schur_phase_matches_f_sign() {
    let g2 = Cat::new(RootSystem::G2);
    for l in [G7, G14] {
        assert_eq!(
            kappa_from_f(&g2, &l),
            g2.frobenius_schur_phase(&l.to_vec()).unwrap()
        );
    }
    let e6 = Cat::new(RootSystem::E6);
    for l in [unit(6, 0), unit(6, 5)] {
        assert_eq!(kappa_from_f(&e6, &l), e6.frobenius_schur_phase(&l).unwrap());
        assert_eq!(e6.frobenius_schur_indicator(&l), 0.0);
    }
}

#[test]
fn frobenius_schur_phase_matches_f_sign_e6_351_and_e7_56() {
    let e6 = Cat::new(RootSystem::E6);
    for l in [
        unit(6, 2),
        unit(6, 4),
        vec![2, 0, 0, 0, 0, 0],
        vec![0, 0, 0, 0, 0, 2],
    ] {
        assert_eq!(kappa_from_f(&e6, &l), 1.0, "{l:?}");
    }
    let e7 = Cat::new(RootSystem::E7);
    assert_eq!(kappa_from_f(&e7, &unit(7, 6)), -1.0);
}

// Frozen pre-sparse algorithm: drift reference, not a mathematical oracle.
fn dense_echelon_nullspace(mut m: Vec<Vec<Q>>, cols: usize) -> (Vec<usize>, Vec<Vec<Q>>) {
    let mut pivot_of_row: Vec<usize> = Vec::new();
    let mut is_pivot = vec![false; cols];
    for col in (0..cols).rev() {
        let r0 = pivot_of_row.len();
        let Some(r) = (r0..m.len()).find(|&r| !m[r][col].is_zero()) else {
            continue;
        };
        m.swap(r0, r);
        let inv = Q::from(1) / &m[r0][col];
        for x in m[r0].iter_mut().filter(|x| !x.is_zero()) {
            *x *= &inv;
        }
        let pivot = m[r0].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r == r0 || row[col].is_zero() {
                continue;
            }
            let scale = row[col].clone();
            for (x, y) in row.iter_mut().zip(&pivot) {
                if !y.is_zero() {
                    *x -= &scale * y;
                }
            }
        }
        pivot_of_row.push(col);
        is_pivot[col] = true;
    }
    let free: Vec<usize> = (0..cols).filter(|&f| !is_pivot[f]).collect();
    let basis = free
        .iter()
        .map(|&f| {
            let mut v = vec![Q::from(0); cols];
            v[f] = Q::from(1);
            for (row, &pc) in m.iter().zip(&pivot_of_row) {
                if !row[f].is_zero() {
                    v[pc] = -row[f].clone();
                }
            }
            v
        })
        .collect();
    (free, basis)
}

fn compare_nullspace(data: &CartanData, a: &Ladders, b: &Ladders, top: &[i64], n: usize) {
    let p = product_space(a, b, top);
    let mut rows: Vec<Vec<Q>> = Vec::new();
    for i in 0..top.len() {
        let nu: Vec<i64> = (0..top.len()).map(|k| top[k] + data.c(i, k)).collect();
        let target = product_space(a, b, &nu);
        if target.pairs.is_empty() {
            continue;
        }
        let base = rows.len();
        rows.resize(base + target.len(), vec![Q::from(0); p.len()]);
        // A linear search, independent of the engine's row arithmetic.
        let at = |pq: (usize, usize)| target.pairs.iter().position(|&x| x == pq).unwrap();
        for (col, &(pa, pb)) in p.pairs.iter().enumerate() {
            for (p2, y) in &a.raise[i][pa] {
                rows[base + at((*p2, pb))][col] += y;
            }
            for (q2, y) in &b.raise[i][pb] {
                rows[base + at((pa, *q2))][col] += y;
            }
        }
    }
    let sparse = raising_rows(
        data,
        a,
        b,
        &p,
        top,
        &mut RowScratch::new(a),
        &mut ProductScratch::new(a, b),
    );
    let expected_rows: Vec<BTreeMap<usize, Q>> = rows
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, x)| !x.is_zero())
                .map(|(col, x)| (col, x.clone()))
                .collect()
        })
        .collect();
    assert_eq!(sparse, expected_rows, "raising assembly at {top:?}");
    let expected = dense_echelon_nullspace(rows, p.len());
    assert_eq!(expected.1.len(), n);
    assert_eq!(
        echelon_nullspace(sparse, p.len()),
        expected,
        "rational basis at {top:?}"
    );
}

#[test]
fn sparse_nullspace_matches_dense_channels() {
    let mut count = 0;
    for (root, a, b) in [
        (RootSystem::G2, G7.to_vec(), G7.to_vec()),
        (RootSystem::G2, G7.to_vec(), G14.to_vec()),
        (RootSystem::G2, G14.to_vec(), G14.to_vec()),
        (RootSystem::G2, G27.to_vec(), G27.to_vec()),
        (RootSystem::F4, unit(4, 3), unit(4, 3)),
        (RootSystem::F4, unit(4, 3), unit(4, 0)),
        (RootSystem::E6, unit(6, 0), unit(6, 0)),
        (RootSystem::E6, unit(6, 0), unit(6, 5)),
        (RootSystem::E6, unit(6, 0), unit(6, 1)),
        (RootSystem::E7, unit(7, 6), unit(7, 6)),
        (RootSystem::E7, unit(7, 6), unit(7, 0)),
    ] {
        let fam = GeneralFamily::new(root);
        let outcomes = fam.product(&a, &b).unwrap().clone();
        let (ma, mb) = (
            fam.module(Label::new(&a)).unwrap(),
            fam.module(Label::new(&b)).unwrap(),
        );
        for (c, n) in outcomes.iter() {
            compare_nullspace(fam.data(), &ma, &mb, c.dynkin(), *n as usize);
            count += 1;
        }
    }
    eprintln!("Compared {count} exceptional channels exactly");
}

#[test]
#[ignore = "heavy (large E8 dense comparison); release only; no CI job"]
fn sparse_nullspace_matches_dense_e8_channels() {
    let data = CartanData::new(RootSystem::E8);
    let a = Ladders::new(&data, &unit(8, 7)).unwrap();
    for top in [vec![0; 8], unit(8, 7), unit(8, 0)] {
        compare_nullspace(&data, &a, &a, &top, 1);
    }
    for b in [vec![0, 0, 0, 0, 0, 0, 0, 2], unit(8, 6)] {
        let b = Ladders::new(&data, &b).unwrap();
        compare_nullspace(&data, &a, &b, &unit(8, 7), 1);
    }
}

#[test]
fn sparse_nullspace_degenerate_matrices() {
    for (rows, cols) in [(0, 0), (0, 3), (3, 0), (3, 4), (4, 3)] {
        for seed in 0..32 {
            let dense: Vec<Vec<Q>> = (0..rows)
                .map(|i| {
                    (0..cols)
                        .map(|j| q(((i * 13 + j * 7 + seed) % 5) as i64 - 2, (j + 1) as i64))
                        .collect()
                })
                .collect();
            let sparse = dense
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter(|(_, x)| !x.is_zero())
                        .map(|(j, x)| (j, x.clone()))
                        .collect()
                })
                .collect();
            assert_eq!(
                echelon_nullspace(sparse, cols),
                dense_echelon_nullspace(dense, cols)
            );
        }
    }
}

/// §8 oracle 5 on large E8 channels `248 ⊗ λ → 248` and `λ ⊗ 248 → 248` (release).
#[test]
#[ignore = "heavy (large E8 exact channels); release only; no CI job"]
fn large_e8_channels_are_exact() {
    let data = CartanData::new(RootSystem::E8);
    let adjoint = Ladders::new(&data, &unit(8, 7)).unwrap();
    for label in [vec![0, 0, 0, 0, 0, 0, 0, 2], unit(8, 6)] {
        let large = Ladders::new(&data, &label).unwrap();
        for (a, b) in [(&adjoint, &large), (&large, &adjoint)] {
            check_exact(
                &ExactChannel::new(&data, a, b, &adjoint, 1).unwrap(),
                a,
                b,
                &adjoint,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Rounded gates.
// ---------------------------------------------------------------------------

/// A channel's rounded entries before the gates, with its modules.
fn rounded(
    root: RootSystem,
    a: &[i64],
    b: &[i64],
    c: &[i64],
) -> (Vec<MEntry>, [Ladders; 3], usize) {
    let data = CartanData::new(root);
    let [ma, mb, mc] = [a, b, c].map(|l| Ladders::new(&data, l).unwrap());
    let n = data
        .label_multiplicity(Label::new(a), Label::new(b), c, None)
        .unwrap() as usize;
    let entries = rounded_entries(&data, &ma, &mb, &mc, n, None).unwrap();
    (entries, [ma, mb, mc], n)
}

fn gate(root: RootSystem, l: &[Ladders; 3], n: usize, e: &[MEntry]) -> Result<(), GateError> {
    check_rounded(&CartanData::new(root), &l[0], &l[1], &l[2], n, e, None)
}

/// Every channel of the exactly verified products passes both rounded gates.
#[test]
fn rounded_gates_pass_on_exact_channels() {
    for (root, a, b) in [
        (RootSystem::G2, G7.to_vec(), G7.to_vec()),
        (RootSystem::G2, G7.to_vec(), G14.to_vec()),
        (RootSystem::G2, G27.to_vec(), G27.to_vec()),
        (RootSystem::F4, unit(4, 3), unit(4, 3)),
        (RootSystem::E6, unit(6, 0), unit(6, 5)),
    ] {
        let fam = GeneralFamily::new(root);
        for (c, _) in fam.product(&a, &b).unwrap().iter() {
            let (e, l, n) = rounded(root, &a, &b, c.dynkin());
            gate(root, &l, n, &e).unwrap();
        }
    }
}

/// Every entry of the CI channel family above, of G2 `7 ⊗ 27` and `27 ⊗ 7`
/// (whose `27` couplings repeat the right and the left label) and of SU(3)
/// `(4,4) ⊗ (4,4)` into `(4,4)` and `(2,2)` is certified by the fast path,
/// with the bits of the exact conversion. A repeated label passes one norm
/// table, as the CGC tier shares it, so a coupled label equal to a factor's
/// takes its reciprocal roots from that factor's table.
#[test]
fn estimated_entries_equal_the_exact_conversion() {
    // `(root, a, b, c)`.
    type Channel = (RootSystem, Vec<i64>, Vec<i64>, Vec<i64>);
    let mut channels: Vec<Channel> = Vec::new();
    for (root, a, b) in [
        (RootSystem::G2, G7.to_vec(), G7.to_vec()),
        (RootSystem::G2, G7.to_vec(), G14.to_vec()),
        (RootSystem::G2, G27.to_vec(), G27.to_vec()),
        (RootSystem::G2, G7.to_vec(), G27.to_vec()),
        (RootSystem::G2, G27.to_vec(), G7.to_vec()),
        (RootSystem::F4, unit(4, 3), unit(4, 3)),
        (RootSystem::E6, unit(6, 0), unit(6, 5)),
    ] {
        let fam = GeneralFamily::new(root);
        for (c, _) in fam.product(&a, &b).unwrap().iter() {
            channels.push((root, a.clone(), b.clone(), c.dynkin().to_vec()));
        }
    }
    for c in [vec![4, 4], vec![2, 2]] {
        channels.push((RootSystem::A(2), vec![4, 4], vec![4, 4], c));
    }
    for (root, a, b, c) in channels {
        let data = CartanData::new(root);
        let [ma, mb, mc] = [&a, &b, &c].map(|l| Ladders::new(&data, l).unwrap());
        let n = data
            .label_multiplicity(Label::new(&a), Label::new(&b), &c, None)
            .unwrap() as usize;
        let (exact, _) = fresh_channel(&data, &ma, &mb, &mc, n, None).unwrap();
        // One table per distinct label, shared by every place it occurs.
        let ta = NormTable::new(&ma).unwrap();
        let tb = (b != a).then(|| NormTable::new(&mb).unwrap());
        let tc = (c != a && c != b).then(|| NormTable::new(&mc).unwrap());
        let nb = tb.as_ref().unwrap_or(&ta);
        let nc = tc.as_ref().unwrap_or(if c == a { &ta } else { nb });
        let got = crate::rounding::cgc::fast_and_exact(&exact, [&ta, nb, nc]);
        assert!(!got.is_empty() || n == 0);
        for (fast, exact) in got {
            assert_eq!(fast, Some(exact), "{root:?} {a:?} {b:?} {c:?}");
        }
    }
}

/// The isometry gate rejects a rescaled column, a missing column, two
/// parallel columns within one weight block, an entry off its weight and
/// nonfinite entries.
#[test]
fn isometry_gate_rejects_broken_channels() {
    let (good, l, n) = rounded(RootSystem::G2, &G27, &G27, &G27);
    assert_eq!(n, 2);
    let isometry = |e: &[MEntry]| match gate(RootSystem::G2, &l, n, e) {
        Err(GateError::Residual {
            gate: "isometry",
            residual,
        }) => residual,
        other => panic!("{other:?}"),
    };
    let m = 3u32;
    // A column norm of 1.01² instead of 1.
    let mut e = good.clone();
    e.iter_mut()
        .filter(|x| (x.m3, x.mu) == (m, 0))
        .for_each(|x| x.value *= 1.01);
    assert!((isometry(&e) - 0.0201).abs() < 1e-6);
    // A whole column absent: its diagonal Gram entry is 0.
    let e: Vec<_> = good
        .iter()
        .copied()
        .filter(|x| (x.m3, x.mu) != (m, 1))
        .collect();
    assert!((isometry(&e) - 1.0).abs() < 1e-12);
    // Column (m, 1) replaced by column (m, 0): same weight block, overlap 1.
    let mut e: Vec<_> = good
        .iter()
        .copied()
        .filter(|x| (x.m3, x.mu) != (m, 1))
        .collect();
    e.extend(
        good.iter()
            .filter(|x| (x.m3, x.mu) == (m, 0))
            .map(|x| MEntry { mu: 1, ..*x }),
    );
    assert!((isometry(&e) - 1.0).abs() < 1e-12);
    // An entry moved onto a pair of the wrong weight.
    let mut e = good.clone();
    e[0].m1 = if e[0].m1 == 0 { 1 } else { 0 };
    assert_eq!(gate(RootSystem::G2, &l, n, &e), Err(GateError::Support));
    // An index out of range.
    let mut e = good.clone();
    e[0].mu = 2;
    assert_eq!(gate(RootSystem::G2, &l, n, &e), Err(GateError::Support));
    // Finite entries whose Gram accumulation overflows.
    let mut e = good.clone();
    e[5].value = 1e200;
    assert_eq!(
        gate(RootSystem::G2, &l, n, &e),
        Err(GateError::NonFinite { gate: "isometry" })
    );
    for bad in [f64::NAN, f64::INFINITY] {
        let mut e = good.clone();
        e[5].value = bad;
        assert_eq!(
            gate(RootSystem::G2, &l, n, &e),
            Err(GateError::NonFinite { gate: "isometry" })
        );
    }
}

/// The ladder gate checks every applicable generator: flipping the sign of
/// the coupled state `f_j u_top` keeps the channel isometric but breaks
/// `Δ(f_j) C_top = Σ_m ⟨u_m, f_j u_top⟩ C_m`, for `j = 0` and for `j = 1`.
#[test]
fn ladder_gate_rejects_a_broken_first_descent() {
    let (good, l, n) = rounded(RootSystem::G2, &G7, &G14, &G64);
    gate(RootSystem::G2, &l, n, &good).unwrap();
    let top = &l[2].module.weights[0].mu;
    for j in 0..2 {
        let nu: Vec<i64> = (0..2)
            .map(|i| top[i] - CartanData::new(RootSystem::G2).c(j, i))
            .collect();
        let w = l[2].module.weight_index(&nu).unwrap();
        let m = l[2].module.weights[w].offset as u32;
        let mut e = good.clone();
        e.iter_mut()
            .filter(|x| x.m3 == m)
            .for_each(|x| x.value = -x.value);
        match gate(RootSystem::G2, &l, n, &e) {
            Err(GateError::Residual {
                gate: "ladder",
                residual,
            }) => assert!(residual > 0.1),
            other => panic!("j = {j}: {other:?}"),
        }
    }
}

/// A rounded entry of one column at engine indices: `(m_a, m_b, value)`.
type PairEntry = (usize, usize, f64);

/// The former gate loop, which first copied every entry into per-weight
/// blocks: the oracle for gate decisions and residuals of [`check_rounded`].
fn check_rounded_copying(
    data: &CartanData,
    a: &Ladders,
    b: &Ladders,
    c: &Ladders,
    n: usize,
    entries: &[MEntry],
) -> Result<(), GateError> {
    let (ea, eb, ec) = (a.engine(), b.engine(), c.engine());
    // Each entry at its engine indices `(m_a, m_b, m_c)`.
    let mut blocks: Vec<Vec<BlockEntry>> = vec![Vec::new(); c.module.weights.len()];
    for e in entries {
        let (m1, m2, m3, mu) = (e.m1 as usize, e.m2 as usize, e.m3 as usize, e.mu as usize);
        if m1 >= a.dim() || m2 >= b.dim() || m3 >= c.dim() || mu >= n {
            return Err(GateError::Support);
        }
        if !e.value.is_finite() {
            return Err(GateError::NonFinite { gate: "isometry" });
        }
        let (pa, pb, pc) = (ea[m1], eb[m2], ec[m3]);
        let on_weight = a
            .weight(pa)
            .iter()
            .zip(b.weight(pb))
            .zip(c.weight(pc))
            .all(|((x, y), z)| x.checked_add(*y) == Some(*z));
        if !on_weight {
            return Err(GateError::Support);
        }
        let w = c.space[pc];
        let col = (pc - c.module.weights[w].offset) * n + mu;
        blocks[w].push(((e.m1, e.m2), col, e.value));
    }

    for (w, block) in blocks.iter_mut().enumerate() {
        let k = c.module.weights[w].norms.len() * n;
        let mut gram = vec![0.0f64; k * k];
        block.sort_unstable_by_key(|&(row, col, _)| (row, col));
        for run in block.chunk_by(|x, y| x.0 == y.0) {
            for (i, &(_, ci, vi)) in run.iter().enumerate() {
                for &(_, cj, vj) in &run[i..] {
                    gram[ci * k + cj] += vi * vj;
                }
            }
        }
        worst(
            "isometry",
            (0..k).flat_map(|i| {
                let gram = &gram;
                (i..k).map(move |j| gram[i * k + j] - f64::from(u8::from(i == j)))
            }),
        )?;
    }

    // First descent: f_j u_top lies in the weight space λ_c − α_j, which
    // exists exactly when (λ_c)_j > 0 (an unbroken α_j-string).
    let top = &c.module.weights[0].mu;
    let mut descents: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
    for j in 0..top.len() {
        if top[j] <= 0 {
            continue;
        }
        let nu = (0..top.len())
            .map(|i| top[i].checked_sub(data.c(j, i)))
            .collect::<Option<Vec<i64>>>();
        let Some(w) = nu.and_then(|nu| c.module.weight_index(&nu)) else {
            return Err(GateError::Support);
        };
        let space = &c.module.weights[w];
        let ladder = (space.offset..space.offset + space.norms.len())
            .map(|m| {
                let x = c.lower[j][0].iter().find(|(t, _)| *t == m);
                (m, x.map_or(0.0, |(_, x)| c.rounded_lower(0, m, x)))
            })
            .collect();
        descents.push((j, ladder));
    }
    if descents.is_empty() {
        return Ok(());
    }
    let mut columns: HashMap<(usize, usize), Vec<PairEntry>> = HashMap::new();
    let wanted = |m: usize| m == 0 || descents.iter().any(|(_, l)| l.iter().any(|x| x.0 == m));
    for e in entries {
        let mc = ec[e.m3 as usize];
        if wanted(mc) {
            columns.entry((mc, e.mu as usize)).or_default().push((
                ea[e.m1 as usize],
                eb[e.m2 as usize],
                e.value,
            ));
        }
    }
    let empty = Vec::new();
    for (j, ladder) in &descents {
        for mu in 0..n {
            let mut diff: HashMap<(usize, usize), f64> = HashMap::new();
            for &(pa, pb, v) in columns.get(&(0, mu)).unwrap_or(&empty) {
                for (pa2, x) in &a.lower[*j][pa] {
                    *diff.entry((*pa2, pb)).or_default() += a.rounded_lower(pa, *pa2, x) * v;
                }
                for (pb2, x) in &b.lower[*j][pb] {
                    *diff.entry((pa, *pb2)).or_default() += b.rounded_lower(pb, *pb2, x) * v;
                }
            }
            for &(m, l) in ladder {
                for &(pa, pb, v) in columns.get(&(m, mu)).unwrap_or(&empty) {
                    *diff.entry((pa, pb)).or_default() -= l * v;
                }
            }
            worst("ladder", diff.into_values())?;
        }
    }
    Ok(())
}

/// Every gate decision and residual of [`check_rounded`] equals the former
/// copying loop, on valid channels and on column-contiguous corruptions:
/// rescaled, missing, duplicated and sign-flipped columns, a dropped entry,
/// off-weight and out-of-range indices, finite overflow, nonfinite values and
/// a reversed entry list, and a duplicated entry. Team tokens, with the
/// support check in four-entry chunks, give the same decisions.
#[test]
fn rounded_gates_match_the_copying_loop() {
    type Corruption = fn(&mut Vec<MEntry>, u32);
    let corruptions: [(&str, Corruption); 13] = [
        ("none", |_, _| {}),
        ("scale", |e, m| {
            e.iter_mut()
                .filter(|x| (x.m3, x.mu) == (m, 0))
                .for_each(|x| x.value *= 1.01)
        }),
        ("missing", |e, m| e.retain(|x| (x.m3, x.mu) != (m, 0))),
        ("equal", |e, m| {
            let copy: Vec<_> = e
                .iter()
                .filter(|x| (x.m3, x.mu) == (m, 0))
                .map(|x| MEntry { mu: 1, ..*x })
                .collect();
            e.retain(|x| (x.m3, x.mu) != (m, 1));
            e.extend(copy);
        }),
        ("flip", |e, m| {
            e.iter_mut()
                .filter(|x| x.m3 == m)
                .for_each(|x| x.value = -x.value)
        }),
        ("drop", |e, _| {
            e.remove(e.len() / 2);
        }),
        ("perturb", |e, _| e[3].value += 1e-6),
        ("off-weight", |e, _| {
            e[0].m1 = if e[0].m1 == 0 { 1 } else { 0 }
        }),
        ("range", |e, _| e[1].m3 = u32::MAX),
        ("overflow", |e, _| e[5].value = 1e200),
        ("nan", |e, _| e[2].value = f64::NAN),
        ("reverse", |e, _| e.reverse()),
        ("duplicate", |e, m| {
            if let Some(i) = e.iter().position(|x| (x.m3, x.mu) == (m, 0)) {
                e.insert(
                    i,
                    MEntry {
                        value: 1e-9,
                        ..e[i]
                    },
                );
            }
        }),
    ];
    // Ok, support, nonfinite, isometry residual, ladder residual.
    let mut seen = [false; 5];
    for (root, a, b, c) in [
        (RootSystem::G2, G27.to_vec(), G27.to_vec(), G27.to_vec()),
        (RootSystem::G2, G7.to_vec(), G14.to_vec(), G64.to_vec()),
        (RootSystem::G2, G27.to_vec(), G27.to_vec(), G64.to_vec()),
        (RootSystem::A(2), vec![1, 1], vec![1, 1], vec![1, 1]),
        (RootSystem::F4, unit(4, 3), unit(4, 3), unit(4, 3)),
    ] {
        let (good, l, n) = rounded(root, &a, &b, &c);
        let data = CartanData::new(root);
        // Columns at the highest weight, a first-descent weight and mid-module.
        let descent = (0..l[2].dim()).find(|&m| l[2].space[m] == 1);
        let ms: Vec<u32> = [Some(0), descent, Some(l[2].dim() / 2)]
            .into_iter()
            .flatten()
            .map(|m| l[2].public[m])
            .collect();
        let mut cases = Vec::new();
        for &m in &ms {
            for (name, corrupt) in corruptions {
                let mut e = good.clone();
                corrupt(&mut e, m);
                let got = check_rounded(&data, &l[0], &l[1], &l[2], n, &e, None);
                assert_eq!(
                    got,
                    check_rounded_copying(&data, &l[0], &l[1], &l[2], n, &e),
                    "{root:?} {a:?} {b:?} {c:?} {name} m = {m}"
                );
                seen[match got {
                    Ok(()) => 0,
                    Err(GateError::Support) => 1,
                    Err(GateError::NonFinite { .. }) => 2,
                    Err(GateError::Residual {
                        gate: "isometry", ..
                    }) => 3,
                    Err(GateError::Residual { .. }) => 4,
                }] = true;
                cases.push((format!("{name} m = {m}"), e, got));
            }
        }
        on_support_tokens(|mut exec, token| {
            for (case, e, want) in &cases {
                assert_eq!(
                    &check_rounded(&data, &l[0], &l[1], &l[2], n, e, exec.as_deref_mut()),
                    want,
                    "{root:?} {a:?} {b:?} {c:?} {token} {case}"
                );
            }
        });
    }
    assert_eq!(seen, [true; 5], "every decision kind is compared");
}

/// A duplicated `(row, column)` key reaches the Gram sums in the former
/// encounter order, so the gate keeps the copying loop's decision.
#[test]
fn duplicate_entry_keeps_the_old_gate_decision() {
    let root = RootSystem::G2;
    let (mut entries, l, n) = rounded(root, &G27, &G27, &G27);
    let duplicate = MEntry {
        value: f64::from_bits(13704939826885392905),
        ..entries[168]
    };
    entries.insert(168, duplicate);
    let data = CartanData::new(root);
    assert_eq!(
        check_rounded(&data, &l[0], &l[1], &l[2], n, &entries, None),
        check_rounded_copying(&data, &l[0], &l[1], &l[2], n, &entries),
    );
}

/// A column split into two runs violates the §4.7 grouping the gates read
/// through, and is a support failure.
#[test]
fn split_column_is_a_support_failure() {
    let (good, l, n) = rounded(RootSystem::G2, &G27, &G27, &G27);
    let mut e = good.clone();
    let first = e.remove(0);
    e.push(first);
    assert_eq!(gate(RootSystem::G2, &l, n, &e), Err(GateError::Support));
}

/// Column runs and shape of each synthetic block.
#[cfg(feature = "lie-generated")]
type SyntheticBlocks = Vec<(Vec<(usize, usize)>, GateBlock)>;

/// Synthetic isometry blocks of shapes `(k, e)`: `k` columns sharing `e`
/// entries on distinct rows, laid out one block after another, with each
/// block's column runs.
#[cfg(feature = "lie-generated")]
fn gate_blocks(shapes: &[(usize, usize)]) -> (Vec<MEntry>, SyntheticBlocks) {
    let mut entries = Vec::new();
    let mut blocks = Vec::new();
    for &(k, e) in shapes {
        let cols = (0..k)
            .map(|col| {
                let s = entries.len();
                let len = e / k + usize::from(col < e % k);
                entries.extend((0..len).map(|r| MEntry {
                    m1: (s + r) as u32,
                    m2: 0,
                    m3: col as u32,
                    mu: 0,
                    value: 1.0,
                }));
                (s, entries.len())
            })
            .collect();
        blocks.push((cols, GateBlock { offset: 0, k, e }));
    }
    (entries, blocks)
}

#[cfg(feature = "lie-generated")]
/// Requested-byte peak above the start and the final live bytes of `run` on
/// this thread.
fn scratch_peak(run: impl FnOnce()) -> (isize, isize) {
    let base = crate::audit_alloc::start_peak();
    run();
    (
        crate::audit_alloc::thread_peak_bytes() - base,
        crate::audit_alloc::thread_live_bytes() - base,
    )
}

#[cfg(feature = "lie-generated")]
/// The serial gate never holds more than its largest block's account: after
/// a long single column, a square block replaces the retained buffers
/// instead of adding the componentwise maxima.
#[test]
fn incompatible_blocks_hold_one_blocks_account() {
    let (entries, blocks) = gate_blocks(&[(1, 1000), (50, 50)]);
    let sigma = blocks.iter().map(|(_, w)| gate_bytes(w.need()));
    let largest = sigma.max().unwrap();
    let maxima = gate_bytes(std::array::from_fn(|c| {
        blocks.iter().map(|(_, w)| w.need()[c]).max().unwrap()
    }));
    let (peak, live) = scratch_peak(|| {
        let mut s = GateScratch::default();
        for (cols, w) in &blocks {
            let _ = isometry_block(&mut s, &entries, cols, *w);
        }
    });
    assert!(peak as usize <= largest, "{peak} > {largest}");
    assert!(
        (peak as usize) < maxima,
        "{peak} reached the retained maxima {maxima}"
    );
    assert_eq!(live, 0);
}

#[cfg(feature = "lie-generated")]
/// Repeated block shapes reuse the three buffers: one construction each.
#[test]
fn repeated_blocks_reuse_three_buffers() {
    let (entries, blocks) = gate_blocks(&[(4, 8); 100]);
    let calls = crate::audit_alloc::thread_allocation_calls;
    let before = calls();
    let mut s = GateScratch::default();
    for (cols, w) in &blocks {
        let _ = isometry_block(&mut s, &entries, cols, *w);
    }
    assert_eq!(calls() - before, 3);
}

/// Every assignment of four differently shaped blocks to three
/// participants, run in block order with idle participants keeping their
/// buffers, holds at most the three largest accounts at every transition,
/// and each participant at most its own largest block's.
#[test]
fn gate_buffers_fit_the_largest_blocks_under_every_assignment() {
    let needs: Vec<GateCounts> = [(1, 1000), (50, 50), (4, 8), (20, 400)]
        .iter()
        .map(|&(k, e)| GateBlock { offset: 0, k, e }.need())
        .collect();
    let mut sigma: Vec<usize> = needs.iter().map(|&c| gate_bytes(c)).collect();
    sigma.sort_unstable_by(|x, y| y.cmp(x));
    let s3: usize = sigma[..3].iter().sum();
    for code in 0..81usize {
        let owner: Vec<usize> = (0..4).map(|w| code / 3usize.pow(w as u32) % 3).collect();
        let mut held = [[0usize; 3]; 3];
        let mut high = [0usize; 3];
        let total = |held: &[GateCounts; 3]| held.iter().map(|&c| gate_bytes(c)).sum::<usize>();
        for (w, &p) in owner.iter().enumerate() {
            let need = needs[w];
            high[p] = high[p].max(gate_bytes(need));
            let replace = gate_replaced(held[p], need, high[p]);
            // Every replaced buffer is released, then each is requested.
            for c in 0..3 {
                if replace[c] {
                    held[p][c] = 0;
                }
            }
            for c in 0..=3 {
                if c > 0 && replace[c - 1] {
                    held[p][c - 1] = need[c - 1];
                }
                assert!(gate_bytes(held[p]) <= high[p], "{owner:?} block {w}");
                assert!(total(&held) <= s3, "{owner:?} block {w}");
            }
            assert!((0..3).all(|c| held[p][c] >= need[c]), "{owner:?} block {w}");
        }
    }
}

#[cfg(feature = "lie-generated")]
/// The gate account of every weight block of a channel, from its entries.
fn block_accounts(l: &[Ladders; 3], n: usize, entries: &[MEntry]) -> Vec<usize> {
    let c = &l[2];
    let mut e = vec![0usize; c.module.weights.len()];
    for x in entries {
        let pc = c.public.iter().position(|&p| p == x.m3).unwrap();
        e[c.space[pc]] += 1;
    }
    c.module
        .weights
        .iter()
        .zip(e)
        .map(|(space, e)| {
            let k = space.norms.len() * n;
            gate_bytes([e, k, k * k])
        })
        .collect()
}

#[cfg(feature = "lie-generated")]
/// Sum of the `k` largest of `sigma`.
fn largest_sum(sigma: &[usize], k: usize) -> usize {
    let mut s = sigma.to_vec();
    s.sort_unstable_by(|x, y| y.cmp(x));
    s.iter().take(k).sum()
}

#[cfg(feature = "lie-generated")]
/// On real teams, at odd widths and in a narrow child team, the isometry
/// section runs at the widest width whose `k` largest block accounts fit
/// the serial peak plus the allowance, and its shares' requested-byte
/// peaks sum to at most those `k` accounts, with every share's buffers
/// released inside it. A zero allowance keeps the gate on the leader.
#[test]
fn team_gate_scratch_fits_the_allowance() {
    // Several weight blocks of different sizes, with `N = 2` and `N = 1`.
    for (root, [x, y, z]) in [
        (RootSystem::G2, [G27.to_vec(), G27.to_vec(), G27.to_vec()]),
        (RootSystem::F4, [unit(4, 3), unit(4, 3), unit(4, 3)]),
    ] {
        let (entries, l, n) = rounded(root, &x, &y, &z);
        let data = CartanData::new(root);
        let sigma = block_accounts(&l, n, &entries);
        assert!(sigma.len() >= 6, "{root:?}");
        let top = largest_sum(&sigma, 1);
        let team = layer_team(5);
        // Allowance, then the width it permits, `S_k ≤ σ_max + allowance`.
        let undersized = largest_sum(&sigma, 2) - top;
        for (allowance, permits) in [(0, 1), (undersized, 2), (usize::MAX / 2, usize::MAX)] {
            let check = |exec: &mut threadteam::Exec<'_>, width: usize| {
                let _allow = AllowanceGuard::set(allowance);
                crate::stage::SECTIONS.with(|s| s.borrow_mut().clear());
                crate::stage::SHARE_PEAKS.with(|s| s.borrow_mut().clear());
                let _force = crate::stage::force_width(width);
                check_rounded(&data, &l[0], &l[1], &l[2], n, &entries, Some(exec)).unwrap();
                let sections = crate::stage::SECTIONS.with(|s| s.take());
                let peaks = crate::stage::SHARE_PEAKS.with(|s| s.take());
                let k = width.min(permits);
                if k == 1 {
                    assert!(sections.is_empty(), "{root:?} {allowance} {sections:?}");
                    return;
                }
                assert_eq!(
                    sections,
                    [k],
                    "{root:?} allowance {allowance} width {width}"
                );
                let [shares] = &peaks[..] else {
                    panic!("{peaks:?}")
                };
                assert_eq!(shares.len(), k);
                assert!(shares.iter().all(|&[_, live]| live == 0), "{shares:?}");
                let sum: isize = shares.iter().map(|&[peak, _]| peak).sum();
                assert!(sum > 0);
                assert!(
                    sum as usize <= largest_sum(&sigma, k),
                    "{root:?} width {k}: {sum} > S_k"
                );
            };
            for width in [3, 5] {
                check(&mut team.exec(5), width);
            }
            team.exec(5)
                .fork_sized(&[2, 3], |i, mut child| {
                    if i == 1 {
                        check(&mut child, 3);
                    }
                })
                .unwrap();
        }
    }
}

/// Sets the isometry gate's allowance on this thread (a leader's) until
/// dropped.
struct AllowanceGuard(Option<usize>);

impl AllowanceGuard {
    fn set(bytes: usize) -> Self {
        Self(GATE_ALLOWANCE.with(|a| a.replace(Some(bytes))))
    }
}

impl Drop for AllowanceGuard {
    fn drop(&mut self) {
        GATE_ALLOWANCE.with(|a| a.set(self.0));
    }
}

/// Runs `check` on the serial token, then on team tokens at forced widths
/// 2, 3 and 5, in a child team of width 3, and calibrated on a zero-cost
/// team, asserting that each team run opened a section.
fn on_gate_tokens(check: impl Fn(Option<&mut threadteam::Exec<'_>>, &str) + Sync) {
    let _allow = AllowanceGuard::set(usize::MAX / 2);
    check(None, "serial");
    let team = layer_team(5);
    for width in [2, 3, 5] {
        let _force = crate::stage::force_width(width);
        crate::stage::SECTIONS.with(|s| s.borrow_mut().clear());
        check(Some(&mut team.exec(5)), &format!("width {width}"));
        assert!(!crate::stage::SECTIONS.with(|s| s.take()).is_empty());
    }
    team.exec(5)
        .fork_sized(&[2, 3], |i, mut child| {
            if i == 1 {
                let _allow = AllowanceGuard::set(usize::MAX / 2);
                let _force = crate::stage::force_width(3);
                check(Some(&mut child), "child");
            }
        })
        .unwrap();
    let zero = threadteam::WidthCosts::flat(std::time::Duration::ZERO);
    let free = threadteam::Pool::builder()
        .threads(3)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .dispatch_costs(threadteam::DispatchCosts::new(zero, zero, zero))
        .build()
        .unwrap()
        .into_team(3)
        .unwrap();
    check(Some(&mut free.exec(3)), "calibrated");
}

/// Sets this thread's support chunk until dropped.
struct ChunkGuard(Option<usize>);

impl ChunkGuard {
    fn set(chunk: usize) -> Self {
        Self(SUPPORT_CHUNK_OVERRIDE.with(|c| c.replace(Some(chunk))))
    }
}

impl Drop for ChunkGuard {
    fn drop(&mut self) {
        SUPPORT_CHUNK_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// [`on_gate_tokens`] with the support check in chunks of four entries,
/// asserting that every team run, and no serial one, opened a support
/// section, so isometry sections cannot stand in for support coverage.
fn on_support_tokens(check: impl Fn(Option<&mut threadteam::Exec<'_>>, &str) + Sync) {
    on_gate_tokens(|exec, token| {
        let _chunk = ChunkGuard::set(4);
        SUPPORT_SECTIONS.with(|s| s.set(0));
        let team = exec.is_some();
        check(exec, token);
        let opened = SUPPORT_SECTIONS.with(std::cell::Cell::get);
        assert_eq!(opened > 0, team, "{token}: {opened} support sections");
    });
}

/// With four-entry chunks, every token returns the serial loop's first
/// support error: the earliest failing entry across chunks; the range before
/// finiteness within one entry; finiteness before a split column at one
/// entry; a split column before a later failure, within one chunk and
/// across chunks; a failure before a later split column. A column across
/// chunk boundaries gives the serial runs.
#[test]
fn chunked_support_keeps_the_first_serial_error() {
    let root = RootSystem::G2;
    let (good, l, n) = rounded(root, &G27, &G27, &G27);
    let data = CartanData::new(root);
    let modules = [&l[0], &l[1], &l[2]];
    let engines = [l[0].engine(), l[1].engine(), l[2].engine()];
    // The first chunk after the first column's run. Moving that column's
    // first entry to `base + i` splits the column there.
    let column = |x: &MEntry| (x.m3, x.mu);
    let first = good
        .iter()
        .take_while(|x| column(x) == column(&good[0]))
        .count();
    assert!(first >= 2);
    let base = (first / 4 + 1) * 4;
    assert!(good.len() >= base + 12);
    let split = |i: usize| {
        let mut e = good.clone();
        let x = e.remove(0);
        e.insert(base + i, x);
        assert_ne!(column(&e[base + i - 1]), column(&x));
        e
    };
    let nan = |mut e: Vec<MEntry>, i: usize| {
        e[base + i].value = f64::NAN;
        e
    };
    let out_of_range = |mut e: Vec<MEntry>, i: usize| {
        e[base + i].m3 = u32::MAX;
        e
    };
    let nonfinite = Err(GateError::NonFinite { gate: "isometry" });
    let cases = [
        (
            "nan before a later chunk's range",
            out_of_range(nan(good.clone(), 1), 9),
            nonfinite.clone(),
        ),
        (
            "range and nan in one entry",
            nan(out_of_range(good.clone(), 1), 1),
            Err(GateError::Support),
        ),
        ("nan on a split entry", nan(split(1), 1), nonfinite.clone()),
        (
            "split before a nan in its chunk",
            nan(split(1), 2),
            Err(GateError::Support),
        ),
        (
            "split before a later chunk's nan",
            nan(split(1), 6),
            Err(GateError::Support),
        ),
        ("nan before a later split", nan(split(6), 1), nonfinite),
        (
            "range at the last entry",
            {
                let mut e = good.clone();
                e.last_mut().unwrap().mu = n as u32;
                e
            },
            Err(GateError::Support),
        ),
    ];
    let boundary = support_runs(modules, n, &engines, &good, None).unwrap();
    assert!(boundary
        .iter()
        .any(|&(s, t)| t > s + 1 && s / 4 != (t - 1) / 4));
    on_support_tokens(|mut exec, token| {
        for (name, e, want) in &cases {
            assert_eq!(
                &check_rounded(&data, &l[0], &l[1], &l[2], n, e, exec.as_deref_mut()),
                want,
                "{token} {name}"
            );
        }
        assert_eq!(
            support_runs(modules, n, &engines, &good, exec.as_deref_mut()).as_ref(),
            Ok(&boundary),
            "{token}"
        );
    });
}

/// The first failing block in weight order is the gate's result at every
/// width: against a later block with a larger residual, and against a later
/// block whose finite entries overflow the Gram sum.
#[test]
fn isometry_gate_reports_the_first_failing_block_at_every_width() {
    let root = RootSystem::G2;
    let (good, l, n) = rounded(root, &G27, &G27, &G27);
    let data = CartanData::new(root);
    let c = &l[2];
    let weight_of = |m: u32| c.space[c.public.iter().position(|&p| p == m).unwrap()];
    // A column of the first weight block and one of the last.
    let early = c.public[0];
    let late = *c.public.iter().max_by_key(|&&m| weight_of(m)).unwrap();
    assert!(weight_of(early) < weight_of(late));
    let scaled = |e: &mut Vec<MEntry>, m: u32, f: f64| {
        e.iter_mut()
            .filter(|x| (x.m3, x.mu) == (m, 0))
            .for_each(|x| x.value *= f)
    };
    let mut larger_later = good.clone();
    scaled(&mut larger_later, early, 1.01);
    scaled(&mut larger_later, late, 1.1);
    let mut overflow_later = good.clone();
    scaled(&mut overflow_later, early, 1.01);
    let i = overflow_later.iter().position(|x| x.m3 == late).unwrap();
    overflow_later[i].value = 1e200;
    on_gate_tokens(|mut exec, token| {
        for (name, e) in [
            ("larger later", &larger_later),
            ("overflow later", &overflow_later),
        ] {
            match check_rounded(&data, &l[0], &l[1], &l[2], n, e, exec.as_deref_mut()) {
                Err(GateError::Residual {
                    gate: "isometry",
                    residual,
                }) => assert!(
                    (residual - 0.0201).abs() < 1e-6,
                    "{token} {name}: {residual}"
                ),
                other => panic!("{token} {name}: {other:?}"),
            }
        }
    });
}

/// On team tokens, with the support check in four-entry chunks, it still
/// runs before the isometry gate, and the ladder gate only after every
/// isometry block passes.
#[test]
fn team_gates_keep_support_isometry_ladder_order() {
    let root = RootSystem::G2;
    let (good, l, n) = rounded(root, &G7, &G14, &G64);
    let data = CartanData::new(root);
    let c = &l[2];
    // Flipping the first descent's column breaks only the ladder gate.
    let top = &c.module.weights[0].mu;
    let nu: Vec<i64> = (0..2).map(|i| top[i] - data.c(0, i)).collect();
    let descent = c.module.weights[c.module.weight_index(&nu).unwrap()].offset as u32;
    let mut ladder = good.clone();
    ladder
        .iter_mut()
        .filter(|x| x.m3 == descent)
        .for_each(|x| x.value = -x.value);
    // Plus a rescaled column in the last weight block.
    let last = *c
        .public
        .iter()
        .max_by_key(|&&m| c.space[m as usize])
        .unwrap();
    let mut both = ladder.clone();
    both.iter_mut()
        .filter(|x| x.m3 == last)
        .for_each(|x| x.value *= 1.01);
    // Plus an entry off its weight.
    let mut support = both.clone();
    support[0].m1 = if support[0].m1 == 0 { 1 } else { 0 };
    on_support_tokens(|mut exec, token| {
        let mut run =
            |e: &[MEntry]| check_rounded(&data, &l[0], &l[1], &l[2], n, e, exec.as_deref_mut());
        assert!(
            matches!(
                run(&ladder),
                Err(GateError::Residual { gate: "ladder", .. })
            ),
            "{token}"
        );
        assert!(
            matches!(
                run(&both),
                Err(GateError::Residual {
                    gate: "isometry",
                    ..
                })
            ),
            "{token}"
        );
        assert_eq!(run(&support), Err(GateError::Support), "{token}");
    });
}

/// A channel failing a gate is never retained, neither its view nor its exact
/// channel, its error is a typed generation failure, and once the fault (on
/// every attempt of this thread) is cleared a valid retry builds and retains
/// it once: on the
/// serial token, and on a team token whose support check runs in a section
/// of four-entry chunks. The channel is used by no other test, so no
/// concurrent test publishes it; the cache is reset before the team run.
#[test]
fn failed_gate_is_not_retained_and_retry_succeeds() {
    // Resetting tests hold this lock; warm-build checks must not overlap them.
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fam = GeneralFamily::new(RootSystem::G2);
    let (a, b, c) = (G7.to_vec(), G77P.to_vec(), vec![2, 1]);
    let [la, lb, lc] = [&a, &b, &c].map(|x| Label::new(x));
    assert_eq!(fam.mult(la, lb, lc).unwrap(), 1);
    let resident = || crate::cache::cgc_channel_is_resident(RootSystem::G2, [&a, &b, &c]);
    let exact_resident =
        || crate::cache::cgc_exact_channel_is_resident(RootSystem::G2, [&a, &b, &c]);
    let team = layer_team(5);
    for on_team in [false, true] {
        let mut exec = team.exec(5);
        let mut exec = on_team.then_some(&mut exec);
        let _force = on_team.then(|| crate::stage::force_width(3));
        let _chunk = on_team.then(|| ChunkGuard::set(4));
        if on_team {
            crate::cache::reset();
        }
        assert!(!resident(), "team {on_team}");
        SUPPORT_SECTIONS.with(|s| s.set(0));
        CORRUPT.with(|x| x.set(Some(|e| e[0].value = f64::NAN)));
        let err = fam.cgc_entries(la, lb, lc, exec.as_deref_mut()).err();
        CORRUPT.with(|x| x.set(None));
        assert_eq!(
            SUPPORT_SECTIONS.with(std::cell::Cell::get) > 0,
            on_team,
            "support section on the failing request"
        );
        let err = err.unwrap();
        assert_eq!(
            err,
            LieError::from(GateError::NonFinite { gate: "isometry" })
        );
        assert!(matches!(err, LieError::Generation(_)));
        // Neither the view nor its exact channel is retained; the norm
        // tables it published first are valid and may stay.
        assert!(!resident());
        assert!(!exact_resident());
        let good = fam.cgc_entries(la, lb, lc, exec.as_deref_mut()).unwrap();
        assert!(resident() && exact_resident());
        let builds = BUILDS.with(std::cell::Cell::get);
        let again = fam.cgc_entries(la, lb, lc, exec).unwrap();
        assert_eq!(
            BUILDS.with(std::cell::Cell::get),
            builds,
            "warm channel must not regenerate"
        );
        assert!(Arc::ptr_eq(&again, &good));
    }
}

/// Gates 6 and 7 run on every completed F and R block before it is retained.
/// The labels are used by no other test.
#[test]
fn failed_block_gates_are_not_retained() {
    let fam = GeneralFamily::new(RootSystem::C(3));
    let v: &[i64] = &[1, 0, 0];
    let sym: &[i64] = &[2, 0, 0];
    let (v, sym) = (Label::new(v), Label::new(sym));
    let f = [v, v, v, v, sym, sym];
    let r = [v, v, sym];
    CORRUPT_BLOCK.with(|x| x.set(Some(|x| x * 2.0)));
    let bad_r = fam.r_symbol(r);
    CORRUPT_BLOCK.with(|x| x.set(Some(|_| f64::INFINITY)));
    let bad_f_inf = fam.f_symbol(f, None);
    CORRUPT_BLOCK.with(|x| x.set(None));
    assert!(matches!(
        bad_r,
        Err(ref e @ LieError::Generation(_)) if matches!(
            std::error::Error::source(e).and_then(|g| g.source())
                .and_then(|g| g.downcast_ref::<GateError>()),
            Some(GateError::Residual { gate: "R", .. })
        )
    ));
    assert_eq!(
        bad_f_inf,
        Err(LieError::from(GateError::NonFinite { gate: "F" }))
    );
    let good_r = fam.r_symbol(r).unwrap();
    assert_eq!(good_r.as_slice(), [1.0]);
    let good_f = fam.f_symbol(f, None).unwrap();
    assert!(good_f
        .as_slice()
        .iter()
        .all(|x| x.is_finite() && x.abs() <= 1.0));
}

/// §8 oracle 5 for the Gelfand–Tsetlin basis and the classical
/// Gram–Schmidt bases: every channel is an exact isometric intertwiner with
/// weight support, including A(1), the B spinor and vector, the D3 adjoint
/// (`N = 2`) and the D4 half-spinor.
#[test]
fn gt_and_classical_products_are_exact_isometric_intertwiners() {
    use RootSystem::{A, B, C, D};
    for (root, a, b) in [
        (A(1), &[2][..], &[3][..]),
        (A(2), &[1, 1], &[1, 1]),
        (A(3), &[1, 0, 1], &[0, 1, 0]),
        (B(2), &[0, 1], &[0, 1]),
        (B(2), &[1, 0], &[1, 0]),
        (C(2), &[1, 1], &[1, 1]),
        (D(3), &[0, 1, 1], &[0, 1, 1]),
        (D(4), &[0, 0, 0, 1], &[0, 0, 0, 1]),
    ] {
        check_product(root, a, b);
    }
}

/// §8 oracle 5 on the `N = 3` channel Sp(4) `35 ⊗ 35 → 35`.
#[test]
fn c2_35x35_multiplicity_three_is_exact() {
    let fam = GeneralFamily::new(RootSystem::C(2));
    check_channel(&fam, &[2, 1], &[2, 1], &[2, 1], 3);
}

/// One channel request builds each distinct module label at most once, even
/// when the CGC tier retains nothing (a reset before every load stands in for
/// a zero budget): `λ ⊗ 𝟙 → λ`, `a ⊗ a → c`, and a zero-multiplicity channel
/// whose weight occurs, so the exact nullity check and the channel share the
/// modules. Concurrent tests can only turn a build into a hit, hence `≤`.
/// The bits equal those of a request with retention.
#[test]
fn channel_request_builds_each_module_label_once() {
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fam = GeneralFamily::new(RootSystem::G2);
    let bits = |a: &[i64], b: &[i64], c: &[i64]| {
        let ch = fam
            .cgc_entries(Label::new(a), Label::new(b), Label::new(c), None)
            .unwrap();
        (
            ch.mult,
            ch.iter().map(|e| e.value.to_bits()).collect::<Vec<_>>(),
        )
    };
    let builds = || BUILDS.with(std::cell::Cell::get);
    for ([a, b, c], distinct, mult) in [
        ([G27, [0, 0], G27], 2, 1),
        ([G7, G7, G14], 2, 1),
        ([G7, [0, 0], [0, 0]], 2, 0),
    ] {
        crate::cache::reset();
        BEFORE_LOAD.with(|h| h.set(Some(crate::cache::reset)));
        let before = builds();
        let rejected = bits(&a, &b, &c);
        let after = builds();
        BEFORE_LOAD.with(|h| h.set(None));
        assert!(after[0] - before[0] <= distinct, "{a:?} {b:?} {c:?}");
        crate::cache::reset();
        let retained = bits(&a, &b, &c);
        assert_eq!(retained.0, mult);
        assert_eq!(rejected, retained);
    }
    crate::cache::reset();
}

/// An F request whose six labels are distinct and admissible: SU(3)
/// `F^{3, 8, 6}_{1}[6̄, 3̄]`.
const A2_F6: [[i64; 2]; 6] = [[1, 0], [1, 1], [2, 0], [0, 0], [0, 2], [0, 1]];

/// One F or R request builds each distinct module label at most once across
/// its channels, even when the CGC tier retains nothing (a reset before every
/// load): R with `a ≠ b`, whose two channels need the same modules, and F
/// with three and with six distinct labels. The request holds at most the
/// distinct labels for R and at most five modules for six F labels, and none
/// once it returns. Concurrent tests can only turn a build into a hit, hence
/// `≤`. The bits equal those of a request with retention.
#[test]
fn f_and_r_requests_build_each_module_label_once() {
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let g2 = GeneralFamily::new(RootSystem::G2);
    let a2 = GeneralFamily::new(RootSystem::A(2));
    let builds = || BUILDS.with(std::cell::Cell::get)[0];
    let r = |fam: &GeneralFamily, [a, b, c]: [&[i64]; 3]| {
        let block = fam.r_symbol([a, b, c].map(Label::new)).unwrap();
        block
            .as_slice()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let f = |fam: &GeneralFamily, l: [[i64; 2]; 6]| {
        let block = fam.f_exact(l.each_ref().map(|x| Label::new(x))).unwrap();
        crate::rounding::blocks::round_block(&block)
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let check = |i: usize, request: &dyn Fn() -> Vec<u64>, distinct: usize, peak: usize| {
        crate::cache::reset();
        REQUEST_MODULES.with(|c| c.set([0; 2]));
        BEFORE_LOAD.with(|h| h.set(Some(crate::cache::reset)));
        let before = builds();
        let rejected = request();
        let after = builds();
        BEFORE_LOAD.with(|h| h.set(None));
        assert!(after - before <= distinct, "request {i}");
        let [live, max] = REQUEST_MODULES.with(std::cell::Cell::get);
        assert_eq!(live, 0, "request {i}");
        let at = AT_CONTRACTION.with(std::cell::Cell::take);
        assert_eq!(at, Some(0), "request {i}: modules held at contraction");
        assert!(max <= peak, "request {i}: {max} held");
        crate::cache::reset();
        let retained = request();
        assert!(!retained.is_empty());
        assert_eq!(rejected, retained, "request {i}");
    };
    check(0, &|| r(&g2, [&G7, &G14, &G7]), 2, 2);
    check(1, &|| f(&g2, [G27, G27, G27, G27, G7, G14]), 3, 3);
    BEFORE_FOURTH.with(|b| b.borrow_mut().clear());
    check(2, &|| f(&a2, A2_F6), 6, 5);
    // Only the fourth channel's labels (a, f, d) remain before it loads.
    let mut held = BEFORE_FOURTH.with(|b| b.take());
    held.sort();
    let mut afd = vec![A2_F6[0].to_vec(), A2_F6[5].to_vec(), A2_F6[3].to_vec()];
    afd.sort();
    assert_eq!(held, afd);
    crate::cache::reset();
}

thread_local! {
    static LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// An F generation whose two channels and two seed sets are resident loads
/// exactly those four: it builds no module and holds none.
#[test]
fn resident_channels_load_no_module() {
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fam = GeneralFamily::new(RootSystem::A(2));
    let labels = A2_F6.each_ref().map(|x| Label::new(x));
    crate::cache::reset();
    let warm = fam.f_symbol(labels, None).unwrap();
    crate::cache::trim_to(crate::cache::CoefficientCacheTier::FSymbol, 0);
    REQUEST_MODULES.with(|c| c.set([0; 2]));
    LOADS.with(|c| c.set(0));
    BEFORE_LOAD.with(|h| h.set(Some(|| LOADS.with(|c| c.set(c.get() + 1)))));
    let hit = fam.f_symbol(labels, None).unwrap();
    BEFORE_LOAD.with(|h| h.set(None));
    assert_eq!(LOADS.with(std::cell::Cell::get), 4);
    assert_eq!(REQUEST_MODULES.with(std::cell::Cell::get), [0; 2]);
    assert_eq!(warm.as_slice(), hit.as_slice());
    crate::cache::reset();
}

/// Publication compacts every retained rational, so the module charge
/// bounds what the ladders own even when an exact value arrives with spare
/// limb capacity.
#[cfg(feature = "lie-generated")]
#[test]
fn published_ladders_are_charged_what_they_own() {
    use malachite_nz::natural::Natural;
    let live = crate::audit_alloc::thread_live_bytes;
    let data = CartanData::new(RootSystem::G2);
    let mut module = IrrepModule::new(&data, &G7).unwrap();
    let mut limbs = Vec::with_capacity(4096);
    limbs.extend([1u64, 1]);
    let bloated = Q::from(malachite_q::Rational::from(Natural::from_owned_limbs_asc(
        limbs,
    )));
    module.weights[1].norms[0] = bloated;
    let public = (0..module.dim as u32).collect();
    let ladders = Ladders::from_module(module, public);
    let charged = ladders.bytes();
    let before = live();
    drop(ladders);
    let freed = before - live();
    assert!(
        freed > 0 && freed as usize <= charged,
        "{freed} > {charged}"
    );
}

/// A real team of `width` threads for the layer descent.
fn layer_team(width: usize) -> threadteam::Team {
    threadteam::Pool::builder()
        .threads(width)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(width)
        .unwrap()
}

/// Channels with `N = 2` in the GT (`A_r`) and Gram–Schmidt (G2) bases,
/// with several layers and several weights per layer.
fn layer_channels() -> Vec<(RootSystem, [Vec<i64>; 3])> {
    let l = |x: &[i64]| x.to_vec();
    vec![
        (RootSystem::A(2), [l(&[1, 1]), l(&[1, 1]), l(&[1, 1])]),
        (
            RootSystem::A(3),
            [l(&[1, 0, 1]), l(&[1, 0, 1]), l(&[1, 0, 1])],
        ),
        (RootSystem::G2, [l(&G27), l(&G27), l(&G64)]),
        (RootSystem::G2, [l(&G27), l(&G27), l(&G27)]),
    ]
}

fn bits(entries: &[MEntry]) -> Vec<(u32, u32, u32, u32, u64)> {
    entries
        .iter()
        .map(|e| (e.m1, e.m2, e.m3, e.mu, e.value.to_bits()))
        .collect()
}

/// The layer descent and its one column stage give the serial exact channel
/// and the serial view entries bit for bit and in order,
/// through real sections of widths 2–5, widths above a stage's items, and a
/// narrow child token of a team section; each forced stage really opened a
/// section, under the shares' no-cache guard, the column stage that writes
/// and rounds, the integralization-only stage and the rounding of a resident
/// exact channel among them. At a forced width every layer
/// of two or more weights builds its product spaces in a section of its
/// own, so phase A reads each `tos[w]` from that section; calibrated, every
/// layer whose first weight leaves two or more to share does.
#[test]
fn layer_descent_matches_the_serial_bits_at_every_width() {
    let built = || CONSTRUCTION_SECTIONS.with(|n| n.replace(0));
    let mut calibrated_layers = 0;
    for (root, [x, y, z]) in layer_channels() {
        let data = CartanData::new(root);
        let [a, b, c] = [&x, &y, &z].map(|l| Ladders::new(&data, l).unwrap());
        let n = data
            .label_multiplicity(Label::new(&x), Label::new(&y), &z, None)
            .unwrap() as usize;
        assert!(n >= 2, "{root:?}");
        // Weights per depth layer of `c`, below the highest weight.
        let weights = &c.module.weights;
        let mut sizes = vec![0usize; weights.last().unwrap().k.iter().sum::<i64>() as usize + 1];
        for s in weights {
            sizes[s.k.iter().sum::<i64>() as usize] += 1;
        }
        let shared = |least: usize| sizes[1..].iter().filter(|&&l| l >= least).count();
        assert!(shared(2) > 0, "{root:?}");
        let _ = built();
        let serial = bits(&rounded_entries(&data, &a, &b, &c, n, None).unwrap());
        assert!(!serial.is_empty());
        let serial_exact = exact_channel(&data, &a, &b, &c, n, false, None).unwrap();
        let (inline, _) = fresh_channel(&data, &a, &b, &c, n, None).unwrap();
        assert!(
            inline == serial_exact,
            "{root:?}: write-and-round equals integralize"
        );
        let _ = built();
        // Neither the serial nor a plain-pool token builds in a section.
        let pool = threadteam::Pool::builder()
            .threads(4)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap();
        {
            let _force = crate::stage::force_width(4);
            for mut exec in [
                threadteam::Exec::serial(),
                threadteam::Exec::new(&pool, 4).unwrap(),
            ] {
                let got = rounded_entries(&data, &a, &b, &c, n, Some(&mut exec)).unwrap();
                assert_eq!((bits(&got), built()), (serial.clone(), 0), "{root:?}");
            }
        }
        let team = layer_team(5);
        for width in [2, 3, 4, 5, 64] {
            let _force = crate::stage::force_width(width);
            crate::stage::SECTIONS.with(|s| s.borrow_mut().clear());
            let integral = || exact::INTEGRAL_SECTIONS.with(|s| s.replace(0));
            let round = || crate::rounding::cgc::ROUND_SECTIONS.with(|s| s.replace(0));
            let columns = || crate::lie::general::family::COLUMN_SECTIONS.with(|s| s.replace(0));
            let _ = (integral(), round(), columns());
            let (fresh, got) =
                fresh_channel(&data, &a, &b, &c, n, Some(&mut team.exec(5))).unwrap();
            assert_eq!(bits(&got), serial, "{root:?} width {width}");
            assert!(fresh == serial_exact, "{root:?} width {width}");
            assert_eq!(
                (columns(), integral(), round()),
                (1, 0, 0),
                "{root:?} width {width}: one column stage"
            );
            let norms = [
                NormTable::new(&a).unwrap(),
                NormTable::new(&b).unwrap(),
                NormTable::new(&c).unwrap(),
            ];
            let resident = round_channel(
                &fresh,
                [&norms[0], &norms[1], &norms[2]],
                Some(&mut team.exec(5)),
            );
            assert_eq!(bits(&resident.entries), serial, "{root:?} width {width}");
            assert_eq!(round(), 1, "{root:?} width {width}");
            assert_eq!(built(), shared(2), "{root:?} width {width}");
            let exact = exact_channel(&data, &a, &b, &c, n, false, Some(&mut team.exec(5)));
            assert!(exact.unwrap() == serial_exact, "{root:?} width {width}");
            assert_eq!(integral(), 1, "{root:?} width {width}");
            let _ = built();
            let sections = crate::stage::SECTIONS.with(|s| s.take());
            assert!(!sections.is_empty(), "{root:?} width {width}");
            assert!(
                sections.iter().all(|&k| (2..=width.min(5)).contains(&k)),
                "{root:?} width {width}: {sections:?}"
            );
        }
        // Children of width 2 and 3 of one team section.
        team.exec(5)
            .fork_sized(&[2, 3], |_, mut child| {
                let _force = crate::stage::force_width(3);
                let _ = built();
                let got = rounded_entries(&data, &a, &b, &c, n, Some(&mut child)).unwrap();
                assert_eq!(bits(&got), serial, "{root:?} child");
                assert_eq!(built(), shared(2), "{root:?} child");
            })
            .unwrap();
        // Calibrated on the real clock with zero dispatch costs.
        let zero = threadteam::WidthCosts::flat(std::time::Duration::ZERO);
        let free = threadteam::Pool::builder()
            .threads(3)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .dispatch_costs(threadteam::DispatchCosts::new(zero, zero, zero))
            .build()
            .unwrap()
            .into_team(3)
            .unwrap();
        let got = rounded_entries(&data, &a, &b, &c, n, Some(&mut free.exec(3))).unwrap();
        assert_eq!(bits(&got), serial, "{root:?} calibrated");
        assert_eq!(built() > 0, shared(3) > 0, "{root:?} calibrated");
        calibrated_layers += shared(3);
    }
    assert!(calibrated_layers > 0);
}

/// The layer descent's live exact set, with every candidate counted as soon
/// as its stage returns and every share's dropped states merged on the
/// leader, stays within two depth layers plus one layer's candidates and
/// ends at zero; its rounded columns are each placed once
/// (`docs/gauge_cartan.md` §9). Row-start scratch, one per participant, is
/// `stage::tests::sections_reuse_the_leaders_scratch`.
#[test]
fn layer_descent_holds_two_layers_plus_one_layers_candidates() {
    for (root, [x, y, z]) in layer_channels() {
        let data = CartanData::new(root);
        let [a, b, c] = [&x, &y, &z].map(|l| Ladders::new(&data, l).unwrap());
        let n = data
            .label_multiplicity(Label::new(&x), Label::new(&y), &z, None)
            .unwrap() as usize;
        let weights = &c.module.weights;
        let depth = |w: usize| weights[w].k.iter().sum::<i64>() as usize;
        let mut states = vec![0usize; depth(weights.len() - 1) + 1];
        let mut cands = states.clone();
        for (w, s) in weights.iter().enumerate() {
            let pairs = product_space(&a, &b, &s.mu).len();
            states[depth(w)] += s.norms.len() * pairs;
            cands[depth(w)] += s.kept.len() * pairs;
        }
        let bound = n
            * (1..states.len())
                .map(|l| states[l - 1] + states[l] + cands[l])
                .max()
                .unwrap();
        let team = layer_team(4);
        let _force = crate::stage::force_width(4);
        LIVE_EXACT.with(|l| l.set([0, 0]));
        COLUMNS.with(|l| l.set([0, 0]));
        let entries = rounded_entries(&data, &a, &b, &c, n, Some(&mut team.exec(4))).unwrap();
        let [live, max] = LIVE_EXACT.with(std::cell::Cell::get);
        assert_eq!(live, 0, "{root:?}: an exact vector outlived the descent");
        assert!(max <= bound, "{root:?}: live {max} > {bound}");
        // The exact payload: every column `(μ, m_c)` is emitted once, by
        // move, and holds exactly the entries of the view.
        assert_eq!(
            COLUMNS.with(std::cell::Cell::get),
            [n * c.dim(), entries.len()],
            "{root:?}"
        );
        // The bound restricts: it is below the whole channel.
        assert!(bound < n * states.iter().sum::<usize>(), "{root:?}");
    }
}

// ---------------------------------------------------------------------------
// Exact retention: seeds, norm tables, views over exact channels.
// ---------------------------------------------------------------------------

/// The retained seeds are the highest-weight column of the channel: per `μ`
/// the normalized signed squares `x²/N_μ` (sign of `x`) of `√N_μ Φ_μ(v_λ)`
/// over `P`, at public indices, on Gram–Schmidt and GT bases with `N = 2`.
/// Rank-one seeds are refused at the boundary.
#[test]
fn seeds_are_the_highest_weight_column() {
    for (root, a, b, c) in [
        (RootSystem::G2, G27.to_vec(), G27.to_vec(), G27.to_vec()),
        (RootSystem::A(2), vec![1, 1], vec![1, 1], vec![1, 1]),
        (
            RootSystem::A(3),
            vec![1, 0, 1],
            vec![1, 0, 1],
            vec![1, 0, 1],
        ),
    ] {
        let fam = GeneralFamily::new(root);
        let (ch, ma, mb, _) = fam.channel(&a, &b, &c).unwrap();
        let mut want = Vec::new();
        for mu in 0..ch.mult {
            for (&(pa, pb), x) in ch.spaces[0].pairs.iter().zip(&ch.phi[0][mu]) {
                if x.is_zero() {
                    continue;
                }
                let sq = (x * x / &ch.seed_norms[mu]).to_rational();
                let sq = if x.signum().is_lt() { -sq } else { sq };
                want.push((ma.public[pa], mb.public[pb], mu as u32, sq));
            }
        }
        let [la, lb, lc] = [&a, &b, &c].map(|x| Label::new(x));
        let seeds = fam
            .cgc_seeds_in(la, lb, lc, &mut RequestModules::default())
            .unwrap();
        assert_eq!(seeds.mult(), 2, "{root:?}");
        assert!(seeds.signed_squares() == want, "{root:?}");
        // The seed column read in place gives the same signed squares.
        let mut read = Vec::new();
        for mu in 0..seeds.mult() {
            let col = seeds.column_coords(mu);
            assert_eq!((col.mu(), col.mc()), (mu, 0));
            let rho = malachite_q::Rational::from_naturals(
                col.vertex().num().clone(),
                col.vertex().den().clone(),
            );
            for (j, &(ma, mb)) in col.pairs().iter().enumerate() {
                let x = malachite_q::Rational::from(crate::exact::radical::words_natural(
                    col.magnitude(j),
                ));
                let sq = &x * &x * &rho;
                let sq = if col.is_negative(j) { -sq } else { sq };
                read.push((ma, mb, mu as u32, sq));
            }
        }
        assert!(read == want, "{root:?}: column_coords");
    }
    let one = Label::new(&[1]);
    assert!(matches!(
        GeneralFamily::new(RootSystem::A(1)).cgc_seeds_in(
            one,
            one,
            Label::new(&[2]),
            &mut RequestModules::default()
        ),
        Err(LieError::Unsupported { .. })
    ));
}

/// A norm table is its module's norms moved to public indices, with
/// `n_m = ν_m g/Δ` and every `ν_m ≥ 1` and the top at the highest weight's
/// public index; at least one GT module of the fixtures has a nontrivial
/// public map.
#[test]
fn norm_tables_follow_the_public_index() {
    let mut permuted = false;
    for (root, l) in [
        (RootSystem::A(2), vec![1, 1]),
        (RootSystem::A(2), vec![2, 1]),
        (RootSystem::A(3), vec![1, 0, 1]),
        (RootSystem::G2, G27.to_vec()),
    ] {
        let data = CartanData::new(root);
        let m = Ladders::new(&data, &l).unwrap();
        let t = NormTable::new(&m).unwrap();
        let scale = malachite_q::Rational::from_naturals(t.content().clone(), t.den().clone());
        for e in 0..m.dim() {
            let p = m.public[e] as usize;
            permuted |= p != e;
            assert_eq!(t.norm[p], m.norm[e], "{root:?} {l:?}");
            assert!(!t.nu().is_negative(p) && t.nu().bits(p) > 0);
            let nu = malachite_q::Rational::from(t.nu().integer(p));
            assert_eq!(nu * &scale, m.norm[e].to_rational(), "{root:?} {l:?}");
        }
        assert_eq!(t.top, m.public[0]);
    }
    assert!(permuted, "a GT fixture permutes its indices");
}

/// A stored norm table decodes to the generated one, field for field: the
/// derived `ν`, `Δ` and `g` are rebuilt from the norms, for GT modules (at
/// least one with a nontrivial public map), G2 and E6.
#[cfg(feature = "disk-cache")]
#[test]
fn stored_norm_tables_are_the_generated_ones() {
    let mut permuted = false;
    for (root, l) in [
        (RootSystem::A(2), vec![1, 1]),
        (RootSystem::A(2), vec![2, 1]),
        (RootSystem::A(3), vec![1, 0, 1]),
        (RootSystem::G2, G27.to_vec()),
        (RootSystem::E6, vec![1, 0, 0, 0, 0, 0]),
    ] {
        let data = CartanData::new(root);
        let m = Ladders::new(&data, &l).unwrap();
        permuted |= m.public.iter().enumerate().any(|(e, &p)| p as usize != e);
        let t = NormTable::new(&m).unwrap();
        let mut out = Vec::new();
        t.encode(&mut out);
        assert_eq!(Some(out.len()), t.encoded_len(), "{root:?}");
        assert_eq!(NormTable::decode(&out, m.dim()), Some(t), "{root:?}");
    }
    assert!(permuted, "a GT fixture permutes its indices");
}

/// Warm loads of an exact channel, its seeds and a norm table are each one
/// cache search with no allocation and generate nothing on this thread.
#[cfg(feature = "lie-generated")]
#[test]
#[ignore = "needs an isolated global cache; light; CI test_suites default job runs it by exact name, single thread"]
fn warm_exact_loads_are_one_search_without_allocation() {
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fam = GeneralFamily::new(RootSystem::A(2));
    let o = Label::new(&[1, 1]);
    let exact = fam.exact_channel(o, o, o, None).unwrap();
    let seeds = fam
        .cgc_seeds_in(o, o, o, &mut RequestModules::default())
        .unwrap();
    let norms = fam
        .norm_table_in(o, &mut RequestModules::default())
        .unwrap();
    let builds = BUILDS.with(std::cell::Cell::get);
    let calls = crate::audit_alloc::thread_allocation_calls;
    let search = |load: &mut dyn FnMut()| {
        crate::cache::SEARCHES.with(|n| n.set(0));
        let before = calls();
        load();
        (
            crate::cache::SEARCHES.with(std::cell::Cell::get),
            calls() - before,
        )
    };
    let mut warm = None;
    let got = search(&mut || warm = Some(fam.exact_channel(o, o, o, None).unwrap()));
    assert_eq!(got, (1, 0), "exact channel");
    assert!(Arc::ptr_eq(&warm.unwrap(), &exact));
    let mut warm = None;
    let got = search(&mut || {
        warm = Some(
            fam.cgc_seeds_in(o, o, o, &mut RequestModules::default())
                .unwrap(),
        )
    });
    assert_eq!(got, (1, 0), "seeds");
    assert!(Arc::ptr_eq(&warm.unwrap(), &seeds));
    let mut warm = None;
    let got = search(&mut || {
        warm = Some(
            fam.norm_table_in(o, &mut RequestModules::default())
                .unwrap(),
        )
    });
    assert_eq!(got, (1, 0), "norm table");
    assert!(Arc::ptr_eq(&warm.unwrap(), &norms));
    assert_eq!(BUILDS.with(std::cell::Cell::get), builds);
}

/// With its view evicted and its exact channel resident, a view miss rounds
/// the exact channel: no descent and no exact generation, and the same bits.
#[test]
fn view_miss_over_a_resident_exact_channel_runs_no_descent() {
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fam = GeneralFamily::new(RootSystem::G2);
    let [a, c] = [&G27, &G64].map(|x| Label::new(x));
    crate::cache::reset();
    let cold = fam.cgc_entries(a, a, c, None).unwrap();
    let exact = fam.exact_channel(a, a, c, None).unwrap();
    crate::cache::reset();
    let held = exact.clone();
    crate::cache::cgc_exact_channel(RootSystem::G2, [a, a, c], || Ok::<_, LieError>(held)).unwrap();
    COLUMNS.with(|x| x.set([0, 0]));
    let builds = BUILDS.with(std::cell::Cell::get);
    let warm = fam.cgc_entries(a, a, c, None).unwrap();
    assert_eq!(COLUMNS.with(std::cell::Cell::get), [0, 0], "no descent");
    assert_eq!(BUILDS.with(std::cell::Cell::get)[1], builds[1]);
    assert_eq!(bits(&warm), bits(&cold));
    crate::cache::reset();
}

/// A reset after the exact channel's publication and before its view's
/// retains neither (the exact entry is cleared, the view's epoch is stale),
/// returns the right bits, and the next call regenerates once and retains
/// both. The labels are used by no other test.
#[test]
fn reset_between_view_and_exact_publication_retains_neither() {
    static EXACT_AT_RESET: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    fn reset_after_exact() {
        let resident =
            crate::cache::cgc_exact_channel_is_resident(RootSystem::G2, [&G14, &G64, &G64]);
        EXACT_AT_RESET.store(resident, std::sync::atomic::Ordering::SeqCst);
        crate::cache::reset();
    }
    let _guard = crate::cache::TEST_CACHE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fam = GeneralFamily::new(RootSystem::G2);
    let [la, lb] = [&G14, &G64].map(|x| Label::new(x));
    let resident = || {
        (
            crate::cache::cgc_channel_is_resident(RootSystem::G2, [&G14, &G64, &G64]),
            crate::cache::cgc_exact_channel_is_resident(RootSystem::G2, [&G14, &G64, &G64]),
        )
    };
    crate::cache::reset();
    EXACT_AT_RESET.store(false, std::sync::atomic::Ordering::SeqCst);
    AFTER_EXACT.with(|h| h.set(Some(reset_after_exact)));
    let first = fam.cgc_entries(la, lb, lb, None).unwrap();
    AFTER_EXACT.with(|h| h.set(None));
    assert!(
        EXACT_AT_RESET.load(std::sync::atomic::Ordering::SeqCst),
        "the exact channel was published before the reset"
    );
    assert_eq!(resident(), (false, false));
    let builds = BUILDS.with(std::cell::Cell::get)[1];
    let again = fam.cgc_entries(la, lb, lb, None).unwrap();
    assert_eq!(
        BUILDS.with(std::cell::Cell::get)[1],
        builds + 1,
        "regenerated once"
    );
    assert_eq!(resident(), (true, true));
    assert_eq!(bits(&first), bits(&again));
    crate::cache::reset();
}

/// The view keeps an exactly nonzero coordinate that rounds to a signed zero
/// and has no entry for an exactly zero one, which `LieCgc::get` reads as
/// `+0.0`; serially and through a section of the rounding stage alike.
#[test]
fn view_keeps_rounded_zeros_and_omits_exact_zeros() {
    let r = |n: i64, d: malachite_nz::natural::Natural| {
        Q::from(malachite_q::Rational::from_naturals(
            malachite_nz::natural::Natural::from(n.unsigned_abs()),
            d,
        )) * Q::from(n.signum())
    };
    let tiny = malachite_nz::natural::Natural::from(1u32) << 1100u32;
    // `2 ⊗ 2 → 2` with `N = 2`, four columns `μ·2 + m_c`: in `μ = 0, m_c = 0`
    // `(0,0)` is `−2^-1100`, `(0,1)` and `(1,0)` are exactly zero, `(1,1)` is
    // `1`; the other columns hold `±1`.
    let one = || Q::from(1);
    let columns = vec![
        exact::Column::new(vec![(0, 0, r(-1, tiny)), (1, 1, one())]),
        exact::Column::new(vec![(0, 1, one())]),
        exact::Column::new(vec![(1, 0, one())]),
        exact::Column::new(vec![(0, 0, one()), (1, 1, Q::from(-1))]),
    ];
    let exact =
        exact::ExactCgc::from_columns([2, 2, 2], columns, &[one(), one()], false, None).unwrap();
    let unit = |dim: usize| NormTable::from_parts(vec![Q::from(1); dim].into(), 0).unwrap();
    let two = unit(2);
    let (p, m) = (1.0f64.to_bits(), (-1.0f64).to_bits());
    let check = |view: CgcChannel, token: &str| {
        let got: Vec<_> = view
            .iter()
            .map(|e| (e.m1, e.m2, e.m3, e.mu, e.value.to_bits()))
            .collect();
        assert_eq!(
            got,
            [
                (0u32, 0u32, 0u32, 0u32, (-0.0f64).to_bits()),
                (1, 1, 0, 0, p),
                (0, 1, 1, 0, p),
                (1, 0, 0, 1, p),
                (0, 0, 1, 1, p),
                (1, 1, 1, 1, m),
            ],
            "{token}"
        );
    };
    check(round_channel(&exact, [&two, &two, &two], None), "serial");
    let team = layer_team(2);
    let _force = crate::stage::force_width(2);
    crate::rounding::cgc::ROUND_SECTIONS.with(|s| s.set(0));
    check(
        round_channel(&exact, [&two, &two, &two], Some(&mut team.exec(2))),
        "team",
    );
    assert!(crate::rounding::cgc::ROUND_SECTIONS.with(std::cell::Cell::get) > 0);
}

/// The exact F/R oracle (`docs/gauge_cartan.md` §8): each leg read from the
/// test-only rational [`ExactChannel`] in engine indices, summed as rational
/// prefactors in a naive nested loop. It never reads an integral coordinate,
/// a seed set or a norm table, and shares with production only the descent.
#[cfg(feature = "lie-generated")]
mod exact_fr {
    use super::*;
    use crate::exact::SignedSqrtRational;
    use malachite_q::Rational;

    /// `x` per `(m_a, m_b, μ)` of channel `ch` into `lc` at engine state
    /// `m_c`, whose pairs are those of its weight space.
    fn at(ch: &ExactChannel, lc: &Ladders, mc: usize) -> HashMap<(usize, usize, usize), Rational> {
        let mut out = HashMap::new();
        let pairs = &ch.spaces[lc.space[mc]].pairs;
        for (mu, phi) in ch.phi[mc].iter().enumerate() {
            for (&(pa, pb), x) in pairs.iter().zip(phi) {
                if !x.is_zero() {
                    out.insert((pa, pb, mu), x.to_rational());
                }
            }
        }
        out
    }

    fn norms(l: &Ladders) -> Vec<Rational> {
        l.norm.iter().map(|q| q.to_rational()).collect()
    }

    /// `sign(s)·s²/n`: the signed square of `s/√n`.
    fn signed_square(s: &Rational, n: &Rational) -> Rational {
        let sq = s * s / n;
        if *s < 0 {
            -sq
        } else {
            sq
        }
    }

    /// The signed squares of `F^{abc}_d[e, f]` in `[μ,ν,κ,λ]` order, after
    /// asserting that every engine slice `m_d` gives the same prefactor
    /// sums `Σ_ℚ(m_d) = Σ x_A x_B x_C x_D·n^a n^b n^c/n^d` (`n^e`, `n^f`
    /// cancel between the CGC pairs, so every term shares one radical).
    fn oracle_f(root: RootSystem, l: [&[i64]; 6]) -> ([usize; 4], Vec<Rational>) {
        let fam = GeneralFamily::new(root);
        let [a, b, c, d, e, f] = l;
        let (ca, la, lb, le) = fam.channel(a, b, e).unwrap();
        let (cb, _, lc, ld) = fam.channel(e, c, d).unwrap();
        let (cc, .., lf) = fam.channel(b, c, f).unwrap();
        let (cd, ..) = fam.channel(a, f, d).unwrap();
        let dims = [ca.mult, cb.mult, cc.mult, cd.mult];
        let [na, nb, nc, nd] = [&la, &lb, &lc, &ld].map(|m| norms(m.as_ref()));
        // A and C at every coupled state: (m_a, m_b, m_e, μ) and (m_b, m_c, m_f, κ).
        let full = |ch: &ExactChannel, l: &Ladders| {
            let mut out = Vec::new();
            for m in l.engine() {
                for (&(p, q, mu), x) in &at(ch, l, m) {
                    out.push((p, q, m, mu, x.clone()));
                }
            }
            out
        };
        let a_full = full(&ca, le.as_ref());
        type Legs = Vec<(usize, usize, Rational)>;
        let mut c_by: HashMap<(usize, usize), Legs> = HashMap::new();
        for (pb, pc, pf, kappa, x) in full(&cc, lf.as_ref()) {
            c_by.entry((pb, pc)).or_default().push((pf, kappa, x));
        }
        let len = dims.iter().product();
        let mut first: Option<Vec<Rational>> = None;
        for (md, nd_m) in nd.iter().enumerate() {
            let (bs, ds) = (at(&cb, &ld, md), at(&cd, &ld, md));
            let mut b_by: HashMap<usize, Vec<(usize, usize, &Rational)>> = HashMap::new();
            for ((pe, pc, nu), x) in &bs {
                b_by.entry(*pe).or_default().push((*pc, *nu, x));
            }
            let mut sums = vec![Rational::from(0); len];
            for (pa, pb, pe, mu, xa) in &a_full {
                for (pc, nu, xb) in b_by.get(pe).into_iter().flatten() {
                    for (pf, kappa, xc) in c_by.get(&(*pb, *pc)).into_iter().flatten() {
                        for lambda in 0..dims[3] {
                            let Some(xd) = ds.get(&(*pa, *pf, lambda)) else {
                                continue;
                            };
                            let i = ((mu * dims[1] + nu) * dims[2] + kappa) * dims[3] + lambda;
                            sums[i] += xa * *xb * xc * xd * &na[*pa] * &nb[*pb] * &nc[*pc] / nd_m;
                        }
                    }
                }
            }
            match &first {
                Some(f) => assert!(*f == sums, "slice {md} of {l:?}"),
                None => first = Some(sums),
            }
        }
        let sums = first.unwrap();
        let n = |ch: &ExactChannel, m: usize| ch.seed_norms[m].to_rational();
        let squares = (0..len)
            .map(|i| {
                let [mu, nu, kappa, lambda] = [
                    i / (dims[1] * dims[2] * dims[3]),
                    i / (dims[2] * dims[3]) % dims[1],
                    i / dims[3] % dims[2],
                    i % dims[3],
                ];
                let norm = n(&ca, mu) * n(&cb, nu) * n(&cc, kappa) * n(&cd, lambda);
                signed_square(&sums[i], &norm)
            })
            .collect();
        (dims, squares)
    }

    /// The signed squares of `R^{ab}_c`, row-major, after asserting that
    /// every engine slice `m_c` gives the same
    /// `T_ℚ(m_c) = Σ x_{ab}[m_a,m_b,μ]·x_{ba}[m_b,m_a,ν]·n^a n^b/n^c`.
    fn oracle_r(root: RootSystem, [a, b, c]: [&[i64]; 3]) -> Vec<Rational> {
        let fam = GeneralFamily::new(root);
        let (cab, la, lb, lc) = fam.channel(a, b, c).unwrap();
        let (cba, ..) = fam.channel(b, a, c).unwrap();
        let n = cab.mult;
        let [na, nb, nc] = [&la, &lb, &lc].map(|m| norms(m.as_ref()));
        let mut first: Option<Vec<Rational>> = None;
        for (mc, nc_m) in nc.iter().enumerate() {
            let (xs, ys) = (at(&cab, &lc, mc), at(&cba, &lc, mc));
            let mut sums = vec![Rational::from(0); n * n];
            for ((pa, pb, mu), x) in &xs {
                for nu in 0..n {
                    if let Some(y) = ys.get(&(*pb, *pa, nu)) {
                        sums[mu * n + nu] += x * y * &na[*pa] * &nb[*pb] / nc_m;
                    }
                }
            }
            match &first {
                Some(f) => assert!(*f == sums, "slice {mc}"),
                None => first = Some(sums),
            }
        }
        let sums = first.unwrap();
        (0..n * n)
            .map(|i| {
                let norm =
                    cab.seed_norms[i / n].to_rational() * cba.seed_norms[i % n].to_rational();
                signed_square(&sums[i], &norm)
            })
            .collect()
    }

    fn q(p: i64, d: u64) -> Rational {
        Rational::from_integers(p.into(), d.into())
    }

    /// Production equals the oracle exactly, and the public view has the
    /// bits of the oracle value rounded once.
    fn check_f(root: RootSystem, l: [&[i64]; 6]) -> Vec<Rational> {
        let (dims, want) = oracle_f(root, l);
        let fam = GeneralFamily::new(root);
        let labels = l.map(Label::new);
        let exact = fam.f_exact(labels).unwrap();
        assert_eq!(exact.dims(), dims);
        let view = fam.f_symbol(labels, None).unwrap();
        for (i, w) in want.iter().enumerate() {
            assert!(exact.entry(i).signed_square() == *w, "{l:?} entry {i}");
            let sign = if *w < 0 { -1 } else { i8::from(*w != 0) };
            let bits = SignedSqrtRational::from_radicand(sign, if *w < 0 { -w } else { w.clone() })
                .to_f64()
                .to_bits();
            assert_eq!(view.as_slice()[i].to_bits(), bits, "{l:?} entry {i}");
        }
        want
    }

    fn check_r(root: RootSystem, l: [&[i64]; 3]) -> Vec<Rational> {
        let want = oracle_r(root, l);
        let fam = GeneralFamily::new(root);
        let exact = fam.r_exact(l.map(Label::new)).unwrap();
        let view = fam.r_symbol(l.map(Label::new)).unwrap();
        for (i, w) in want.iter().enumerate() {
            assert!(exact.entry(i).signed_square() == *w, "{l:?} entry {i}");
            let sign = if *w < 0 { -1 } else { i8::from(*w != 0) };
            let bits = SignedSqrtRational::from_radicand(sign, if *w < 0 { -w } else { w.clone() })
                .to_f64()
                .to_bits();
            assert_eq!(view.as_slice()[i].to_bits(), bits, "{l:?} entry {i}");
        }
        want
    }

    /// SU(3) F against the oracle and hand values: `F^{3 3̄ 3}_3[1, 1] = 1/3`
    /// and `F^{888}_8[8, 8]` at `[0,0,0,0] = 6/7`, `[1,1,0,0] = −1/7` (signed
    /// squares `1/9`, `36/49`, `−1/49`). The oracle sums prefactors: summing
    /// the 17 terms' own signed squares at the highest slice of
    /// `F^{888}_8[0,0,0,0]` gives `1321/19208`, not `36/49`.
    #[test]
    fn su3_f_is_the_oracle() {
        let (t, tb, one, o) = (
            &[1i64, 0][..],
            &[0i64, 1][..],
            &[0i64, 0][..],
            &[1i64, 1][..],
        );
        let f = check_f(RootSystem::A(2), [t, tb, t, t, one, one]);
        assert_eq!(f, [q(1, 9)]);
        let f = check_f(RootSystem::A(2), [o; 6]);
        assert_eq!(f.len(), 16);
        assert_eq!(f[0], q(36, 49));
        // `[1,1,0,0]` is entry `((1·2 + 1)·2 + 0)·2 + 0 = 12`: `−1/7`.
        assert_eq!(f[12], q(-1, 49));
    }

    /// G2 and Sp(4) F, against the oracle only.
    #[test]
    fn g2_and_sp4_f_are_the_oracle() {
        check_f(RootSystem::G2, [&G7[..]; 6]);
        let (v, adj) = (&[1i64, 0][..], &[2i64, 0][..]);
        check_f(RootSystem::C(2), [v, v, v, v, adj, adj]);
    }

    /// F and R whose factors have different dimensions, against the oracle
    /// only: SU(3) `F^{10,8,3}_15[27, 15]`, and Sp(4) `R^{16,35}_20` and
    /// `R^{35,16}_20`, two asymmetric `2 × 2` blocks. The wider seed column is
    /// `(a,b,c)` in the first and `(b,a,c)` in the second, so each side leads
    /// the join once.
    #[test]
    fn unequal_dimensions_are_the_oracle() {
        let (ten, eight, three) = (&[3i64, 0][..], &[1i64, 1][..], &[1i64, 0][..]);
        let (fifteen, twenty_seven) = (&[2i64, 1][..], &[2i64, 2][..]);
        let f = [ten, eight, three, fifteen, twenty_seven, fifteen];
        assert_eq!(check_f(RootSystem::A(2), f).len(), 1);
        let (sixteen, thirty_five, twenty) = (&[1i64, 1][..], &[2i64, 1][..], &[3i64, 0][..]);
        for r in [
            [sixteen, thirty_five, twenty],
            [thirty_five, sixteen, twenty],
        ] {
            let want = check_r(RootSystem::C(2), r);
            assert!(want.len() == 4 && want[1] != want[2]);
        }
    }

    /// SU(3) R against the oracle and hand values: `R^{33}_{3̄} = −1` and
    /// `R^{88}_8 = [[−2/7, 3√5/7], [3√5/7, 2/7]]`.
    #[test]
    fn su3_r_is_the_oracle() {
        let (t, tb, o) = (&[1i64, 0][..], &[0i64, 1][..], &[1i64, 1][..]);
        assert_eq!(check_r(RootSystem::A(2), [t, t, tb]), [q(-1, 1)]);
        assert_eq!(
            check_r(RootSystem::A(2), [o, o, o]),
            [q(-4, 49), q(45, 49), q(45, 49), q(4, 49)]
        );
        check_r(RootSystem::G2, [&G7[..]; 3]);
    }

    /// One generation per distinct key of a cold request: a cold `R^{ab}_c`
    /// eliminates the seeds of `(a,b,c)` and `(b,a,c)` (one when `a = b`)
    /// and descends no channel; a cold `F` with six equal labels descends
    /// `(a,a,a)` once for its two full legs and eliminates its seeds once for
    /// its two seed legs. The labels (SU(3) `6`, `3̄`, `15`, `15'`; the Sp(4)
    /// adjoint for F) are used together by no other in-crate test and the cache lock is held, so no other thread
    /// generates or resets them and the counts are exact.
    fn generations(root: RootSystem, request: &dyn Fn(&GeneralFamily)) -> [usize; 2] {
        let _guard = crate::cache::TEST_CACHE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fam = GeneralFamily::new(root);
        crate::cache::reset();
        let before = BUILDS.with(std::cell::Cell::get);
        request(&fam);
        let after = BUILDS.with(std::cell::Cell::get);
        crate::cache::reset();
        [after[1] - before[1], after[2] - before[2]]
    }

    #[test]
    fn cold_r_with_distinct_labels_eliminates_twice() {
        let (six, tb, fifteen) = (&[2i64, 0][..], &[0i64, 1][..], &[2i64, 1][..]);
        let r = |fam: &GeneralFamily| {
            fam.r_exact([six, tb, fifteen].map(Label::new)).unwrap();
        };
        assert_eq!(generations(RootSystem::A(2), &r), [0, 2]);
    }

    #[test]
    fn cold_r_with_equal_labels_eliminates_once() {
        let (six, fifteen) = (&[2i64, 0][..], &[4i64, 0][..]);
        let r = |fam: &GeneralFamily| {
            fam.r_exact([six, six, fifteen].map(Label::new)).unwrap();
        };
        assert_eq!(generations(RootSystem::A(2), &r), [0, 1]);
    }

    #[test]
    fn cold_f_with_equal_labels_generates_each_key_once() {
        let adjoint = &[2i64, 0][..];
        let f = |fam: &GeneralFamily| {
            fam.f_exact([adjoint; 6].map(Label::new)).unwrap();
        };
        assert_eq!(generations(RootSystem::C(2), &f), [1, 1]);
    }
}
