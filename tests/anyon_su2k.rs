//! SU(2)_k values against independent oracles: hand-computed closed forms at
//! k = 1 and 2, the Verlinde formula, the AnyonWiki tables (gauge invariants)
//! and high-precision evaluations at the largest supported level. The
//! category identities themselves run in `category_conformance`.

use fusion_symbols::{
    anyon::{SU2k, SU2kError, SU2kIrrep},
    category::{
        f_unitarity_residual, hexagon_residual, pentagon_residual, EnumerationError, FusionCategory,
    },
    lie::HalfInt,
};
use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

fn spin(cat: &SU2k, twice: u32) -> SU2kIrrep {
    cat.irrep_spin(HalfInt::from_doubled(twice)).unwrap()
}

fn f(cat: &SU2k, labels: [u32; 6]) -> Complex64 {
    let [a, b, c, d, e, f] = labels.map(|x| spin(cat, x));
    cat.f_symbol(&a, &b, &c, &d, &e, &f).unwrap()
}

fn r(cat: &SU2k, [a, b, c]: [u32; 3]) -> Complex64 {
    cat.r_symbol(&spin(cat, a), &spin(cat, b), &spin(cat, c))
        .unwrap()
}

fn close(lhs: Complex64, rhs: Complex64) {
    assert!((lhs - rhs).norm() <= 1e-15, "{lhs} != {rhs}");
}

fn polar(turns_of_pi: f64) -> Complex64 {
    Complex64::from_polar(1.0, PI * turns_of_pi)
}

/// SU(2)_1 is the semion: `d = 1`, `θ = i`, `κ = −1`, `F = −1`, `R = i`.
#[test]
fn level_one_is_the_semion() {
    let cat = SU2k::new(1).unwrap();
    let s = spin(&cat, 1);
    assert_eq!(cat.dim(&s), 1.0);
    assert_eq!(cat.twist(&s).unwrap(), Complex64::new(0.0, 1.0));
    assert_eq!(cat.frobenius_schur_indicator(&s), Complex64::new(-1.0, 0.0));
    let outcomes: Vec<_> = cat.fusion(&s, &s).unwrap().collect();
    assert_eq!(outcomes, [(cat.unit(), 1)]);
    assert_eq!(f(&cat, [1, 1, 1, 1, 0, 0]), Complex64::new(-1.0, 0.0));
    assert_eq!(r(&cat, [1, 1, 0]), Complex64::new(0.0, 1.0));
}

/// SU(2)_2 by hand: `[2] = √2`, `h_{½} = 3/16`, `h_1 = 1/2`, and the q-6j at
/// `q = e^{iπ/2}`.
#[test]
fn level_two_by_hand() {
    let cat = SU2k::new(2).unwrap();
    let (half, one) = (spin(&cat, 1), spin(&cat, 2));
    assert!((cat.dim(&half) - 2f64.sqrt()).abs() <= 1e-15);
    assert_eq!(cat.dim(&one), 1.0);
    close(cat.twist(&half).unwrap(), polar(3.0 / 8.0));
    assert_eq!(cat.twist(&one).unwrap(), Complex64::new(-1.0, 0.0));
    // 1 ⊗ 1 = 0 only: spins 1 and 2 are truncated away.
    let outcomes: Vec<_> = cat.fusion(&one, &one).unwrap().collect();
    assert_eq!(outcomes, [(cat.unit(), 1)]);
    // F^{½½½}_½ = (1/√2) [[−1, 1], [1, 1]] over e, f ∈ {0, 1}.
    for (e, f_, value) in [(0, 0, -1.0), (0, 2, 1.0), (2, 0, 1.0), (2, 2, 1.0)] {
        close(
            f(&cat, [1, 1, 1, 1, e, f_]),
            Complex64::new(value * FRAC_1_SQRT_2, 0.0),
        );
    }
    close(r(&cat, [1, 1, 0]), polar(5.0 / 8.0));
    close(r(&cat, [1, 1, 2]), polar(1.0 / 8.0));
    assert_eq!(r(&cat, [1, 2, 1]), Complex64::new(0.0, 1.0));
    assert_eq!(r(&cat, [2, 2, 0]), Complex64::new(-1.0, 0.0));
}

/// N from the Verlinde formula with the closed-form modular S matrix
/// `S_ab = √(2/(k+2)) sin((a+1)(b+1)π/(k+2))`.
#[test]
fn fusion_rules_follow_the_verlinde_formula() {
    for k in 1..=10 {
        let cat = SU2k::new(k).unwrap();
        let s = |a: u32, b: u32| {
            (2.0 / f64::from(k + 2)).sqrt()
                * (f64::from((a + 1) * (b + 1)) * PI / f64::from(k + 2)).sin()
        };
        for [a, b, c] in labels3(k) {
            let verlinde: f64 = (0..=k).map(|x| s(a, x) * s(b, x) * s(c, x) / s(0, x)).sum();
            let n = cat.nsymbol(&spin(&cat, a), &spin(&cat, b), &spin(&cat, c));
            assert_eq!(f64::from(n.unwrap()), verlinde.round(), "{k} {a} {b} {c}");
            assert!((verlinde - verlinde.round()).abs() < 1e-10);
        }
    }
}

fn labels3(k: u32) -> impl Iterator<Item = [u32; 3]> {
    (0..(k + 1).pow(3)).map(move |i| [i / (k + 1).pow(2), i / (k + 1) % (k + 1), i % (k + 1)])
}

/// The error contract at the largest level: F is orthogonal to `1e-14`,
/// agrees with 256-bit evaluations of the Kirillov–Reshetikhin formula (Julia
/// `BigFloat`) to `1e-14`, and pentagon and hexagon residuals stay below
/// `1e-13`.
#[test]
fn level_thirty_meets_the_accuracy_contract() {
    let cat = SU2k::new(30).unwrap();
    for (labels, exact) in [
        ([9, 25, 23, 9, 22, 12], -0.622_433_604_174_646_6),
        ([15, 15, 15, 15, 14, 16], 0.236_915_000_226_940_6),
        // κ/d with d = [30] = 2 cos(π/32).
        ([29, 29, 29, 29, 0, 0], -1.0 / (2.0 * (PI / 32.0).cos())),
    ] {
        assert!((f(&cat, labels).re - exact).abs() <= 1e-14, "{labels:?}");
    }
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(30);
    let corners = [[30, 30, 30, 30], [29, 30, 29, 30], [15, 16, 15, 16]];
    let sampled = (0..300).map(|_| std::array::from_fn(|_| rng.random_range(0..=30)));
    for quad in corners.into_iter().chain(sampled) {
        let [a, b, c, d] = quad.map(|x| spin(&cat, x));
        let residual = f_unitarity_residual(&cat, &a, &b, &c, &d).unwrap();
        assert!(residual <= 1e-14, "{quad:?}: {residual}");
    }
    for _ in 0..40 {
        let [a, b, c, d] = std::array::from_fn(|_| spin(&cat, rng.random_range(0..=30)));
        let residual = pentagon_residual(&cat, &a, &b, &c, &d).unwrap();
        assert!(
            residual <= 1e-13,
            "pentagon {a:?} {b:?} {c:?} {d:?}: {residual}"
        );
        let residual = hexagon_residual(&cat, &a, &b, &c).unwrap();
        assert!(residual <= 1e-13, "hexagon {a:?} {b:?} {c:?}: {residual}");
    }
}

#[test]
fn levels_and_spins_out_of_range_are_errors() {
    for level in [0, 31] {
        assert!(matches!(
            SU2k::new(level),
            Err(SU2kError::LevelOutOfRange { level: l }) if l == level
        ));
    }
    let cat = SU2k::new(3).unwrap();
    assert!(matches!(
        cat.irrep_spin(HalfInt::new(2, 1).unwrap()),
        Err(SU2kError::SpinAboveLevel { level: 3, .. })
    ));
    assert_eq!(
        SU2kError::SpinAboveLevel {
            spin: HalfInt::new(2, 1).unwrap(),
            level: 3
        }
        .to_string(),
        "spin 2 exceeds k/2 for SU(2)_3"
    );
}

/// Index `2j`, `k + 1` objects, and objects of another level are foreign.
#[test]
fn enumeration_and_membership() {
    let cat = SU2k::new(4).unwrap();
    assert_eq!(cat.object_count().unwrap(), Some(5));
    for i in 0..5 {
        let a = cat.object_at(i).unwrap();
        assert_eq!((a.spin().doubled(), a.level()), (i as u32, 4));
        assert_eq!(cat.object_index(&a).unwrap(), i);
    }
    assert_eq!(cat.object_at(5), Err(EnumerationError::OutOfRange));
    let other = SU2k::new(5).unwrap();
    assert!(!cat.contains(&spin(&other, 1)));
    assert!(!cat.contains(&spin(&other, 5)));
}

#[test]
#[should_panic(expected = "foreign SU(2)_k object")]
fn foreign_objects_panic() {
    let other = SU2k::new(5).unwrap();
    SU2k::new(4).unwrap().dim(&spin(&other, 1));
}

mod anyonwiki {
    //! The AnyonWiki SU(2)_k entries (database commit `badbfe2`), identified
    //! by fusion rules, dimensions, twists, S matrix and Frobenius–Schur
    //! indicators, are the same categories in another gauge and object order.
    //! Both gauges are unitary, so `|F|`, `R^{aa}_c` and the monodromy
    //! `R^{ab}_c R^{ba}_c` are gauge invariant and must agree too.
    use super::*;
    use fusion_symbols::table::{TableCategory, TableObject};

    const TOL: f64 = 1e-12;

    fn compare(k: u32, uuid: &str) {
        let ours = SU2k::new(k).unwrap();
        let table = TableCategory::by_uuid(uuid).unwrap();
        let rank = k as usize + 1;
        assert_eq!(table.object_count().unwrap(), Some(rank as u64));
        let t = |i: usize| table.object_at(i as u64).unwrap();
        let o = |a: usize| spin(&ours, a as u32);
        // Candidates: the unit is fixed, the rest must share d and θ.
        let candidates: Vec<Vec<usize>> = (0..rank)
            .map(|a| {
                (0..rank)
                    .filter(|&i| (a == 0) == (i == 0))
                    .filter(|&i| (table.dim(&t(i)) - ours.dim(&o(a))).abs() < TOL)
                    .filter(|&i| {
                        (table.twist(&t(i)).unwrap() - ours.twist(&o(a)).unwrap()).norm() < TOL
                    })
                    .collect()
            })
            .collect();
        let mut matched = 0;
        for perm in permutations(&candidates) {
            let p = |a: usize| t(perm[a]);
            let n_agrees = all_labels(rank).all(|[a, b, c]| {
                table.nsymbol(&p(a), &p(b), &p(c)).unwrap()
                    == ours.nsymbol(&o(a), &o(b), &o(c)).unwrap()
            });
            if n_agrees && invariants_agree(&ours, &table, rank, &p) {
                matched += 1;
            }
        }
        assert!(matched >= 1, "SU(2)_{k} vs {uuid}");
    }

    fn invariants_agree(
        ours: &SU2k,
        table: &TableCategory,
        rank: usize,
        p: &dyn Fn(usize) -> TableObject,
    ) -> bool {
        let o = |a: usize| spin(ours, a as u32);
        let s = |dims: &dyn Fn(usize) -> f64,
                 twist: &dyn Fn(usize) -> Complex64,
                 n: &dyn Fn(usize, usize, usize) -> u32,
                 a: usize,
                 b: usize| {
            let total: f64 = (0..rank).map(|c| dims(c) * dims(c)).sum();
            (0..rank)
                .map(|c| {
                    Complex64::new(f64::from(n(a, b, c)) * dims(c), 0.0) * twist(c)
                        / (twist(a) * twist(b))
                })
                .sum::<Complex64>()
                / total.sqrt()
        };
        let s_ours = |a, b| {
            s(
                &|c| ours.dim(&o(c)),
                &|c| ours.twist(&o(c)).unwrap(),
                &|a, b, c| ours.nsymbol(&ours.dual(&o(a)), &o(b), &o(c)).unwrap(),
                a,
                b,
            )
        };
        let s_table = |a, b| {
            s(
                &|c| table.dim(&p(c)),
                &|c| table.twist(&p(c)).unwrap(),
                &|a, b, c| table.nsymbol(&table.dual(&p(a)), &p(b), &p(c)).unwrap(),
                a,
                b,
            )
        };
        let fs = (0..rank).all(|a| {
            (ours.frobenius_schur_indicator(&o(a)) - table.frobenius_schur_indicator(&p(a))).norm()
                < TOL
        });
        let smatrix = all_labels(rank).all(|[a, b]| (s_ours(a, b) - s_table(a, b)).norm() < TOL);
        let f_abs = all_labels(rank).all(|[a, b, c, d, e, f]| {
            let x = ours
                .f_symbol(&o(a), &o(b), &o(c), &o(d), &o(e), &o(f))
                .unwrap();
            let y = table
                .f_symbol(&p(a), &p(b), &p(c), &p(d), &p(e), &p(f))
                .unwrap();
            (x.norm() - y.norm()).abs() < TOL
        });
        let braiding = all_labels(rank).all(|[a, b, c]| {
            let ro = |x, y| ours.r_symbol(&o(x), &o(y), &o(c)).unwrap();
            let rt = |x, y| table.r_symbol(&p(x), &p(y), &p(c)).unwrap();
            (ro(a, b) * ro(b, a) - rt(a, b) * rt(b, a)).norm() < TOL
                && (ro(a, a) - rt(a, a)).norm() < TOL
        });
        fs && smatrix && f_abs && braiding
    }

    fn all_labels<const N: usize>(rank: usize) -> impl Iterator<Item = [usize; N]> {
        (0..rank.pow(N as u32))
            .map(move |flat| std::array::from_fn(|i| flat / rank.pow((N - 1 - i) as u32) % rank))
    }

    /// Every bijection choosing one candidate per position.
    fn permutations(candidates: &[Vec<usize>]) -> Vec<Vec<usize>> {
        candidates.iter().fold(vec![Vec::new()], |acc, options| {
            acc.into_iter()
                .flat_map(|prefix| {
                    options
                        .iter()
                        .filter(|i| !prefix.contains(i))
                        .map(|&i| [prefix.as_slice(), &[i]].concat())
                        .collect::<Vec<_>>()
                })
                .collect()
        })
    }

    #[test]
    fn levels_one_to_three_match_anyonwiki() {
        compare(1, "37fa4d16-97c6-11f1-9c13-c70bad3f9e94");
        compare(2, "37fa4e7e-97c6-11f1-9ae0-3f68119fb6bc");
        compare(3, "37fa4f78-97c6-11f1-90cf-c3d624fdb861");
    }

    #[cfg(feature = "anyonwiki-unitary")]
    #[test]
    fn levels_four_to_six_match_anyonwiki() {
        compare(4, "37fa51f8-97c6-11f1-a365-77b3549185f1");
        compare(5, "37fa5630-97c6-11f1-9fdc-2d79b2fe5c7f");
        compare(6, "37fa5bda-97c6-11f1-aea4-0d774d1e4aa1");
    }
}
