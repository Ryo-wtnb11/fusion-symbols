//! Runnable contract examples behind the claims of `README.md` and
//! `docs/user-guide/*.md`. The documents' own Rust blocks are compiled as
//! doctests from their source (`src/lib.rs`).
#![cfg(feature = "lie-generated")]

mod common;

#[test]
fn contract_fusion_su3_octet_multiplicity() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let eight = cat.irrep(&[1, 1]).unwrap(); // SU(3) adjoint
    assert_eq!(eight.dim_exact(), 8u32);
    assert_eq!(
        cat.fusion(&eight, &eight)
            .unwrap()
            .collect::<std::collections::BTreeMap<_, _>>()[&eight],
        2
    );
}

#[test]
fn contract_symbols_sp4_unit_f() {
    use fusion_symbols::{
        category::{FusionCategory, SymbolBlock},
        lie::{GroupId, LieGroup},
    };

    let cat = LieGroup::new(GroupId::sp(4).unwrap()).unwrap(); // Sp(4)
    let triv = cat.unit();
    let five = cat.irrep(&[0, 1]).unwrap(); // the 5
    let ten = cat.irrep(&[2, 0]).unwrap(); // the adjoint 10

    let block = cat
        .f_symbol(&triv, &five, &five, &ten, &five, &ten)
        .unwrap();
    assert_eq!(block.dims(), [1, 1, 1, 1]);
    assert!((block.get([0, 0, 0, 0]) - 1.0).abs() < 1e-9);
}

#[test]
fn contract_labels_spin7_spinor() {
    use fusion_symbols::lie::{GroupId, LieGroup};

    let spin7 = GroupId::spin(7).unwrap();
    let s = LieGroup::new(spin7).unwrap().irrep(&[0, 0, 1]).unwrap();
    assert_eq!(s.dim_exact(), 8u32);

    // The same label is not a representation of SO(7).
    assert_eq!(
        LieGroup::new(GroupId::so(7).unwrap())
            .unwrap()
            .irrep(&[0, 0, 1]),
        Err(fusion_symbols::lie::LieError::NotAdmissible)
    );
}

#[test]
fn contract_cgc_1() {
    use fusion_symbols::{
        category::{CgcBlock, FusionCategory, GroupRepresentations},
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let three = cat.irrep(&[1, 0]).unwrap();
    let anti = cat.dual(&three);
    let eight = cat.irrep(&[1, 1]).unwrap();

    let c = cat.cgc(&three, &anti, &eight).unwrap();
    assert_eq!(c.dims(), [3, 3, 8, 1]); // [dim(s1), dim(s2), dim(s3), N^{s3}_{s1 s2}]
    assert_eq!(c.dims()[3], 1);
    assert!((c.get([0, 0, 0, 0]) - 1.0).abs() < 1e-12);
}

#[test]
fn contract_cgc_2() {
    use fusion_symbols::{
        category::{CgcBlock, GroupRepresentations},
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let eight = cat.irrep(&[1, 1]).unwrap();
    let c = cat.cgc(&eight, &eight, &eight).unwrap();
    assert_eq!(c.dims()[3], 2); // the 8 occurs twice in 8 ⊗ 8
    assert_eq!(c.dims(), [8, 8, 8, 2]);
    assert!(c.get([0, 2, 0, 1]) < 0.0);
}

#[test]
fn contract_cgc_3() {
    use fusion_symbols::{
        category::{CgcBlock, GroupRepresentations},
        lie::{GroupId, LieGroup},
    };

    let cat = LieGroup::new(GroupId::so(5).unwrap()).unwrap(); // SO(5) / Spin(5)
    let v = cat.irrep(&[1, 0]).unwrap(); // the 5
    let adj = cat.irrep(&[0, 2]).unwrap(); // the 10

    let c = cat.cgc(&v, &v, &adj).unwrap();
    assert_eq!(c.dims()[3], 1);
    assert_eq!((c.dims()[0] * c.dims()[1], c.dims()[2]), (25, 10)); // (dim(s1)·dim(s2), dim(s3))
}

#[test]
fn contract_fusion_1() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, HalfInt, LieGroup},
    };
    let group = LieGroup::new(GroupId::su(2).unwrap()).unwrap();
    let half = group.irrep_spin(HalfInt::new(1, 2).unwrap()).unwrap();
    let channels: Vec<i64> = group
        .fusion(&half, &half)
        .unwrap()
        .map(|(s, _)| s.dynkin().next().unwrap())
        .collect();
    assert_eq!(channels, vec![0, 2]);
}

#[test]
fn contract_fusion_2() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let three = cat.irrep(&[1, 0]).unwrap();
    let anti = cat.dual(&three);
    let out = cat
        .fusion(&three, &anti)
        .unwrap()
        .collect::<std::collections::BTreeMap<_, _>>();

    // 3 ⊗ 3-bar = 1 ⊕ 8, each once.
    assert_eq!(out.len(), 2);
    assert_eq!(out[&cat.unit()], 1);
    assert_eq!(out[&cat.irrep(&[1, 1]).unwrap()], 1);
}

#[test]
fn contract_fusion_3() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let eight = cat.irrep(&[1, 1]).unwrap(); // SU(3) adjoint
    let out = cat
        .fusion(&eight, &eight)
        .unwrap()
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(out[&eight], 2); // the 8 appears twice in 8 ⊗ 8
}

#[test]
fn contract_fusion_4() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };

    // SO(5) = B_2: 5 ⊗ 5 = 1 ⊕ 10 ⊕ 14.
    let cat = LieGroup::new(GroupId::so(5).unwrap()).unwrap();
    let v = cat.irrep(&[1, 0]).unwrap();
    let out = cat
        .fusion(&v, &v)
        .map(|it| it.collect::<std::collections::BTreeMap<_, _>>())
        .unwrap();
    assert_eq!(out.len(), 3);
    for (irrep, mult) in &out {
        assert_eq!(*mult, 1);
        let _ = irrep.dim_exact();
    }
}

#[test]
fn contract_fusion_5() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{CU1Irrep, HalfInt, CU1},
    };

    let a = CU1Irrep::new(HalfInt::new(1, 2).unwrap(), 2).unwrap();
    let channels: Vec<_> = CU1.fusion(&a, &a).unwrap().collect();
    assert_eq!(
        channels,
        vec![
            (CU1.unit(), 1),
            (CU1Irrep::new(HalfInt::from_doubled(0), 1).unwrap(), 1),
            (CU1Irrep::new(HalfInt::new(2, 2).unwrap(), 2).unwrap(), 1)
        ]
    );
}

#[test]
fn contract_labels_su3_fundamental() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let fund = cat.irrep(&[1, 0]).unwrap(); // the 3 of SU(3)
    assert_eq!(fund.dim_exact(), 3u32);
    assert!(cat.dual(&fund).dynkin().eq([0, 1])); // the 3-bar
}

#[test]
fn contract_fusion_su2_spin_one() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, HalfInt, LieGroup},
    };
    let group = LieGroup::new(GroupId::su(2).unwrap()).unwrap();
    let one = group.irrep_spin(HalfInt::new(1, 1).unwrap()).unwrap();
    let channels: Vec<i64> = group
        .fusion(&one, &one)
        .unwrap()
        .map(|(s, _)| s.dynkin().next().unwrap())
        .collect();
    assert_eq!(channels, vec![0, 2, 4]);
}

#[test]
fn contract_fusion_su3_octet_decomposition() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let eight = cat.irrep(&[1, 1]).unwrap(); // SU(3) adjoint
    let decomposition = cat
        .fusion(&eight, &eight)
        .unwrap()
        .collect::<std::collections::BTreeMap<_, _>>();
    // 8 ⊗ 8 = 1 ⊕ 8 ⊕ 8 ⊕ 10 ⊕ 10-bar ⊕ 27 — note the 8 appears twice.
    assert_eq!(decomposition[&eight], 2);
}

#[test]
fn contract_fusion_so5_vector_squared() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };

    // SO(5) = B_2: 5 ⊗ 5 = 1 ⊕ 10 ⊕ 14.
    let cat = LieGroup::new(GroupId::so(5).unwrap()).unwrap();
    let v = cat.irrep(&[1, 0]).unwrap();
    let out = cat
        .fusion(&v, &v)
        .map(|it| it.collect::<std::collections::BTreeMap<_, _>>())
        .unwrap();
    let mut dims: Vec<String> = out.keys().map(|s| s.dim_exact().to_string()).collect();
    dims.sort();
    assert_eq!(dims, vec!["1", "10", "14"]);
}

#[test]
fn contract_labels_spin5_spinor() {
    use fusion_symbols::lie::{GroupId, LieGroup};

    let spin5 = GroupId::spin(5).unwrap();
    let s = LieGroup::new(spin5).unwrap().irrep(&[0, 1]).unwrap();
    assert_eq!(s.dim_exact(), 4u32); // the Spin(5) Dirac spinor

    // The same label is not a representation of SO(5).
    let so5 = GroupId::so(5).unwrap();
    assert_eq!(
        LieGroup::new(so5).unwrap().irrep(&[0, 1]),
        Err(fusion_symbols::lie::LieError::NotAdmissible)
    );
}

#[test]
fn contract_fusion_sp4_defining_squared() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };

    // Sp(4) = C_2. The defining 4, and 4 ⊗ 4 = 1 ⊕ 5 ⊕ 10.
    let cat = LieGroup::new(GroupId::sp(4).unwrap()).unwrap();
    let four = cat.irrep(&[1, 0]).unwrap();
    assert_eq!(four.dim_exact(), 4u32);
    let out = cat
        .fusion(&four, &four)
        .map(|it| it.collect::<std::collections::BTreeMap<_, _>>())
        .unwrap();
    let mut dims: Vec<String> = out.keys().map(|s| s.dim_exact().to_string()).collect();
    dims.sort();
    assert_eq!(dims, vec!["1", "10", "5"]); // string sort
}

#[test]
fn contract_labels_psu3_admission() {
    use fusion_symbols::lie::{GroupId, LieGroup};
    let psu3 = GroupId::su_quotient(3, 3).unwrap(); // SU(3)/Z₃

    // The adjoint 8 has zero triality, so it is a genuine PSU(3) representation.
    assert!(LieGroup::new(psu3.clone()).unwrap().irrep(&[1, 1]).is_ok());

    // The fundamental 3 has triality 1: PSU(3) has no such representation.
    assert_eq!(
        LieGroup::new(psu3.clone()).unwrap().irrep(&[1, 0]),
        Err(fusion_symbols::lie::LieError::NotAdmissible)
    );
}

#[test]
fn contract_symbols_1() {
    use fusion_symbols::category::{FusionCategory, SymbolBlock};
    use fusion_symbols::finite::{ZNIrrep, ZN};

    let category = ZN::new(3).unwrap();
    let one = ZNIrrep::new(1, 3).unwrap();
    let two = ZNIrrep::new(2, 3).unwrap();
    assert_eq!(category.fusion(&one, &one).unwrap().next(), Some((two, 1)));
    assert_eq!(category.r_symbol(&one, &one, &two), Ok(1.0));
    let zero = category
        .f_symbol(&one, &one, &one, &one, &one, &one)
        .unwrap();
    assert_eq!(zero, 0.0); // an inadmissible vertex is a value
    assert_eq!(<f64 as SymbolBlock<4>>::dims(&zero), [1; 4]);
}

#[test]
fn contract_symbols_2() {
    use fusion_symbols::{
        category::{FusionCategory, SymbolBlock},
        lie::{GroupId, HalfInt, LieGroup},
    };
    let group = LieGroup::new(GroupId::su(2).unwrap()).unwrap();
    let half = group.irrep_spin(HalfInt::new(1, 2).unwrap()).unwrap();
    let unit = group.unit();
    let f = group
        .f_symbol(&half, &half, &half, &half, &unit, &unit)
        .unwrap();
    assert_eq!(f.get([0, 0, 0, 0]), -0.5);
    let r = group.r_symbol(&half, &half, &unit).unwrap();
    assert_eq!(r.get([0, 0]), -1.0);
}

#[test]
fn contract_symbols_3() {
    use fusion_symbols::{
        category::{FusionCategory, SymbolBlock},
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let three = cat.irrep(&[1, 0]).unwrap();
    let anti = cat.dual(&three);
    let eight = cat.irrep(&[1, 1]).unwrap();

    // F^{3 3bar 3}_{3}[8, 8]
    let block = cat
        .f_symbol(&three, &anti, &three, &three, &eight, &eight)
        .unwrap();
    assert_eq!(block.dims(), [1, 1, 1, 1]);
    assert!((block.get([0, 0, 0, 0]) - 1.0 / 3.0).abs() < 1e-12);

    // R^{3 3bar}_{8}
    let r = cat.r_symbol(&three, &anti, &eight).unwrap();
    assert_eq!(r.dims()[0], 1);
    assert!((r.get([0, 0]).abs() - 1.0).abs() < 1e-12);
}

#[test]
fn contract_symbols_5() {
    use fusion_symbols::{
        category::{CgcBlock, FusionCategory, GroupRepresentations, SymbolBlock},
        lie::{GroupId, LieGroup, LieIrrep},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let eight = cat.irrep(&[1, 1]).unwrap();
    let dim = 8usize;

    // N^8_88 = 2, so every multiplicity axis below has length 2.
    assert_eq!(
        cat.fusion(&eight, &eight)
            .unwrap()
            .collect::<std::collections::BTreeMap<_, _>>()[&eight],
        2
    );

    // Materialize a CGC into (row-major buffer, dims), indexed [m1][m2][m3][mu].
    let dense = |s1: &LieIrrep, s2: &LieIrrep, s3: &LieIrrep| {
        let t = cat.cgc(s1, s2, s3).unwrap();
        (t.to_dense(), t.dims())
    };
    let at = |t: &(Vec<f64>, [usize; 4]), i: usize, j: usize, k: usize, l: usize| {
        t.0[((i * t.1[1] + j) * t.1[2] + k) * t.1[3] + l]
    };

    // Left tree, e = 8: C^{ab->e} carries mu, C^{ec->d} carries nu (both [8, 8, 8, 2]).
    let left = dense(&eight, &eight, &eight);

    // Right tree: for every channel f of 8 x 8, the F block F^{888}_8[e=8, f]
    // (shape [2, 2, N^f_88, N^8_8f]) and the two CGC carrying kappa and lambda.
    let right: Vec<_> = cat
        .fusion(&eight, &eight)
        .unwrap()
        .collect::<std::collections::BTreeMap<_, _>>()
        .keys()
        .map(|f| {
            (
                cat.f_symbol(&eight, &eight, &eight, &eight, &eight, f)
                    .unwrap(),
                dense(&eight, &eight, f), // C^{bc->f}[mb, mc, mf, kappa]
                dense(&eight, f, &eight), // C^{af->d}[ma, mf, md, lambda]
            )
        })
        .collect();

    // The F-move, one magnetic assignment at a time:
    //   sum_me C^{ab->e}_mu C^{ec->d}_nu
    //     = sum_f sum_{kappa, lambda} F[mu, nu, kappa, lambda] sum_mf C^{bc->f}_kappa C^{af->d}_lambda
    let mut worst = 0.0f64;
    for ma in 0..dim {
        for mb in 0..dim {
            for mc in 0..dim {
                for md in 0..dim {
                    for mu in 0..2 {
                        for nu in 0..2 {
                            let mut lhs = 0.0;
                            for me in 0..dim {
                                lhs += at(&left, ma, mb, me, mu) * at(&left, me, mc, md, nu);
                            }
                            let mut rhs = 0.0;
                            for (fblock, c_bcf, c_afd) in &right {
                                let [_, _, n_kappa, n_lambda] = fblock.dims();
                                let dim_f = c_bcf.1[2];
                                for kappa in 0..n_kappa {
                                    for lambda in 0..n_lambda {
                                        let mut pair = 0.0;
                                        for mf in 0..dim_f {
                                            pair += at(c_bcf, mb, mc, mf, kappa)
                                                * at(c_afd, ma, mf, md, lambda);
                                        }
                                        rhs += fblock.get([mu, nu, kappa, lambda]) * pair;
                                    }
                                }
                            }
                            worst = worst.max((lhs - rhs).abs());
                        }
                    }
                }
            }
        }
    }
    assert!(worst < 1e-9, "F-move residual {worst}");
}

#[test]
fn contract_symbols_6() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let three = cat.irrep(&[1, 0]).unwrap();
    let anti = cat.dual(&three);
    assert!(
        fusion_symbols::category::f_unitarity_residual(&cat, &three, &anti, &three, &three)
            .unwrap()
            < 1e-10
    );
    assert!(
        fusion_symbols::category::pentagon_residual(&cat, &three, &anti, &three, &anti).unwrap()
            < 1e-10
    );
    assert!(
        fusion_symbols::category::hexagon_residual(&cat, &three, &anti, &three).unwrap() < 1e-10
    );
}

#[test]
fn contract_tables_fibonacci_object() {
    use fusion_symbols::{category::FusionCategory, table::TableCategory};

    let fib = TableCategory::fibonacci();
    let tau = fib.object_at(1).unwrap();
    assert_eq!(fib.object_index(&tau), Ok(1));
    assert_eq!(fib.fusion(&tau, &tau).unwrap().count(), 2);
}

#[test]
fn contract_labels_su2_spin() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, HalfInt, LieGroup},
    };
    let group = LieGroup::new(GroupId::su(2).unwrap()).unwrap();
    let s = group.irrep_spin(HalfInt::new(3, 2).unwrap()).unwrap();
    assert!(s.dynkin().eq([3]));
    assert_eq!(s.dim_exact(), 4);
    assert_eq!(group.dual(&s), s);
    assert_eq!(group.frobenius_schur_phase(&s).unwrap(), -1.0);
}

#[test]
fn contract_labels_su3_irreps() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };
    let cat = LieGroup::new(GroupId::su(3).unwrap()).unwrap();

    let three = cat.irrep(&[1, 0]).unwrap(); // SU(3) fundamental
    let eight = cat.irrep(&[1, 1]).unwrap(); // SU(3) adjoint
    let singlet = cat.unit();
    assert_eq!(singlet.dim_exact(), 1);

    assert_eq!(three.dim_exact(), 3u32);
    assert_eq!(eight.dim_exact(), 8u32);
    assert!(cat.dual(&three).dynkin().eq([0, 1])); // 3-bar
    assert_eq!(cat.dual(&eight), eight); // the adjoint is self-dual
}

#[test]
fn contract_labels_so5_vector() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };

    // SO(5) = B_2. Dynkin [1, 0] is the 5-dimensional vector representation.
    let cat = LieGroup::new(GroupId::so(5).unwrap()).unwrap();
    let v = cat.irrep(&[1, 0]).unwrap();
    assert_eq!(v.dim_exact(), 5u32);
    assert_eq!(cat.dual(&v), v);
    assert_eq!(cat.frobenius_schur_indicator(&v), 1.0); // real (orthogonal) self-duality
}

#[test]
fn contract_labels_sp4_reality() {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };

    // Sp(4) = C_2. Its defining 4 is pseudo-real; the 5 is real.
    let cat = LieGroup::new(GroupId::sp(4).unwrap()).unwrap();
    let four = cat.irrep(&[1, 0]).unwrap();
    let five = cat.irrep(&[0, 1]).unwrap();
    assert_eq!(four.dim_exact(), 4u32);
    assert_eq!(cat.frobenius_schur_indicator(&four), -1.0);
    assert_eq!(five.dim_exact(), 5u32);
    assert_eq!(cat.frobenius_schur_indicator(&five), 1.0);
}

// Contract examples beyond the labels blocks: the table of common irreps in
// `docs/user-guide/labels.md`, whose dimensions were checked independently
// with the Weyl formula, and the U(N) charge rule `q ≡ Σ i·aᵢ (mod N)`.

#[test]
fn contract_labels_common_irrep_dimensions() -> Result<(), Box<dyn std::error::Error>> {
    use fusion_symbols::{
        category::FusionCategory,
        lie::{GroupId, LieGroup},
    };

    let cases: [(GroupId, &[i64], u32); 28] = [
        (GroupId::su(2)?, &[5], 6),
        (GroupId::su(2)?, &[2], 3),    // adjoint
        (GroupId::so(3)?, &[2], 3),    // vector, doubled spin
        (GroupId::so(4)?, &[1, 1], 4), // vector, two A₁ labels
        (GroupId::su(3)?, &[1, 0], 3),
        (GroupId::su(3)?, &[0, 1], 3),
        (GroupId::su(3)?, &[1, 1], 8),
        (GroupId::su(3)?, &[2, 0], 6),
        (GroupId::su(3)?, &[3, 0], 10),
        (GroupId::su(5)?, &[1, 0, 0, 0], 5),
        (GroupId::su(5)?, &[1, 0, 0, 1], 24),
        (GroupId::so(7)?, &[1, 0, 0], 7),
        (GroupId::spin(7)?, &[0, 0, 1], 8),
        (GroupId::so(10)?, &[1, 0, 0, 0, 0], 10),
        (GroupId::spin(10)?, &[0, 0, 0, 1, 0], 16),
        (GroupId::spin(10)?, &[0, 0, 0, 0, 1], 16),
        (GroupId::sp(6)?, &[1, 0, 0], 6),
        (GroupId::g2(), &[1, 0], 7),
        (GroupId::g2(), &[0, 1], 14),
        (GroupId::f4(), &[0, 0, 0, 1], 26),
        (GroupId::f4(), &[1, 0, 0, 0], 52),
        (GroupId::e6(), &[1, 0, 0, 0, 0, 0], 27),
        (GroupId::e6(), &[0, 0, 0, 0, 0, 1], 27),
        (GroupId::e6(), &[0, 1, 0, 0, 0, 0], 78),
        (GroupId::e7(), &[0, 0, 0, 0, 0, 0, 1], 56),
        (GroupId::e7(), &[1, 0, 0, 0, 0, 0, 0], 133),
        (GroupId::e8(), &[0, 0, 0, 0, 0, 0, 0, 1], 248),
        (GroupId::e8(), &[1, 0, 0, 0, 0, 0, 0, 0], 3875),
    ];
    for (group, label, dim) in cases {
        let g = LieGroup::new(group)?;
        assert_eq!(g.irrep(label)?.dim_exact(), dim, "{label:?}");
    }

    // Spin ½ is not an SO(3) irrep.
    assert_eq!(
        LieGroup::new(GroupId::so(3)?)?.irrep(&[1]),
        Err(fusion_symbols::lie::LieError::NotAdmissible)
    );

    // The half-spinors of Spin(10) are each other's duals; the E₆ 27 and 27̄ too.
    let spin10 = LieGroup::new(GroupId::spin(10)?)?;
    let s = spin10.irrep(&[0, 0, 0, 1, 0])?;
    assert!(spin10.dual(&s).dynkin().eq([0, 0, 0, 0, 1]));
    let e6 = LieGroup::new(GroupId::e6())?;
    let v = e6.irrep(&[1, 0, 0, 0, 0, 0])?;
    assert!(e6.dual(&v).dynkin().eq([0, 0, 0, 0, 0, 1]));
    Ok(())
}

#[test]
fn contract_labels_un_charge_rule() -> Result<(), Box<dyn std::error::Error>> {
    use fusion_symbols::lie::{GroupId, LieError, LieGroup};

    for n in 2..=4usize {
        let un = LieGroup::new(GroupId::u(n)?)?;
        let rank = n - 1;
        for first in 0..2i64 {
            for last in 0..2i64 {
                let mut label = vec![0i64; rank];
                label[0] += first;
                label[rank - 1] += last;
                let class = (first + last * rank as i64).rem_euclid(n as i64);
                for q in -6i64..=6 {
                    let got = un.irrep_with_charges(&label, &[q]);
                    if q.rem_euclid(n as i64) == class {
                        assert!(got.is_ok(), "U({n}) {label:?} q={q}");
                    } else {
                        assert_eq!(got, Err(LieError::NotAdmissible), "U({n}) {label:?} q={q}");
                    }
                }
            }
        }
    }
    Ok(())
}
