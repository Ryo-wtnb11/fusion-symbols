//! Printed form of the object labels. The expected texts are the compact form
//! of TensorKitSectors' `Base.show`, which omits the sector type; higher-rank
//! Lie labels (Dynkin labels) and table objects (source index) have no
//! TensorKitSectors form and follow their rustdoc.

use fusion_symbols::{
    anyon::SU2k,
    category::FusionCategory,
    fermion::FermionParityIrrep,
    finite::ZNIrrep,
    lie::{spin, CU1Irrep, GroupId, LieGroup, LieIrrep, U1Irrep},
    table::TableCategory,
};

fn lie(id: GroupId, dynkin: &[i64], charges: &[i64]) -> LieIrrep {
    LieGroup::new(id)
        .unwrap()
        .irrep_with_charges(dynkin, charges)
        .unwrap()
}

#[test]
fn every_label_family_prints_its_compact_text() {
    let half = spin(1) / 2;
    let su2_3 = SU2k::new(3).unwrap();
    #[cfg_attr(not(feature = "lie-generated"), allow(unused_mut))]
    let mut table = vec![
        (U1Irrep::new(0).unwrap().to_string(), "0"),
        (U1Irrep::new(-1).unwrap().to_string(), "-1"),
        (ZNIrrep::new(2, 3).unwrap().to_string(), "2"),
        (FermionParityIrrep::EVEN.to_string(), "0"),
        (FermionParityIrrep::ODD.to_string(), "1"),
        (CU1Irrep::new(spin(0), 0).unwrap().to_string(), "(0, 0)"),
        (CU1Irrep::new(spin(0), 1).unwrap().to_string(), "(0, 1)"),
        (CU1Irrep::new(half, 2).unwrap().to_string(), "(1/2, 2)"),
        (su2_3.irrep_spin(half).unwrap().to_string(), "1/2"),
        (su2_3.irrep_spin(spin(1)).unwrap().to_string(), "1"),
        (TableCategory::ising().unit().to_string(), "1"),
        (
            TableCategory::ising().object_at(2).unwrap().to_string(),
            "3",
        ),
        (lie(GroupId::su(2).unwrap(), &[1], &[]).to_string(), "1/2"),
        (lie(GroupId::so(3).unwrap(), &[2], &[]).to_string(), "1"),
        (lie(GroupId::u(1).unwrap(), &[], &[-1]).to_string(), "-1"),
        (
            lie(GroupId::torus(2).unwrap(), &[], &[3, -1]).to_string(),
            "(3, -1)",
        ),
        (
            lie(GroupId::u(2).unwrap(), &[1], &[1]).to_string(),
            "(1/2, 1)",
        ),
        (
            lie(GroupId::spin(4).unwrap(), &[2, 1], &[]).to_string(),
            "(1, 1/2)",
        ),
        (
            lie(GroupId::cover(&[], 0).unwrap(), &[], &[]).to_string(),
            "()",
        ),
    ];
    #[cfg(feature = "lie-generated")]
    table.extend([
        (
            lie(GroupId::su(3).unwrap(), &[1, 0], &[]).to_string(),
            "(1, 0)",
        ),
        (
            lie(GroupId::u(3).unwrap(), &[1, 0], &[1]).to_string(),
            "((1, 0), 1)",
        ),
    ]);
    for (printed, expected) in table {
        assert_eq!(printed, expected);
    }
}
