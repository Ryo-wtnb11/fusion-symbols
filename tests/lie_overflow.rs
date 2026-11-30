//! Public checked arithmetic must stay fallible through every symbol entry point.
#![cfg(feature = "lie-generated")]
use fusion_symbols::{
    category::{FusionCategory, GroupRepresentations, SymbolBlock},
    lie::{GroupId, LieError, LieGroup},
    product::Product,
};

#[test]
fn overflow_propagates_through_fusion_n_f_r_a_b_and_cgc() {
    // `c` is in the class of `huge + small`, so N needs the overflowing table.
    for (group, huge, small, c) in [
        (
            GroupId::su(3).unwrap(),
            &[i64::MAX, 0][..],
            &[1, 0][..],
            &[0, 1][..],
        ),
        (
            GroupId::spin(5).unwrap(),
            &[0, i64::MAX][..],
            &[1, 0][..],
            &[0, 1][..],
        ),
        (
            GroupId::sp(4).unwrap(),
            &[i64::MAX / 2, 0][..],
            &[1, 0][..],
            &[0, 0][..],
        ),
        (
            GroupId::spin(6).unwrap(),
            &[i64::MAX / 2, 0, 0][..],
            &[1, 0, 0][..],
            &[0, 0, 0][..],
        ),
    ] {
        let cat = LieGroup::new(group).unwrap();
        let a = cat.irrep(huge).unwrap();
        let b = cat.irrep(small).unwrap();
        let c = cat.irrep(c).unwrap();
        let unit = cat.unit();
        assert_eq!(cat.dual(&cat.dual(&a)), a);
        assert!(matches!(cat.fusion(&a, &b), Err(LieError::LabelOverflow)));
        assert_eq!(cat.nsymbol(&a, &b, &c), Err(LieError::LabelOverflow));
        assert_eq!(
            cat.f_symbol(&a, &b, &unit, &c, &c, &b),
            Err(LieError::LabelOverflow)
        );
        assert_eq!(cat.r_symbol(&a, &b, &c), Err(LieError::LabelOverflow));
        assert_eq!(cat.a_symbol(&a, &b, &c), Err(LieError::LabelOverflow));
        assert_eq!(cat.b_symbol(&a, &b, &c), Err(LieError::LabelOverflow));
        assert!(matches!(cat.cgc(&a, &b, &c), Err(LieError::LabelOverflow)));
    }
}

/// `N^c_{ab} = 0` when the centre classes of `a + b` and `c` differ, so such a
/// vertex is an exact zero and an empty block, alone and inside a product,
/// even where `a ⊗ b` overflows.
#[test]
fn centre_class_mismatch_is_zero_even_when_labels_overflow() {
    for (group, huge, small) in [
        (GroupId::su(3).unwrap(), &[i64::MAX, 0][..], &[1, 0][..]),
        (GroupId::spin(5).unwrap(), &[0, i64::MAX][..], &[1, 0][..]),
    ] {
        let cat = LieGroup::new(group).unwrap();
        let a = cat.irrep(huge).unwrap();
        let b = cat.irrep(small).unwrap();
        let unit = cat.unit();
        assert!(matches!(cat.fusion(&a, &b), Err(LieError::LabelOverflow)));
        assert_eq!(cat.nsymbol(&a, &b, &unit), Ok(0));
        let f = cat.f_symbol(&a, &b, &unit, &unit, &unit, &unit).unwrap();
        assert_eq!(f.as_slice().len(), 0);
        for block in [
            cat.r_symbol(&a, &b, &unit).unwrap(),
            cat.a_symbol(&a, &b, &unit).unwrap(),
            cat.b_symbol(&a, &b, &unit).unwrap(),
        ] {
            assert_eq!(block.as_slice().len(), 0);
        }
        let p = Product::new((cat.clone(), cat.clone()));
        let (x, y, one) = ((a.clone(), b.clone()), (b, a), p.unit());
        assert_eq!(p.nsymbol(&x, &y, &one), Ok(0));
        assert_eq!(p.r_symbol(&x, &y, &one).unwrap().as_slice().len(), 0);
        assert_eq!(p.a_symbol(&x, &y, &one).unwrap().as_slice().len(), 0);
    }
}
