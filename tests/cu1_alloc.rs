//! Purpose: warm CU(1) scalar queries (F, A, B, R, dims) allocate nothing.

use crate::common::counting_alloc;
use fusion_symbols::category::{FusionCategory, SymbolBlock};
use fusion_symbols::lie::{HalfInt, CU1};

#[test]
fn warm_cu1_scalar_symbols_allocate_nothing() {
    let _serial = counting_alloc::serial();
    let labels: Vec<_> = [(0, 0), (0, 1)]
        .into_iter()
        .chain((1..=4).map(|q| (q, 2)))
        .map(|(q, s)| fusion_symbols::lie::CU1Irrep::new(HalfInt::from_doubled(q), s).unwrap())
        .collect();
    let sweep = || {
        let mut acc = 0.0;
        for a in &labels {
            acc += CU1.dim(a) + CU1.frobenius_schur_phase(a).unwrap() + CU1.twist(a).unwrap();
            for b in &labels {
                for c in &labels {
                    acc += CU1.r_symbol(a, b, c).unwrap();
                    acc += CU1
                        .a_symbol(a, b, c)
                        .unwrap()
                        .as_slice()
                        .iter()
                        .sum::<f64>();
                    acc += CU1
                        .b_symbol(a, b, c)
                        .unwrap()
                        .as_slice()
                        .iter()
                        .sum::<f64>();
                    for d in &labels {
                        for e in &labels {
                            for f in &labels {
                                acc += CU1.f_symbol(a, b, c, d, e, f).unwrap();
                            }
                        }
                    }
                }
            }
        }
        acc
    };
    let cold = sweep();
    let (calls, bytes, _, warm) = counting_alloc::measure(sweep);
    assert_eq!((calls, bytes), (0, 0), "warm CU(1) sweep");
    assert_eq!(warm.to_bits(), cold.to_bits());
}
