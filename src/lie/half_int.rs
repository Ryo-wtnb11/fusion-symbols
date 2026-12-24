/// A non-negative half-integer, such as an SU(2) spin `j`, stored as `2j`.
/// `Display` is `1` or, in lowest terms, `3/2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HalfInt(u32);

/// An invalid denominator or an unrepresentable doubled value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HalfIntError {
    /// The denominator is neither `1` nor `2`; fractions are not reduced.
    Denominator,
    /// Twice the requested value exceeds `u32::MAX`.
    Overflow,
}

impl std::fmt::Display for HalfIntError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Denominator => "half-integer denominator must be 1 or 2",
            Self::Overflow => "doubled half-integer exceeds u32::MAX",
        })
    }
}

impl std::error::Error for HalfIntError {}

impl HalfInt {
    /// The value `num / den`, with denominator `1` or `2`.
    ///
    /// # Errors
    ///
    /// [`HalfIntError::Denominator`] for any other denominator, including
    /// unreduced fractions such as `2/4`; [`HalfIntError::Overflow`] when
    /// `den == 1` and `2 * num` exceeds `u32::MAX`.
    pub const fn new(num: u32, den: u32) -> Result<Self, HalfIntError> {
        match den {
            1 => match num.checked_mul(2) {
                Some(doubled) => Ok(Self(doubled)),
                None => Err(HalfIntError::Overflow),
            },
            2 => Ok(Self(num)),
            _ => Err(HalfIntError::Denominator),
        }
    }

    /// The value `n / 2`, given its doubled representation.
    pub const fn from_doubled(n: u32) -> Self {
        Self(n)
    }
    /// The doubled value `2j`.
    pub const fn doubled(self) -> u32 {
        self.0
    }
}

/// Spin `j` as a [`HalfInt`]; divide by `2` for a half-integer spin.
///
/// This is the spelling for labels written in source code. Run-time data
/// goes through the fallible [`HalfInt::new`].
///
/// ```
/// use fusion_symbols::lie::{spin, GroupId, LieGroup};
///
/// let su2 = LieGroup::new(GroupId::su(2)?)?;
/// let half = su2.irrep_spin(spin(1) / 2)?;
/// assert_eq!(half.spin(), Some(spin(1) / 2));
/// assert_eq!(su2.irrep_spin(spin(1))?, su2.irrep(&[2])?); // Dynkin label 2j
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Panics
///
/// When `2 * j` exceeds `u32::MAX`, like integer overflow in arithmetic.
pub const fn spin(j: u32) -> HalfInt {
    match HalfInt::new(j, 1) {
        Ok(h) => h,
        Err(_) => panic!("spin(j): 2j exceeds u32::MAX"),
    }
}

/// Exact division: `spin(3) / 2` is 3/2 and `spin(2) / 4` is 1/2.
///
/// # Panics
///
/// When the divisor is zero or the quotient is not a half-integer (such as
/// `spin(1) / 3`), like `1 / 0` in integer arithmetic. Use [`HalfInt::new`]
/// for values that are not literals.
impl std::ops::Div<u32> for HalfInt {
    type Output = HalfInt;

    fn div(self, den: u32) -> HalfInt {
        assert!(
            den != 0 && self.0.is_multiple_of(den),
            "HalfInt division: quotient is not a half-integer"
        );
        Self(self.0 / den)
    }
}

impl std::fmt::Display for HalfInt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_multiple_of(2) {
            write!(f, "{}", self.0 / 2)
        } else {
            write!(f, "{}/2", self.0)
        }
    }
}
