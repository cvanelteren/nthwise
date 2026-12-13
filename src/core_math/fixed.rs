//! Fixed-point log ratios shared by discrete event sums and Gaussian mixtures.
use num_bigint::BigInt;
use num_traits::{One, ToPrimitive, Zero};

/// The only transcendental operations needed here are log of a positive
/// rational and exp of a nonpositive log-weight difference. Use integer
/// fixed point with guard bits for both. Exponents outside the range of
/// binary64 can occur even for perfectly ordinary density ratios.
pub(crate) struct Fixed {
    pub(crate) bits: usize,
    one: BigInt,
    pub(crate) ln2: BigInt,
}

impl Fixed {
    pub(crate) fn new(bits: usize) -> Self {
        let one = BigInt::one() << bits;
        let ln2 = Self::unit_log(&2.into(), &1.into(), bits);
        Self { bits, one, ln2 }
    }

    /// log(a/b) = 2 atanh(z) with z=(a-b)/(a+b) in [0,1/3].
    /// The odd powers contract by a factor of at least nine.
    fn unit_log(a: &BigInt, b: &BigInt, bits: usize) -> BigInt {
        let z = ((a - b) << bits) / (a + b);
        let square = (&z * &z) >> bits;
        let mut term = z;
        let mut sum = BigInt::zero();
        let mut k = 1u32;
        while !term.is_zero() {
            sum += &term / k;
            term = (term * &square) >> bits;
            k += 2;
        }
        sum << 1
    }

    pub(crate) fn log(&self, mut a: BigInt, mut b: BigInt) -> BigInt {
        debug_assert!(a > BigInt::zero() && b > BigInt::zero());
        // For almost independent events the ratio is very close to one.
        // Using the smaller atanh argument also works for a negative log.
        if a == b {
            return BigInt::zero();
        }
        if a < b && (&a << 1) >= b {
            return -Self::unit_log(&b, &a, self.bits);
        }
        let mut shift = a.bits() as i64 - b.bits() as i64;
        if shift > 0 {
            b <<= shift;
        } else {
            a <<= -shift;
        }
        if a < b {
            a <<= 1;
            shift -= 1;
        }
        &self.ln2 * shift + Self::unit_log(&a, &b, self.bits)
    }

    /// exp(-d), d >= 0. Remove powers of two before summing the
    /// alternating series for the remainder in [0,log 2).
    fn weight(&self, d: BigInt) -> BigInt {
        if d >= &self.ln2 * (self.bits + 1) {
            return BigInt::zero();
        }
        let shift = (&d / &self.ln2).to_usize().unwrap();
        let r = d % &self.ln2;
        let mut term = self.one.clone();
        let mut sum = term.clone();
        let mut k = 1u32;
        while !term.is_zero() {
            term = ((term * &r) >> self.bits) / k;
            if k % 2 == 1 {
                sum -= &term;
            } else {
                sum += &term;
            }
            k += 1;
        }
        sum >> shift
    }

    /// Multiply a positive integer mass by exp(delta). The caller bounds
    /// the log correction, so the reciprocal weight stays positive.
    pub(crate) fn tilt(&self, mass: &BigInt, delta: &BigInt) -> BigInt {
        if delta > &BigInt::zero() {
            (mass << self.bits) / self.weight(delta.clone())
        } else {
            (mass * self.weight(-delta)) >> self.bits
        }
    }

    pub(crate) fn logsum(&self, mut values: Vec<BigInt>) -> BigInt {
        if values.len() == 1 {
            return values.pop().unwrap();
        }
        let peak = values.iter().max().unwrap();
        let mass = values.iter().map(|v| self.weight(peak - v)).sum();
        peak + self.log(mass, self.one.clone())
    }
}
