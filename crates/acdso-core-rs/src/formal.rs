//! Pure-Rust formal verification, cryptographic hashing, CSPRNG, CKS20 exact
//! Discrete Gaussian sampling, Rényi-DP budgeting, and SLT certificate kernels.
//!
//! 100% pure Rust with zero `unsafe` blocks and zero external cryptographic or
//! math C dependencies.

use std::cmp::Ordering;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;
use serde::Serialize;

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Compute a 32-byte SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let full_blocks = data.len() / 64;
    for blk_idx in 0..full_blocks {
        let blk = &data[blk_idx * 64..(blk_idx + 1) * 64];
        sha256_compress(&mut state, blk);
    }

    let rem = &data[full_blocks * 64..];
    let mut tail = [0_u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let total_tail_bytes = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[total_tail_bytes - 8..total_tail_bytes].copy_from_slice(&bit_len.to_be_bytes());

    sha256_compress(&mut state, &tail[..64]);
    if total_tail_bytes == 128 {
        sha256_compress(&mut state, &tail[64..128]);
    }

    let mut out = [0_u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0_u32; 64];
    for (i, w_slot) in w[..16].iter_mut().enumerate() {
        let j = i * 4;
        *w_slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Return lowercase 64-character hexadecimal SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust RFC 8439 ChaCha20 CSPRNG
// ---------------------------------------------------------------------------

/// Pure-Rust ChaCha20 block CSPRNG for exact discrete sampling.
#[derive(Debug, Clone)]
pub struct ChaCha20Rng {
    key: [u32; 8],
    nonce: [u32; 3],
    counter: u32,
    buf: [u32; 16],
    word_idx: usize,
}

impl ChaCha20Rng {
    /// Construct a deterministic stream from `(seed, stream_id)`.
    pub fn from_seed(seed: u64, stream_id: u64) -> Self {
        let mut material = Vec::with_capacity(32);
        material.extend_from_slice(b"ACDSO-CHACHA20-V1");
        material.extend_from_slice(&seed.to_le_bytes());
        material.extend_from_slice(&stream_id.to_le_bytes());
        let key_bytes = sha256_bytes(&material);

        let mut key = [0_u32; 8];
        for (i, w) in key.iter_mut().enumerate() {
            let j = i * 4;
            *w = u32::from_le_bytes([
                key_bytes[j],
                key_bytes[j + 1],
                key_bytes[j + 2],
                key_bytes[j + 3],
            ]);
        }

        let nonce = [
            stream_id as u32,
            (stream_id >> 32) as u32,
            (seed ^ 0x9e37_79b9_7f4a_7c15) as u32,
        ];
        Self {
            key,
            nonce,
            counter: 0,
            buf: [0_u32; 16],
            word_idx: 16,
        }
    }

    /// Construct a fresh stream seeded from OS `RandomState` + monotonic/system clocks.
    pub fn from_os_entropy(stream_id: u64) -> Self {
        let mut material = Vec::with_capacity(96);
        material.extend_from_slice(b"ACDSO-CHACHA20-OS");
        material.extend_from_slice(&stream_id.to_le_bytes());

        for round in 0..4_u64 {
            let rs = RandomState::new();
            let mut h = rs.build_hasher();
            h.write_u64(round);
            h.write_u64(stream_id);
            material.extend_from_slice(&h.finish().to_le_bytes());
        }

        let sys_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        material.extend_from_slice(&sys_nanos.to_le_bytes());

        let inst = Instant::now();
        let tid_str = format!("{:?}{:?}", inst, std::thread::current().id());
        material.extend_from_slice(tid_str.as_bytes());

        let digest = sha256_bytes(&material);
        let s0 = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        let s1 = u64::from_le_bytes([
            digest[8], digest[9], digest[10], digest[11], digest[12], digest[13], digest[14],
            digest[15],
        ]);
        Self::from_seed(s0 ^ s1.rotate_left(17), stream_id)
    }

    #[inline]
    fn quarter_round(x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        x[a] = x[a].wrapping_add(x[b]);
        x[d] ^= x[a];
        x[d] = x[d].rotate_left(16);

        x[c] = x[c].wrapping_add(x[d]);
        x[b] ^= x[c];
        x[b] = x[b].rotate_left(12);

        x[a] = x[a].wrapping_add(x[b]);
        x[d] ^= x[a];
        x[d] = x[d].rotate_left(8);

        x[c] = x[c].wrapping_add(x[d]);
        x[b] ^= x[c];
        x[b] = x[b].rotate_left(7);
    }

    fn refill(&mut self) {
        if self.counter == u32::MAX {
            // Re-key via nonce wrap to maintain forward keystream distinctness.
            self.nonce[0] = self.nonce[0].wrapping_add(1);
            if self.nonce[0] == 0 {
                self.nonce[1] = self.nonce[1].wrapping_add(1);
            }
            self.counter = 0;
        }
        const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
        let initial = [
            CONSTANTS[0],
            CONSTANTS[1],
            CONSTANTS[2],
            CONSTANTS[3],
            self.key[0],
            self.key[1],
            self.key[2],
            self.key[3],
            self.key[4],
            self.key[5],
            self.key[6],
            self.key[7],
            self.counter,
            self.nonce[0],
            self.nonce[1],
            self.nonce[2],
        ];
        let mut working = initial;
        for _ in 0..10 {
            Self::quarter_round(&mut working, 0, 4, 8, 12);
            Self::quarter_round(&mut working, 1, 5, 9, 13);
            Self::quarter_round(&mut working, 2, 6, 10, 14);
            Self::quarter_round(&mut working, 3, 7, 11, 15);
            Self::quarter_round(&mut working, 0, 5, 10, 15);
            Self::quarter_round(&mut working, 1, 6, 11, 12);
            Self::quarter_round(&mut working, 2, 7, 8, 13);
            Self::quarter_round(&mut working, 3, 4, 9, 14);
        }
        for (dst, (&wk, &init)) in self.buf.iter_mut().zip(working.iter().zip(initial.iter())) {
            *dst = wk.wrapping_add(init);
        }
        self.counter = self.counter.wrapping_add(1);
        self.word_idx = 0;
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.word_idx >= 16 {
            self.refill();
        }
        let v = self.buf[self.word_idx];
        self.word_idx += 1;
        v
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = self.next_u32() as u64;
        let hi = self.next_u32() as u64;
        lo | (hi << 32)
    }

    #[inline]
    pub fn next_u128(&mut self) -> u128 {
        let lo = self.next_u64() as u128;
        let hi = self.next_u64() as u128;
        lo | (hi << 64)
    }

    /// Unbiased uniform integer in `[0, upper)`.
    #[inline]
    pub fn gen_range_u64(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        if upper <= 1 {
            return 0;
        }
        let rem = (u64::MAX - upper + 1) % upper;
        let max_accept = u64::MAX - rem;
        loop {
            let r = self.next_u64();
            if r <= max_accept {
                return r % upper;
            }
        }
    }

    /// Unbiased uniform integer in `[0, upper)`.
    #[inline]
    pub fn gen_range_u128(&mut self, upper: u128) -> u128 {
        debug_assert!(upper > 0);
        if upper <= 1 {
            return 0;
        }
        let rem = (u128::MAX - upper + 1) % upper;
        let max_accept = u128::MAX - rem;
        loop {
            let r = self.next_u128();
            if r <= max_accept {
                return r % upper;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compact Exact BigUint Fallback (used only if CKS20 products overflow u128)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct BigUint {
    // Little-endian base 2^64 limbs.
    limbs: Vec<u64>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u128(v: u128) -> Self {
        if v == 0 {
            Self::zero()
        } else if v <= u64::MAX as u128 {
            Self {
                limbs: vec![v as u64],
            }
        } else {
            Self {
                limbs: vec![v as u64, (v >> 64) as u64],
            }
        }
    }

    fn trim(&mut self) {
        while matches!(self.limbs.last(), Some(&0)) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    fn get_bit(&self, bit: usize) -> u64 {
        let limb_idx = bit / 64;
        let bit_idx = bit % 64;
        if limb_idx >= self.limbs.len() {
            0
        } else {
            (self.limbs[limb_idx] >> bit_idx) & 1
        }
    }

    fn set_bit(&mut self, bit: usize) {
        let limb_idx = bit / 64;
        let bit_idx = bit % 64;
        if limb_idx >= self.limbs.len() {
            self.limbs.resize(limb_idx + 1, 0);
        }
        self.limbs[limb_idx] |= 1_u64 << bit_idx;
    }

    fn shl1_add_bit(&mut self, bit: u64) {
        let mut carry = bit & 1;
        for limb in &mut self.limbs {
            let next_carry = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    fn cmp_val(&self, other: &Self) -> Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for i in (0..self.limbs.len()).rev() {
            if self.limbs[i] != other.limbs[i] {
                return self.limbs[i].cmp(&other.limbs[i]);
            }
        }
        Ordering::Equal
    }

    fn sub_assign(&mut self, other: &Self) {
        let mut borrow = 0_u128;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as u128;
            let b = if i < other.limbs.len() {
                other.limbs[i] as u128
            } else {
                0
            };
            let sub = b + borrow;
            if a >= sub {
                self.limbs[i] = (a - sub) as u64;
                borrow = 0;
            } else {
                self.limbs[i] = ((1_u128 << 64) + a - sub) as u64;
                borrow = 1;
            }
        }
        self.trim();
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0_u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u128;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = (a as u128) * (b as u128) + (out[i + j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + other.limbs.len()] = carry as u64;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn mul_u64(&self, k: u64) -> Self {
        self.mul(&Self::from_u128(k as u128))
    }

    fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        if self.cmp_val(divisor) == Ordering::Less {
            return (Self::zero(), self.clone());
        }
        let n_bits = self.bit_len();
        let mut q = Self::zero();
        let mut r = Self::zero();
        for b in (0..n_bits).rev() {
            r.shl1_add_bit(self.get_bit(b));
            if r.cmp_val(divisor) != Ordering::Less {
                r.sub_assign(divisor);
                q.set_bit(b);
            }
        }
        q.trim();
        r.trim();
        (q, r)
    }

    fn to_u64_saturating(&self) -> u64 {
        if self.limbs.is_empty() {
            0
        } else if self.limbs.len() == 1 {
            self.limbs[0]
        } else {
            u64::MAX
        }
    }

    fn gen_below(upper: &Self, rng: &mut ChaCha20Rng) -> Self {
        let bits = upper.bit_len();
        if bits == 0 {
            return Self::zero();
        }
        let n_limbs = bits.div_ceil(64);
        let top_bits = bits % 64;
        let top_mask = if top_bits == 0 {
            u64::MAX
        } else {
            (1_u64 << top_bits) - 1
        };

        loop {
            let mut limbs = Vec::with_capacity(n_limbs);
            for i in 0..n_limbs {
                let mut w = rng.next_u64();
                if i + 1 == n_limbs {
                    w &= top_mask;
                }
                limbs.push(w);
            }
            let mut cand = Self { limbs };
            cand.trim();
            if cand.cmp_val(upper) == Ordering::Less {
                return cand;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact CKS20 Discrete Gaussian Sampler
// ---------------------------------------------------------------------------

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// Convert positive finite `f64` to reduced rational `(num, den)` via continued fraction.
fn float_to_rational(x: f64, max_den: u64) -> (u64, u64) {
    let mut r = x;
    let mut p0 = 0_u64;
    let mut q0 = 1_u64;
    let mut p1 = 1_u64;
    let mut q1 = 0_u64;

    for _ in 0..64 {
        let a_f = r.floor();
        if !a_f.is_finite() || a_f < 0.0 || a_f > (u64::MAX as f64) {
            break;
        }
        let a = a_f as u64;
        let next_q = match q1.checked_mul(a).and_then(|v| v.checked_add(q0)) {
            Some(v) if v <= max_den => v,
            _ => break,
        };
        let next_p = match p1.checked_mul(a).and_then(|v| v.checked_add(p0)) {
            Some(v) => v,
            None => break,
        };
        p0 = p1;
        q0 = q1;
        p1 = next_p;
        q1 = next_q;

        let frac = r - a_f;
        if frac <= 1e-15 {
            break;
        }
        r = 1.0 / frac;
    }

    if q1 == 0 || p1 == 0 {
        let den = (1.0 / x).round().clamp(1.0, max_den as f64) as u64;
        return (1, den);
    }
    let g = gcd_u64(p1, q1);
    (p1 / g, q1 / g)
}

/// Sample `Bernoulli(exp(-num / den))` for `0 <= num <= den` using CKS20 Algorithm 1.
#[inline]
fn bernoulli_exp_unit_u128(num: u128, den: u128, rng: &mut ChaCha20Rng) -> bool {
    if num == 0 {
        return true;
    }
    let mut k = 1_u128;
    loop {
        let upper = match den.checked_mul(k) {
            Some(u) => u,
            None => {
                // Rare overflow guard: hand off remaining tail in BigUint.
                return bernoulli_exp_unit_big_from_k(
                    &BigUint::from_u128(num),
                    &BigUint::from_u128(den),
                    k as u64,
                    rng,
                );
            }
        };
        let u = rng.gen_range_u128(upper);
        if u >= num {
            return (k % 2) == 1;
        }
        k += 1;
    }
}

fn bernoulli_exp_unit_big_from_k(
    num: &BigUint,
    den: &BigUint,
    mut k: u64,
    rng: &mut ChaCha20Rng,
) -> bool {
    if num.is_zero() {
        return true;
    }
    loop {
        let upper = den.mul_u64(k);
        let u = BigUint::gen_below(&upper, rng);
        if u.cmp_val(num) != Ordering::Less {
            return (k % 2) == 1;
        }
        k += 1;
    }
}

/// Exact `Bernoulli(exp(-num / den))` for arbitrary non-negative rational `num / den`.
#[inline]
fn bernoulli_exp_u128(num: u128, den: u128, rng: &mut ChaCha20Rng) -> bool {
    if num == 0 {
        return true;
    }
    if num <= den {
        return bernoulli_exp_unit_u128(num, den, rng);
    }
    let m = num / den;
    let rem = num % den;
    for _ in 0..m {
        if !bernoulli_exp_unit_u128(1, 1, rng) {
            return false;
        }
    }
    bernoulli_exp_unit_u128(rem, den, rng)
}

fn bernoulli_exp_big(num: &BigUint, den: &BigUint, rng: &mut ChaCha20Rng) -> bool {
    if num.is_zero() {
        return true;
    }
    let (m, rem) = num.div_rem(den);
    let m_count = m.to_u64_saturating();
    for _ in 0..m_count {
        if !bernoulli_exp_unit_u128(1, 1, rng) {
            return false;
        }
    }
    if !m.is_zero() && m_count == u64::MAX {
        // Remaining integer rounds if astronomical quotient ever occurred.
        return false;
    }
    bernoulli_exp_unit_big_from_k(&rem, den, 1, rng)
}

/// Sample from discrete Laplace `DLap(t)` where `Pr[Y = y] ~ exp(-|y| / t)`.
#[inline]
fn sample_dlap(t: u64, rng: &mut ChaCha20Rng) -> i64 {
    loop {
        let u = rng.gen_range_u64(t);
        if !bernoulli_exp_unit_u128(u as u128, t as u128, rng) {
            continue;
        }
        let mut v = 0_u64;
        while bernoulli_exp_unit_u128(1, 1, rng) {
            v = v.saturating_add(1);
        }
        let mag = u.saturating_add(t.saturating_mul(v));
        let neg = (rng.next_u32() & 1) == 1;
        if neg && mag == 0 {
            continue;
        }
        let mag_i64 = mag.min(i64::MAX as u64) as i64;
        return if neg { -mag_i64 } else { mag_i64 };
    }
}

#[inline]
fn sample_single_discrete_gaussian(
    t: u64,
    s2_num: u128,
    s2_den: u128,
    rng: &mut ChaCha20Rng,
) -> (i64, u64) {
    let mut proposals = 0_u64;
    let den_fast = (2_u128)
        .checked_mul(t as u128)
        .and_then(|v| v.checked_mul(t as u128))
        .and_then(|v| v.checked_mul(s2_den))
        .and_then(|v| v.checked_mul(s2_num));

    loop {
        proposals += 1;
        let y = sample_dlap(t, rng);
        let ay = y.unsigned_abs() as u128;

        let accepted = match (
            (t as u128)
                .checked_mul(ay)
                .and_then(|v| v.checked_mul(s2_den)),
            den_fast,
        ) {
            (Some(lhs), Some(den)) => {
                let diff = lhs.abs_diff(s2_num);
                match diff.checked_mul(diff) {
                    Some(num) => bernoulli_exp_u128(num, den, rng),
                    None => {
                        let d_big = BigUint::from_u128(diff);
                        let num_big = d_big.mul(&d_big);
                        let den_big = BigUint::from_u128(den);
                        bernoulli_exp_big(&num_big, &den_big, rng)
                    }
                }
            }
            _ => {
                let lhs_big = BigUint::from_u128(t as u128)
                    .mul(&BigUint::from_u128(ay))
                    .mul(&BigUint::from_u128(s2_den));
                let rhs_big = BigUint::from_u128(s2_num);
                let mut diff_big = if lhs_big.cmp_val(&rhs_big) != Ordering::Less {
                    let mut x = lhs_big;
                    x.sub_assign(&rhs_big);
                    x
                } else {
                    let mut x = rhs_big;
                    x.sub_assign(&lhs_big);
                    x
                };
                diff_big.trim();
                let num_big = diff_big.mul(&diff_big);
                let den_big = BigUint::from_u128(2)
                    .mul_u64(t)
                    .mul_u64(t)
                    .mul(&BigUint::from_u128(s2_den))
                    .mul(&BigUint::from_u128(s2_num));
                bernoulli_exp_big(&num_big, &den_big, rng)
            }
        };

        if accepted {
            return (y, proposals);
        }
    }
}

/// Sample `count` exact Discrete Gaussian integers `N_Z(0, sigma^2)` in parallel via Rayon.
///
/// Returns `(samples, acceptance_rate)`.
pub fn sample_discrete_gaussian_vec(
    count: usize,
    sigma: f64,
    seed: Option<u64>,
) -> Result<(Vec<i64>, f64), String> {
    if count == 0 {
        return Err("count must be >= 1".to_string());
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err("sigma must be finite and > 0.0".to_string());
    }

    let (p, q) = float_to_rational(sigma, 1_000_000);
    let s2_num = (p as u128) * (p as u128);
    let s2_den = (q as u128) * (q as u128);
    let t = (sigma.floor().clamp(0.0, (u64::MAX - 1) as f64) as u64)
        .saturating_add(1)
        .max(1);

    let n_threads = rayon::current_num_threads().max(1);
    let target_chunks = n_threads * 4;
    let chunk_size = 512_usize.max(count.div_ceil(target_chunks));
    let n_chunks = count.div_ceil(chunk_size);

    let chunk_results: Vec<(Vec<i64>, u64)> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let len = (count - start).min(chunk_size);
            let mut rng = match seed {
                Some(s) => ChaCha20Rng::from_seed(s, chunk_idx as u64),
                None => ChaCha20Rng::from_os_entropy(chunk_idx as u64),
            };
            let mut local = Vec::with_capacity(len);
            let mut local_proposals = 0_u64;
            for _ in 0..len {
                let (val, props) = sample_single_discrete_gaussian(t, s2_num, s2_den, &mut rng);
                local.push(val);
                local_proposals += props;
            }
            (local, local_proposals)
        })
        .collect();

    let mut samples = Vec::with_capacity(count);
    let mut total_proposals = 0_u64;
    for (mut chunk, props) in chunk_results {
        samples.append(&mut chunk);
        total_proposals += props;
    }

    let acceptance_rate = if total_proposals == 0 {
        1.0
    } else {
        ((count as f64) / (total_proposals as f64)).clamp(1e-12, 1.0)
    };
    Ok((samples, acceptance_rate))
}

// ---------------------------------------------------------------------------
// Rényi-DP Privacy Budget & Certified Discrete Gaussian Result
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct DPBudgetResult {
    pub sigma: f64,
    pub sensitivity: f64,
    pub delta: f64,
    pub rdp_alpha: f64,
    pub rdp_epsilon: f64,
    pub dp_epsilon: f64,
    pub theoretical_variance_upper: f64,
    pub lean_theorem_ref: String,
    pub backend: String,
    pub certificate_sha256: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiscreteGaussianResult {
    pub samples: Vec<i64>,
    pub sigma: f64,
    pub sensitivity: f64,
    pub delta: f64,
    pub rdp_alpha: f64,
    pub rdp_epsilon: f64,
    pub dp_epsilon: f64,
    pub empirical_mean: f64,
    pub empirical_variance: f64,
    pub theoretical_variance_upper: f64,
    pub acceptance_rate: f64,
    pub lean_theorem_ref: String,
    pub backend: String,
    pub certificate_sha256: String,
}

/// Format a finite `f64` identically to Python's `f"{v:.12e}"` (normalizing `-0.0` to `0.0`
/// and formatting non-negative exponents with `+` and at least two digits).
pub fn fmt_py_e12(v: f64) -> String {
    let clean = if v == 0.0 { 0.0 } else { v };
    let raw = format!("{clean:.12e}");
    if let Some((mantissa, exp_str)) = raw.split_once('e') {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        if exp >= 0 {
            format!("{mantissa}e+{exp:02}")
        } else {
            format!("{mantissa}e-{:02}", exp.abs())
        }
    } else {
        raw
    }
}

/// Compute Rényi-DP order `alpha*` and `(eps, delta)`-DP budget for Discrete Gaussian mechanism.
pub fn compute_dp_privacy_budget(
    sigma: f64,
    sensitivity: f64,
    delta: f64,
    rdp_alpha: Option<f64>,
) -> Result<DPBudgetResult, String> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err("sigma must be finite and > 0.0".to_string());
    }
    if !sensitivity.is_finite() || sensitivity < 0.0 {
        return Err("sensitivity must be finite and >= 0.0".to_string());
    }
    if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
        return Err("delta must be finite and in (0.0, 1.0)".to_string());
    }

    let alpha = match rdp_alpha {
        Some(a) => {
            if !a.is_finite() || a <= 1.0 {
                return Err("rdp_alpha must be finite and > 1.0".to_string());
            }
            a
        }
        None => {
            if sensitivity > 0.0 {
                let ln_inv_delta = (1.0 / delta).ln();
                let raw = 1.0
                    + ((2.0 * sigma * sigma * ln_inv_delta) / (sensitivity * sensitivity)).sqrt();
                if raw.is_finite() {
                    raw.clamp(1.01, 1e6)
                } else {
                    1e6
                }
            } else {
                2.0
            }
        }
    };

    let rdp_epsilon = (alpha * sensitivity * sensitivity) / (2.0 * sigma * sigma);
    let dp_epsilon = rdp_epsilon + (1.0 / delta).ln() / (alpha - 1.0);
    let theoretical_variance_upper = sigma * sigma;

    if !rdp_epsilon.is_finite()
        || !dp_epsilon.is_finite()
        || !theoretical_variance_upper.is_finite()
    {
        return Err("Computed DP privacy budget overflowed to non-finite value".to_string());
    }

    let lean_theorem_ref = "AcdsoFormal.Privacy.rdp_to_dp_monotone_sigma".to_string();
    let backend = "acdso-core-rs".to_string();
    let canonical = format!(
        "dpbudget|steps=1|sigma={}|sens={}|delta={}|alpha={}|per_rdp={}|tot_rdp={}|dp_eps={}",
        fmt_py_e12(sigma),
        fmt_py_e12(sensitivity),
        fmt_py_e12(delta),
        fmt_py_e12(alpha),
        fmt_py_e12(rdp_epsilon),
        fmt_py_e12(rdp_epsilon),
        fmt_py_e12(dp_epsilon),
    );
    let certificate_sha256 = sha256_hex(canonical.as_bytes());

    Ok(DPBudgetResult {
        sigma,
        sensitivity,
        delta,
        rdp_alpha: alpha,
        rdp_epsilon,
        dp_epsilon,
        theoretical_variance_upper,
        lean_theorem_ref,
        backend,
        certificate_sha256,
    })
}

/// Sample `count` exact Discrete Gaussian integers and attach a certified DP privacy budget.
pub fn sample_discrete_gaussian_certified(
    count: usize,
    sigma: f64,
    sensitivity: f64,
    delta: f64,
    rdp_alpha: Option<f64>,
    seed: Option<u64>,
) -> Result<DiscreteGaussianResult, String> {
    let budget = compute_dp_privacy_budget(sigma, sensitivity, delta, rdp_alpha)?;
    let (samples, acceptance_rate) = sample_discrete_gaussian_vec(count, sigma, seed)?;

    // Welford pass over generated samples for numerically stable mean and variance.
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (idx, &v) in samples.iter().enumerate() {
        let x = v as f64;
        let k = (idx + 1) as f64;
        let d1 = x - mean;
        mean += d1 / k;
        let d2 = x - mean;
        m2 += d1 * d2;
    }
    let empirical_variance = if samples.len() > 1 {
        (m2 / ((samples.len() - 1) as f64)).max(0.0)
    } else {
        0.0
    };

    let canonical = format!(
        "dgauss|count={}|sigma={}|sens={}|delta={}|alpha={}|rdp_eps={}|dp_eps={}|mean={}|var={}",
        samples.len(),
        fmt_py_e12(sigma),
        fmt_py_e12(sensitivity),
        fmt_py_e12(delta),
        fmt_py_e12(budget.rdp_alpha),
        fmt_py_e12(budget.rdp_epsilon),
        fmt_py_e12(budget.dp_epsilon),
        fmt_py_e12(mean),
        fmt_py_e12(empirical_variance),
    );
    let certificate_sha256 = sha256_hex(canonical.as_bytes());

    Ok(DiscreteGaussianResult {
        samples,
        sigma: budget.sigma,
        sensitivity: budget.sensitivity,
        delta: budget.delta,
        rdp_alpha: budget.rdp_alpha,
        rdp_epsilon: budget.rdp_epsilon,
        dp_epsilon: budget.dp_epsilon,
        empirical_mean: mean,
        empirical_variance,
        theoretical_variance_upper: budget.theoretical_variance_upper,
        acceptance_rate,
        lean_theorem_ref: budget.lean_theorem_ref,
        backend: budget.backend,
        certificate_sha256,
    })
}

// ---------------------------------------------------------------------------
// Statistical Learning Theory (SLT) Certificate Kernel
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct SLTCertificate {
    pub n_samples: usize,
    pub n_features: usize,
    pub hypothesis_complexity: f64,
    pub empirical_risk: f64,
    pub confidence_delta: f64,
    pub value_range: f64,
    pub generalization_gap_bound: f64,
    pub risk_upper_bound: f64,
    pub minimax_rate_bound: f64,
    pub min_singular_value: f64,
    pub perturbation_frobenius: f64,
    pub perturbed_stability_margin: f64,
    pub matrix_stable: bool,
    pub certified: bool,
    pub lean_theorem_ref: String,
    pub backend: String,
    pub certificate_sha256: String,
}

/// Evaluate finite-sample SLT generalization, minimax rate, and Weyl stability certificate.
#[allow(clippy::too_many_arguments)]
pub fn compute_slt_certificate(
    n_samples: usize,
    n_features: usize,
    hypothesis_complexity: f64,
    empirical_risk: f64,
    confidence_delta: f64,
    value_range: f64,
    min_singular_value: f64,
    perturbation_frobenius: f64,
) -> Result<SLTCertificate, String> {
    if n_samples == 0 {
        return Err("n_samples must be >= 1".to_string());
    }
    if n_features == 0 {
        return Err("n_features must be >= 1".to_string());
    }
    if !hypothesis_complexity.is_finite() || hypothesis_complexity < 1.0 {
        return Err("hypothesis_complexity must be finite and >= 1.0".to_string());
    }
    if !empirical_risk.is_finite() || empirical_risk < 0.0 {
        return Err("empirical_risk must be finite and >= 0.0".to_string());
    }
    if !confidence_delta.is_finite() || confidence_delta <= 0.0 || confidence_delta >= 1.0 {
        return Err("confidence_delta must be finite and in (0.0, 1.0)".to_string());
    }
    if !value_range.is_finite() || value_range <= 0.0 {
        return Err("value_range must be finite and > 0.0".to_string());
    }
    if !min_singular_value.is_finite() || min_singular_value < 0.0 {
        return Err("min_singular_value must be finite and >= 0.0".to_string());
    }
    if !perturbation_frobenius.is_finite() || perturbation_frobenius < 0.0 {
        return Err("perturbation_frobenius must be finite and >= 0.0".to_string());
    }

    let n_f = n_samples as f64;
    let d_f = n_features as f64;
    let log_term = (2.0 * hypothesis_complexity / confidence_delta).ln();
    let generalization_gap_bound = ((value_range * value_range * log_term) / (2.0 * n_f)).sqrt();
    let risk_upper_bound = empirical_risk + generalization_gap_bound;
    let minimax_rate_bound = (d_f / n_f) * (n_f / d_f.max(1.0)).max(2.0).ln();
    let perturbed_stability_margin = (min_singular_value - perturbation_frobenius).max(0.0);
    let matrix_stable = min_singular_value > perturbation_frobenius;

    let bounds_valid = generalization_gap_bound.is_finite()
        && risk_upper_bound.is_finite()
        && minimax_rate_bound.is_finite()
        && perturbed_stability_margin.is_finite();
    if !bounds_valid {
        return Err("SLT certificate computation produced non-finite bounds".to_string());
    }

    let certified = bounds_valid && (perturbation_frobenius == 0.0 || matrix_stable);
    let lean_theorem_ref = "AcdsoFormal.SLT.hoeffding_sample_sufficient".to_string();
    let backend = "acdso-core-rs".to_string();
    let stable_int = usize::from(matrix_stable);
    let cert_int = usize::from(certified);
    let canonical = format!(
        "slt|n={n_samples}|d={n_features}|h={}|emp={}|delta={}|r={}|gap={}|ub={}|mm={}|smin={}|pf={}|margin={}|stable={stable_int}|cert={cert_int}|ref={lean_theorem_ref}",
        fmt_py_e12(hypothesis_complexity),
        fmt_py_e12(empirical_risk),
        fmt_py_e12(confidence_delta),
        fmt_py_e12(value_range),
        fmt_py_e12(generalization_gap_bound),
        fmt_py_e12(risk_upper_bound),
        fmt_py_e12(minimax_rate_bound),
        fmt_py_e12(min_singular_value),
        fmt_py_e12(perturbation_frobenius),
        fmt_py_e12(perturbed_stability_margin),
    );
    let certificate_sha256 = sha256_hex(canonical.as_bytes());

    Ok(SLTCertificate {
        n_samples,
        n_features,
        hypothesis_complexity,
        empirical_risk,
        confidence_delta,
        value_range,
        generalization_gap_bound,
        risk_upper_bound,
        minimax_rate_bound,
        min_singular_value,
        perturbation_frobenius,
        perturbed_stability_margin,
        matrix_stable,
        certified,
        lean_theorem_ref,
        backend,
        certificate_sha256,
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_chacha20_determinism_and_range() {
        let mut r1 = ChaCha20Rng::from_seed(42, 0);
        let mut r2 = ChaCha20Rng::from_seed(42, 0);
        let mut r3 = ChaCha20Rng::from_seed(42, 1);
        for _ in 0..32 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
        assert_ne!(r1.next_u64(), r3.next_u64());
        for _ in 0..200 {
            let v = r1.gen_range_u64(17);
            assert!(v < 17);
        }
    }

    #[test]
    fn test_cks20_discrete_gaussian_moments_and_determinism() {
        let sigma = 3.5;
        let res1 =
            sample_discrete_gaussian_certified(8_000, sigma, 1.0, 1e-5, None, Some(12345)).unwrap();
        let res2 =
            sample_discrete_gaussian_certified(8_000, sigma, 1.0, 1e-5, None, Some(12345)).unwrap();

        assert_eq!(res1.samples.len(), 8_000);
        assert_eq!(res1.samples, res2.samples);
        assert_eq!(res1.certificate_sha256, res2.certificate_sha256);

        // Empirical mean ~ 0 and empirical variance ~ sigma^2 = 12.25
        assert!(
            res1.empirical_mean.abs() < 0.2,
            "mean too far from 0: {}",
            res1.empirical_mean
        );
        let expected_var = sigma * sigma;
        assert!(
            (res1.empirical_variance - expected_var).abs() < 1.2,
            "variance {} too far from {}",
            res1.empirical_variance,
            expected_var
        );
        assert!(res1.acceptance_rate > 0.1 && res1.acceptance_rate <= 1.0);
        assert!(res1.dp_epsilon > 0.0 && res1.dp_epsilon.is_finite());
        assert_eq!(res1.backend, "acdso-core-rs");
        assert_eq!(
            res1.lean_theorem_ref,
            "AcdsoFormal.Privacy.rdp_to_dp_monotone_sigma"
        );
    }

    #[test]
    fn test_cks20_small_sigma_and_validation() {
        let res = sample_discrete_gaussian_certified(2_000, 0.4, 1.0, 1e-5, None, Some(7)).unwrap();
        assert_eq!(res.samples.len(), 2_000);
        assert!(res.empirical_mean.abs() < 0.15);
        assert!(res.empirical_variance < 0.5);

        assert!(sample_discrete_gaussian_vec(0, 1.0, None).is_err());
        assert!(sample_discrete_gaussian_vec(10, 0.0, None).is_err());
        assert!(sample_discrete_gaussian_vec(10, f64::NAN, None).is_err());
        assert!(compute_dp_privacy_budget(1.0, 1.0, 1.5, None).is_err());
        assert!(compute_dp_privacy_budget(1.0, 1.0, 1e-5, Some(1.0)).is_err());
    }

    #[test]
    fn test_dp_budget_monotonicity() {
        let b_low_sigma = compute_dp_privacy_budget(1.0, 1.0, 1e-5, Some(4.0)).unwrap();
        let b_high_sigma = compute_dp_privacy_budget(3.0, 1.0, 1e-5, Some(4.0)).unwrap();
        assert!(b_high_sigma.rdp_epsilon < b_low_sigma.rdp_epsilon);
        assert!(b_high_sigma.dp_epsilon < b_low_sigma.dp_epsilon);

        let opt = compute_dp_privacy_budget(2.5, 1.0, 1e-6, None).unwrap();
        assert!(opt.rdp_alpha > 1.01 && opt.dp_epsilon.is_finite());
    }

    #[test]
    fn test_slt_certificate_bounds_and_stability() {
        let cert_small_n =
            compute_slt_certificate(100, 10, 20.0, 0.12, 0.05, 1.0, 0.8, 0.1).unwrap();
        let cert_large_n =
            compute_slt_certificate(10_000, 10, 20.0, 0.12, 0.05, 1.0, 0.8, 0.1).unwrap();

        assert!(cert_large_n.generalization_gap_bound < cert_small_n.generalization_gap_bound);
        assert!(cert_large_n.minimax_rate_bound < cert_small_n.minimax_rate_bound);
        assert!(cert_small_n.matrix_stable);
        assert!(cert_small_n.certified);
        assert!((cert_small_n.perturbed_stability_margin - 0.7).abs() < 1e-12);
        assert_eq!(cert_small_n.certificate_sha256.len(), 64);

        let unstable = compute_slt_certificate(500, 5, 10.0, 0.1, 0.05, 1.0, 0.2, 0.5).unwrap();
        assert!(!unstable.matrix_stable);
        assert!(!unstable.certified);
        assert_eq!(unstable.perturbed_stability_margin, 0.0);

        assert!(compute_slt_certificate(0, 5, 10.0, 0.1, 0.05, 1.0, 1.0, 0.0).is_err());
        assert!(compute_slt_certificate(100, 5, 10.0, -0.1, 0.05, 1.0, 1.0, 0.0).is_err());
    }

    #[test]
    fn test_fmt_py_e12_matches_python_format() {
        assert_eq!(fmt_py_e12(-0.0), "0.000000000000e+00");
        assert_eq!(fmt_py_e12(0.0), "0.000000000000e+00");
        assert_eq!(fmt_py_e12(1.0), "1.000000000000e+00");
        assert_eq!(fmt_py_e12(123.5), "1.235000000000e+02");
        assert_eq!(fmt_py_e12(1e-5), "1.000000000000e-05");
        assert_eq!(fmt_py_e12(-2.5e-12), "-2.500000000000e-12");
    }

    #[test]
    fn test_biguint_arithmetic_and_bernoulli_exp() {
        let a = BigUint::from_u128(1_000_000_000_000_000_000_000_u128);
        let b = BigUint::from_u128(3_000_000_000_000_u128);
        let prod = a.mul(&b);
        let (q, r) = prod.div_rem(&b);
        assert_eq!(q, a);
        assert!(r.is_zero());

        let mut rng = ChaCha20Rng::from_seed(99, 0);
        let half_num = BigUint::from_u128(1);
        let half_den = BigUint::from_u128(2);
        let mut trues = 0_usize;
        for _ in 0..1000 {
            if bernoulli_exp_big(&half_num, &half_den, &mut rng) {
                trues += 1;
            }
        }
        // exp(-0.5) ~ 0.6065 -> expect ~606 trues out of 1000
        assert!(trues > 530 && trues < 680, "unexpected count {trues}");
    }
}
