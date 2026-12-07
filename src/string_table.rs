//! Interned string storage.
//!
//! Every Walrus string is interned: equal strings share one [`StringKey`], so
//! string equality and hashing compare keys. Interning a new string means
//! looking its contents up, which takes a hash of the contents. To keep
//! building a string piece by piece linear, each stored string keeps a
//! polynomial hash of its bytes: the hash of `a + b` follows from the hashes
//! of `a` and `b` in `O(log |b|)` steps, so concatenation never rehashes the
//! (possibly long) result. Only a new string's own bytes are ever hashed.

use hashbrown::HashTable;

use crate::arenas::{Arena, Generation, StringKey};

/// A stored string and the polynomial hash of its bytes.
#[derive(Debug, Clone)]
struct StoredString {
    text: Box<str>,
    hash: u64,
}

/// The strings of a heap and an index from contents to keys.
#[derive(Debug, Clone, Default)]
pub(crate) struct StringTable {
    strings: Arena<StringKey, StoredString>,
    /// Keys of `strings`, found by contents.
    index: HashTable<StringKey>,
}

/// The result of interning: the key, and whether the string is new.
pub(crate) struct Interned {
    pub key: StringKey,
    pub is_new: bool,
}

impl StringTable {
    /// Intern `text`.
    pub fn intern(&mut self, text: &str) -> Interned {
        let hash = poly_hash(text.as_bytes());
        match self.find(text, hash) {
            Some(key) => Interned { key, is_new: false },
            None => Interned {
                key: self.insert(text.into(), hash),
                is_new: true,
            },
        }
    }

    /// Intern the concatenation of two stored strings.
    pub fn concat(&mut self, left: StringKey, right: StringKey) -> Option<Interned> {
        let (left, right) = (self.strings.get(left)?, self.strings.get(right)?);
        let hash = concat_hash(left.hash, right.hash, right.text.len());

        let mut text = String::with_capacity(left.text.len() + right.text.len());
        text.push_str(&left.text);
        text.push_str(&right.text);

        Some(match self.find(&text, hash) {
            Some(key) => Interned { key, is_new: false },
            None => Interned {
                key: self.insert(text.into_boxed_str(), hash),
                is_new: true,
            },
        })
    }

    /// The key of `text`, if it is stored.
    pub fn lookup(&self, text: &str) -> Option<StringKey> {
        self.find(text, poly_hash(text.as_bytes()))
    }

    #[inline]
    pub fn get(&self, key: StringKey) -> Option<&str> {
        self.strings.get(key).map(|stored| &*stored.text)
    }

    /// Mark a string, returning it if it was not already marked.
    #[inline]
    pub fn mark(&mut self, key: StringKey) -> Option<&str> {
        self.strings.mark(key).map(|stored| &*stored.text)
    }

    /// Whether the string is not marked (see `Arena::is_unmarked`).
    #[inline]
    pub fn is_unmarked(&self, key: StringKey) -> bool {
        self.strings.is_unmarked(key)
    }

    /// Clear every mark, before a full collection.
    pub fn unmark_all(&mut self) {
        self.strings.unmark_all();
    }

    /// Free the unmarked strings of `generation` (see `Arena::sweep`).
    pub fn sweep(
        &mut self,
        generation: Generation,
        mut size: impl FnMut(&str) -> usize,
    ) -> (usize, usize) {
        let index = &mut self.index;
        self.strings.sweep_with_keys(generation, |key, stored| {
            if let Ok(entry) = index.find_entry(table_hash(stored.hash), |&k| k == key) {
                entry.remove();
            }
            size(&stored.text)
        })
    }

    fn find(&self, text: &str, hash: u64) -> Option<StringKey> {
        self.index
            .find(table_hash(hash), |&key| {
                self.strings
                    .get(key)
                    .is_some_and(|stored| stored.hash == hash && *stored.text == *text)
            })
            .copied()
    }

    fn insert(&mut self, text: Box<str>, hash: u64) -> StringKey {
        let key = self.strings.insert(StoredString { text, hash });
        let strings = &self.strings;
        self.index.insert_unique(table_hash(hash), key, |&key| {
            strings.get(key).map_or(0, |stored| table_hash(stored.hash))
        });
        key
    }
}

/// Multiplier of the polynomial hash. Odd, so it is invertible modulo 2^64.
const BASE: u64 = 0x9e37_79b9_7f4a_7c15;

/// `BASE^0` through `BASE^8`.
const POWERS: [u64; 9] = {
    let mut powers = [1u64; 9];
    let mut i = 1;
    while i < powers.len() {
        powers[i] = powers[i - 1].wrapping_mul(BASE);
        i += 1;
    }
    powers
};

/// The polynomial hash of `bytes`: the sum of `(b_i + 1) * BASE^(n-1-i)`,
/// modulo 2^64. Digits are offset by one so that zero bytes still count.
fn poly_hash(bytes: &[u8]) -> u64 {
    let digit = |byte: u8| u64::from(byte) + 1;
    let mut chunks = bytes.chunks_exact(8);
    let mut hash = 0u64;
    // Eight bytes per step: their contribution does not depend on `hash`, so
    // only one multiply per step is on the dependency chain.
    for chunk in &mut chunks {
        let mut step = 0u64;
        for (j, &byte) in chunk.iter().enumerate() {
            step = step.wrapping_add(digit(byte).wrapping_mul(POWERS[7 - j]));
        }
        hash = hash.wrapping_mul(POWERS[8]).wrapping_add(step);
    }
    for &byte in chunks.remainder() {
        hash = hash.wrapping_mul(BASE).wrapping_add(digit(byte));
    }
    hash
}

/// The polynomial hash of `a + b`, from the hashes of `a` and `b`.
fn concat_hash(left: u64, right: u64, right_len: usize) -> u64 {
    left.wrapping_mul(base_pow(right_len)).wrapping_add(right)
}

/// `BASE^exponent` modulo 2^64.
fn base_pow(mut exponent: usize) -> u64 {
    let mut result = 1u64;
    let mut base = BASE;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exponent >>= 1;
    }
    result
}

/// Spread a polynomial hash over all 64 bits (the MurmurHash3 finalizer):
/// its low bits depend on few input bits, and the index uses those.
fn table_hash(hash: u64) -> u64 {
    let mut h = hash;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concatenation_hash_matches_direct_hash() {
        let parts = ["", "a", "walrus", "0123456789abcdef!", "\0\0", "ünïcödé"];
        for left in parts {
            for right in parts {
                let joined = format!("{left}{right}");
                assert_eq!(
                    concat_hash(
                        poly_hash(left.as_bytes()),
                        poly_hash(right.as_bytes()),
                        right.len()
                    ),
                    poly_hash(joined.as_bytes()),
                    "{left:?} + {right:?}"
                );
            }
        }
    }

    #[test]
    fn interning_shares_keys_and_concatenation_finds_existing_strings() {
        let mut table = StringTable::default();
        let ab = table.intern("ab");
        assert!(ab.is_new);
        assert_eq!(table.intern("ab").key, ab.key);
        assert!(!table.intern("ab").is_new);

        let a = table.intern("a").key;
        let b = table.intern("b").key;
        let joined = table.concat(a, b).expect("both strings are stored");
        assert!(!joined.is_new);
        assert_eq!(joined.key, ab.key);

        let ba = table.concat(b, a).expect("both strings are stored");
        assert!(ba.is_new);
        assert_eq!(table.get(ba.key), Some("ba"));
        assert_eq!(table.lookup("ba"), Some(ba.key));
        assert_eq!(table.lookup("abc"), None);
    }
}
