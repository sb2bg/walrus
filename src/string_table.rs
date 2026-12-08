//! Interned string storage.
//!
//! Every Walrus string is interned: equal strings share one [`StringKey`], so
//! string equality and hashing compare keys. Interning a new string means
//! looking its contents up, which takes a hash of the contents. To keep
//! building a string piece by piece linear, each stored string keeps a
//! polynomial hash of its bytes: the hash of `a + b` follows from the hashes
//! of `a` and `b` in `O(log |b|)` steps, so concatenation never rehashes the
//! (possibly long) result. Only a new string's own bytes are ever hashed.

//!
//! Appending to a long string is linear too, not quadratic: long strings made
//! by concatenation share an append-only buffer (see [`Text::Shared`]), and
//! appending to the string that ends its buffer writes only the new bytes.

use std::cell::UnsafeCell;
use std::rc::Rc;

use hashbrown::HashTable;

use crate::arenas::{Arena, Generation, StringKey};

/// Concatenations at least this long share a buffer rather than each
/// copying its own: shorter ones are cheap to copy.
const SHARE_MIN: usize = 1024;

/// A stored string, the polynomial hash of its bytes, and how many
/// characters it has (as many as bytes when it is ASCII), which indexing
/// and `len` would otherwise count each time.
#[derive(Debug, Clone)]
struct StoredString {
    text: Text,
    hash: u64,
    chars: usize,
}

impl StoredString {
    /// The bytes this string added to the heap, which the collector counts:
    /// its length, less any prefix it shares with the string it extended.
    fn own(&self) -> usize {
        match &self.text {
            Text::Owned(text) => text.len(),
            Text::Shared(shared) => shared.own,
        }
    }
}

impl StoredString {
    /// Give a string that survives a collection bytes of its own if its
    /// buffer is more than twice its length: a short string that outlived
    /// the long ones built from it must not keep their bytes alive. The
    /// string that ends its buffer is never copied, so appending to it stays
    /// linear, and its buffer has at most twice its length (as it grows by
    /// doubling). Any other string keeps at most twice its length of buffer
    /// alive, and is copied at most once.
    fn compact(&mut self) {
        if let Text::Shared(shared) = &self.text
            && shared.len != shared.buffer.len()
            && shared.len < shared.buffer.capacity() / 2
        {
            self.text = Text::Owned(self.text.as_str().into());
        }
    }
}

/// The bytes of a stored string: no larger than a `Box<str>`, which most
/// strings are.
enum Text {
    Owned(Box<str>),
    Shared(Box<SharedText>),
}

/// The first `len` bytes of `buffer`. Strings sharing a buffer are each a
/// prefix of it, and a buffer is only ever appended to, by the string table,
/// past the end of every string in it: a string's bytes never change.
/// Appending to the string that ends the buffer extends it in place;
/// appending to any other copies.
struct SharedText {
    buffer: Rc<Buffer>,
    len: usize,
    /// What [`StoredString::own`] gives.
    own: usize,
}

// Sharing buffers leaves a stored string as small as it was.
const _: () = assert!(std::mem::size_of::<Text>() == std::mem::size_of::<Box<str>>());

/// A buffer of [`Text::Shared`] strings.
///
/// It is written only through `&mut StringTable` (in `concat`), and every
/// `&str` read from it borrows the table, so no reference into it is live
/// while it is written to (or moved, as it grows).
struct Buffer(UnsafeCell<String>);

impl Buffer {
    fn len(&self) -> usize {
        // SAFETY: see above; nothing is writing to the buffer.
        unsafe { (&*self.0.get()).len() }
    }

    fn capacity(&self) -> usize {
        // SAFETY: as for `len`.
        unsafe { (&*self.0.get()).capacity() }
    }
}

impl Text {
    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Text::Owned(text) => text,
            // SAFETY: nothing writes to the buffer while `self` (and so the
            // table) is borrowed, and `len` is the length of a string that
            // was written to it, so a char boundary within it.
            Text::Shared(shared) => unsafe {
                (&*shared.buffer.0.get()).get_unchecked(..shared.len)
            },
        }
    }
}

/// A copy of a table owns its strings: two tables never share a buffer.
impl Clone for Text {
    fn clone(&self) -> Self {
        Text::Owned(self.as_str().into())
    }
}

impl std::fmt::Debug for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

/// The strings of a heap and an index from contents to keys.
#[derive(Debug, Clone)]
pub(crate) struct StringTable {
    strings: Arena<StringKey, StoredString>,
    /// Keys of `strings`, found by contents.
    index: HashTable<StringKey>,
    /// The keys of the one-character ASCII strings last interned, by byte:
    /// a shortcut past the index for the commonest strings made in loops.
    /// An entry whose string was freed is stale, which `Arena::get` tells.
    ascii: Box<[Option<StringKey>; 128]>,
}

impl Default for StringTable {
    fn default() -> Self {
        Self {
            strings: Arena::default(),
            index: HashTable::default(),
            ascii: Box::new([None; 128]),
        }
    }
}

/// The result of interning: the key, and whether the string is new.
pub(crate) struct Interned {
    pub key: StringKey,
    pub is_new: bool,
}

impl StringTable {
    /// Intern `text`.
    pub fn intern(&mut self, text: &str) -> Interned {
        if let Some(interned) = self.intern_ascii_char(text) {
            return interned;
        }
        let hash = poly_hash(text.as_bytes());
        match self.find(text, hash) {
            Some(key) => Interned { key, is_new: false },
            None => Interned {
                key: self.insert(text.into(), hash),
                is_new: true,
            },
        }
    }

    /// Intern `range` of the stored string `key`, copying only a new one.
    pub fn intern_substring(
        &mut self,
        key: StringKey,
        range: std::ops::Range<usize>,
    ) -> Option<Interned> {
        let part = self.strings.get(key)?.text.as_str().get(range)?;
        if let &[byte] = part.as_bytes()
            && byte.is_ascii()
        {
            let copy = [byte];
            let text = std::str::from_utf8(&copy).expect("an ASCII byte");
            return self.intern_ascii_char(text);
        }
        let hash = poly_hash(part.as_bytes());
        if let Some(key) = self.find(part, hash) {
            return Some(Interned { key, is_new: false });
        }
        let text: Box<str> = part.into();
        Some(Interned {
            key: self.insert(text, hash),
            is_new: true,
        })
    }

    /// Intern `text` if it is a single ASCII character, through the cache.
    #[inline]
    fn intern_ascii_char(&mut self, text: &str) -> Option<Interned> {
        let &[byte] = text.as_bytes() else {
            return None;
        };
        if !byte.is_ascii() {
            return None;
        }
        if let Some(key) = self.ascii[usize::from(byte)]
            && self.strings.get(key).is_some()
        {
            return Some(Interned { key, is_new: false });
        }
        let hash = poly_hash(text.as_bytes());
        let interned = match self.find(text, hash) {
            Some(key) => Interned { key, is_new: false },
            None => Interned {
                key: self.insert(text.into(), hash),
                is_new: true,
            },
        };
        self.ascii[usize::from(byte)] = Some(interned.key);
        Some(interned)
    }

    /// Intern the concatenation of two stored strings.
    pub fn concat(&mut self, left: StringKey, right: StringKey) -> Option<Interned> {
        let (left, right) = (self.strings.get(left)?, self.strings.get(right)?);
        let (left_text, right_text) = (left.text.as_str(), right.text.as_str());
        let hash = concat_hash(left.hash, right.hash, right_text.len());
        let chars = left.chars + right.chars;
        let (left_len, len) = (left_text.len(), left_text.len() + right_text.len());

        // Append to `left`'s buffer if `left` is long and ends it: the bytes
        // past it belong to no string.
        let extended = match &left.text {
            Text::Shared(shared) if shared.buffer.len() == shared.len => {
                Some(Rc::clone(&shared.buffer))
            }
            _ => None,
        };
        let Some(buffer) = extended else {
            // A new string, which starts a buffer if it is long.
            let mut text = String::with_capacity(len);
            text.push_str(left_text);
            text.push_str(right_text);
            if let Some(key) = self.find(&text, hash) {
                return Some(Interned { key, is_new: false });
            }
            let text = if len < SHARE_MIN {
                Text::Owned(text.into_boxed_str())
            } else {
                Text::Shared(Box::new(SharedText {
                    buffer: Rc::new(Buffer(UnsafeCell::new(text))),
                    len,
                    own: len,
                }))
            };
            let key = self.insert_text(text, hash, chars);
            return Some(Interned { key, is_new: true });
        };

        // `right` may be in that buffer (as in `s + s`): copy it out first.
        let copy: Option<Box<str>> = match &right.text {
            Text::Shared(other) if Rc::ptr_eq(&other.buffer, &buffer) => Some(right_text.into()),
            _ => None,
        };
        let right_text = copy.as_deref().unwrap_or(right_text);
        // SAFETY: no reference into `buffer` is used after this: `left_text`
        // is not used again and `right_text` is outside it. The bytes
        // written go past the end of every string in it.
        unsafe { (&mut *buffer.0.get()).push_str(right_text) };
        drop(copy);

        // SAFETY: nothing writes to the buffer while `text` is in use; `len`
        // is the end of what was just written, a char boundary.
        let text = unsafe { (&*buffer.0.get()).get_unchecked(..len) };
        if let Some(key) = self.find(text, hash) {
            // Already stored: take the bytes back off the buffer.
            // SAFETY: as for the write above; `text` is not used again.
            unsafe { (&mut *buffer.0.get()).truncate(left_len) };
            return Some(Interned { key, is_new: false });
        }
        let text = Text::Shared(Box::new(SharedText {
            buffer,
            len,
            own: len - left_len,
        }));
        let key = self.insert_text(text, hash, chars);
        Some(Interned { key, is_new: true })
    }

    /// The key of `text`, if it is stored.
    pub fn lookup(&self, text: &str) -> Option<StringKey> {
        self.find(text, poly_hash(text.as_bytes()))
    }

    #[inline]
    pub fn get(&self, key: StringKey) -> Option<&str> {
        self.strings.get(key).map(|stored| stored.text.as_str())
    }

    /// A stored string and its length in characters.
    #[inline]
    pub fn get_with_chars(&self, key: StringKey) -> Option<(&str, usize)> {
        self.strings
            .get(key)
            .map(|stored| (stored.text.as_str(), stored.chars))
    }

    /// The bytes string `key` added to the heap (see `StoredString::own`).
    #[inline]
    pub fn footprint(&self, key: StringKey) -> Option<usize> {
        self.strings.get(key).map(StoredString::own)
    }

    /// Mark a string, returning its length if it was not already marked:
    /// what a live string keeps alive, buffer included, unlike its
    /// footprint, which counts only what making it allocated.
    #[inline]
    pub fn mark(&mut self, key: StringKey) -> Option<usize> {
        self.strings
            .mark(key)
            .map(|stored| stored.text.as_str().len())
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
        mut size: impl FnMut(usize) -> usize,
    ) -> (usize, usize) {
        let index = &mut self.index;
        let reclaim = |key, stored: StoredString| {
            if let Ok(entry) = index.find_entry(table_hash(stored.hash), |&k| k == key) {
                entry.remove();
            }
            size(stored.own())
        };
        self.strings
            .sweep_visiting(generation, reclaim, StoredString::compact)
    }

    fn find(&self, text: &str, hash: u64) -> Option<StringKey> {
        self.index
            .find(table_hash(hash), |&key| {
                self.strings
                    .get(key)
                    .is_some_and(|stored| stored.hash == hash && stored.text.as_str() == text)
            })
            .copied()
    }

    fn insert(&mut self, text: Box<str>, hash: u64) -> StringKey {
        let chars = count_chars(&text);
        self.insert_text(Text::Owned(text), hash, chars)
    }

    fn insert_text(&mut self, text: Text, hash: u64, chars: usize) -> StringKey {
        let key = self.strings.insert(StoredString { text, hash, chars });
        let strings = &self.strings;
        self.index.insert_unique(table_hash(hash), key, |&key| {
            strings.get(key).map_or(0, |stored| table_hash(stored.hash))
        });
        key
    }
}

/// The characters in `text`: its bytes, less the continuation bytes.
fn count_chars(text: &str) -> usize {
    // Most strings are ASCII, which this checks a word at a time.
    if text.is_ascii() {
        return text.len();
    }
    text.len()
        - text
            .as_bytes()
            .iter()
            .filter(|&&byte| (byte as i8) < -0x40)
            .count()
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
    let (chunks, remainder) = bytes.as_chunks::<8>();
    let mut hash = 0u64;
    // Eight bytes per step: their contribution does not depend on `hash`, so
    // only one multiply per step is on the dependency chain.
    for chunk in chunks {
        let mut step = 0u64;
        for (j, &byte) in chunk.iter().enumerate() {
            step = step.wrapping_add(digit(byte).wrapping_mul(POWERS[7 - j]));
        }
        hash = hash.wrapping_mul(POWERS[8]).wrapping_add(step);
    }
    for &byte in remainder {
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

    fn text(table: &StringTable, key: StringKey) -> String {
        table.get(key).expect("a stored string").to_string()
    }

    fn cat(table: &mut StringTable, left: StringKey, right: StringKey) -> StringKey {
        table.concat(left, right).expect("stored strings").key
    }

    #[test]
    fn long_concatenations_share_buffers_without_aliasing() {
        let mut table = StringTable::default();
        let piece = table.intern("ab").key;
        let mut s = table.intern("").key;
        let mut history = Vec::new();
        for _ in 0..1600 {
            s = cat(&mut table, s, piece);
            history.push(s);
        }
        for (i, &key) in history.iter().enumerate() {
            assert_eq!(text(&table, key), "ab".repeat(i + 1));
        }
        // The last string ends its buffer: appending to it extends in place,
        // and its footprint is only the new bytes.
        let x = table.intern("x").key;
        let extended = cat(&mut table, s, x);
        assert_eq!(table.footprint(extended), Some(1));
        // An older string does not end it: appending copies.
        let older = history[1200];
        let copied = cat(&mut table, older, x);
        assert_eq!(text(&table, copied), "ab".repeat(1201) + "x");
        assert_eq!(table.footprint(copied), Some(2403));
        assert_eq!(text(&table, extended), "ab".repeat(1600) + "x");
        assert_eq!(text(&table, older), "ab".repeat(1201));
    }

    #[test]
    fn concatenation_finds_existing_strings() {
        let mut table = StringTable::default();
        let long = table.intern(&"q".repeat(1200)).key;
        let q = table.intern("q").key;
        let built = cat(&mut table, long, q);
        // The same text again, from a string that ends its buffer: the
        // existing key, and the buffer is left as it was.
        let prefix = table.intern(&"q".repeat(1199)).key;
        let again = cat(&mut table, prefix, q);
        assert_eq!(again, long);
        let bang = table.intern("!").key;
        let twice = cat(&mut table, built, bang);
        let built_again = cat(&mut table, long, q);
        assert_eq!(built_again, built);
        assert_eq!(text(&table, twice), "q".repeat(1201) + "!");
        assert_eq!(text(&table, built), "q".repeat(1201));
    }

    fn is_shared(table: &StringTable, key: StringKey) -> bool {
        matches!(
            table.strings.get(key).map(|stored| &stored.text),
            Some(Text::Shared(_))
        )
    }

    /// A full collection keeping only `keep`.
    fn collect_all_but(table: &mut StringTable, keep: &[StringKey]) {
        table.unmark_all();
        for &key in keep {
            table.mark(key);
        }
        table.sweep(Generation::All, |len| len);
    }

    #[test]
    fn collection_frees_buffers_only_short_strings_keep() {
        let mut table = StringTable::default();
        let piece = table.intern(&"p".repeat(100)).key;
        let mut prefix = table.intern("").key;
        for _ in 0..11 {
            prefix = cat(&mut table, prefix, piece);
        }
        assert!(is_shared(&table, prefix));
        let mut long = prefix;
        let mut middle = prefix;
        for i in 0..100 {
            long = cat(&mut table, long, piece);
            if i == 95 {
                middle = long;
            }
        }
        let buffer = match &table.strings.get(prefix).expect("stored").text {
            Text::Shared(shared) => Rc::downgrade(&shared.buffer),
            Text::Owned(_) => unreachable!("checked above"),
        };

        // The string that ends the buffer, and one at least half of it,
        // keep sharing it; the short prefix gets bytes of its own.
        collect_all_but(&mut table, &[piece, prefix, middle, long]);
        assert!(!is_shared(&table, prefix));
        assert!(is_shared(&table, middle));
        assert!(is_shared(&table, long));
        assert_eq!(text(&table, prefix), "p".repeat(1100));
        // Appending to the end is still in place.
        let longer = cat(&mut table, long, piece);
        assert_eq!(table.footprint(longer), Some(100));

        // Once only the prefix is left, the buffer is freed.
        collect_all_but(&mut table, &[prefix]);
        assert!(buffer.upgrade().is_none());
        assert_eq!(text(&table, prefix), "p".repeat(1100));
    }

    #[test]
    fn a_string_appended_to_itself() {
        let mut table = StringTable::default();
        let mut s = table.intern(&"é".repeat(600)).key;
        let tail = table.intern("ü").key;
        s = cat(&mut table, s, tail);
        let doubled = cat(&mut table, s, s);
        let expected = "é".repeat(600) + "ü";
        assert_eq!(text(&table, doubled), expected.repeat(2));
        let tripled = cat(&mut table, doubled, s);
        assert_eq!(text(&table, tripled), expected.repeat(3));
        assert_eq!(
            table.get_with_chars(tripled).map(|(_, chars)| chars),
            Some(1803)
        );
        // A copy of the table owns its strings.
        let copy = table.clone();
        let more = cat(&mut table, tripled, tail);
        assert_eq!(text(&copy, tripled), expected.repeat(3));
        assert_eq!(text(&table, more), expected.repeat(3) + "ü");
    }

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
