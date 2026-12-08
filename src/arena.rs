//! Generational arenas: the storage behind every kind of heap object.
//!
//! An [`Arena`] is a vector of entries addressed by a key that packs an index
//! and a version into one `u64`, `version << 32 | index`. An entry's version
//! is odd while it holds an object and changes whenever the object is freed
//! or the entry reused, so a key to a freed object never matches a later one.
//! Index 0 is a vacant sentinel, so the encoding is never zero, which gives
//! `Option<Key>` a niche.
//!
//! The layout is fixed ([`Entry`] is `repr(C)`) because native code compiled
//! by the JIT reads objects straight out of an arena (see [`layout`]).
//!
//! Indices are handed out as `slotmap` hands them out (the heap used to be a
//! set of slot maps): new entries in order, freed ones most recent first.
//! Keys hash by index and version, so dict iteration order depends on this.
//!
//! An arena keeps what a generational collector needs (see [`Generation`]):
//! each entry has a mark state that stays set after a collection (an object
//! that survived one is old), the arena lists the objects allocated since
//! the last collection (the young ones), and [`Arena::get_mut`] remembers
//! old objects as they are changed, since they may now refer to young ones.

use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// A key into an [`Arena`] (see the module documentation).
pub(crate) trait ArenaKey: Copy {
    fn from_bits(bits: std::num::NonZeroU64) -> Self;
    fn bits(self) -> u64;

    #[inline]
    fn from_parts(index: u32, version: u32) -> Self {
        let bits = (u64::from(version) << 32) | u64::from(index);
        Self::from_bits(std::num::NonZeroU64::new(bits).expect("versions are non-zero"))
    }

    #[inline]
    fn index(self) -> u32 {
        self.bits() as u32
    }

    #[inline]
    fn version(self) -> u32 {
        (self.bits() >> 32) as u32
    }
}

/// Declares heap key types: one `u64` each (see the module documentation),
/// so that every `Value` payload is a single machine word.
macro_rules! heap_keys {
    ($($name:ident),* $(,)?) => {$(
        #[derive(Clone, Copy, PartialEq, Eq)]
        #[repr(transparent)]
        pub struct $name(std::num::NonZeroU64);

        impl $crate::arena::ArenaKey for $name {
            #[inline]
            fn from_bits(bits: std::num::NonZeroU64) -> Self {
                Self(bits)
            }

            #[inline]
            fn bits(self) -> u64 {
                self.0.get()
            }
        }

        impl $name {
            /// The key's encoding, `version << 32 | index`.
            #[inline]
            pub fn to_bits(self) -> u64 {
                self.0.get()
            }
        }

        /// The null key: it never names an object.
        impl Default for $name {
            fn default() -> Self {
                <Self as $crate::arena::ArenaKey>::from_parts(u32::MAX, 1)
            }
        }

        impl PartialOrd for $name {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        impl Ord for $name {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                use $crate::arena::ArenaKey;
                (self.index(), self.version()).cmp(&(other.index(), other.version()))
            }
        }

        impl std::hash::Hash for $name {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                use $crate::arena::ArenaKey;
                self.index().hash(state);
                self.version().hash(state);
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                use $crate::arena::ArenaKey;
                write!(f, "{}({}v{})", stringify!($name), self.index(), self.version())
            }
        }
    )*};
}
pub(crate) use heap_keys;

/// The mark state of an entry: not marked (a young object, or any object
/// while a full collection marks), marked (it survived a collection, or the
/// current one reached it), or marked and changed since the last collection.
const UNMARKED: u8 = 0;
const MARKED: u8 = 1;
const REMEMBERED: u8 = 2;

/// Which objects a collection frees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Generation {
    /// Only objects allocated since the last collection. Older objects are
    /// marked already, so marking does not follow them; the objects changed
    /// since the last collection are the only old ones that can refer to
    /// young ones, and are traced instead (see [`Arena::trace_remembered`]).
    Young,
    /// Every object no root reaches: the marks are cleared first (see
    /// [`Arena::unmark_all`]).
    All,
}

/// One entry of an [`Arena`].
#[repr(C)]
pub struct Entry<T> {
    /// Odd while `value` holds an object.
    version: u32,
    /// `UNMARKED`, `MARKED` or `REMEMBERED`.
    state: u8,
    value: MaybeUninit<T>,
}

impl<T> Entry<T> {
    #[inline]
    fn occupied(&self) -> bool {
        self.version & 1 == 1
    }
}

/// Storage for one kind of heap object (see the module documentation).
pub(crate) struct Arena<K, T> {
    entries: Vec<Entry<T>>,
    /// Indices of vacant entries; the last is reused first.
    free: Vec<u32>,
    /// Indices of the objects allocated since the last collection.
    young: Vec<u32>,
    /// Indices of the old objects changed since the last collection.
    remembered: Vec<u32>,
    len: usize,
    key: PhantomData<fn() -> K>,
}

impl<K: ArenaKey, T> Default for Arena<K, T> {
    fn default() -> Self {
        Self {
            // The sentinel at index 0: vacant forever.
            entries: vec![Entry {
                version: 0,
                state: UNMARKED,
                value: MaybeUninit::uninit(),
            }],
            free: Vec::new(),
            young: Vec::new(),
            remembered: Vec::new(),
            len: 0,
            key: PhantomData,
        }
    }
}

impl<K: ArenaKey, T> Arena<K, T> {
    #[inline]
    pub(crate) fn insert(&mut self, value: T) -> K {
        self.len += 1;
        if let Some(index) = self.free.pop() {
            self.young.push(index);
            let entry = &mut self.entries[index as usize];
            entry.version |= 1;
            entry.state = UNMARKED;
            entry.value.write(value);
            return K::from_parts(index, entry.version);
        }
        let index = u32::try_from(self.entries.len())
            .ok()
            .filter(|&index| index < u32::MAX)
            .expect("too many heap objects");
        self.young.push(index);
        self.entries.push(Entry {
            version: 1,
            state: UNMARKED,
            value: MaybeUninit::new(value),
        });
        K::from_parts(index, 1)
    }

    /// The entry `key` names, if it still holds the object.
    #[inline]
    fn entry(&self, key: K) -> Option<&Entry<T>> {
        self.entries
            .get(key.index() as usize)
            .filter(|entry| entry.version == key.version())
    }

    #[inline]
    fn entry_mut(&mut self, key: K) -> Option<&mut Entry<T>> {
        self.entries
            .get_mut(key.index() as usize)
            .filter(|entry| entry.version == key.version())
    }

    #[inline]
    pub(crate) fn get(&self, key: K) -> Option<&T> {
        // SAFETY: keys carry odd versions, so a matching entry is occupied.
        self.entry(key)
            .map(|entry| unsafe { entry.value.assume_init_ref() })
    }

    /// The object `key` names, to change. An old object is remembered: it
    /// may come to refer to young objects (the write barrier).
    #[inline]
    pub(crate) fn get_mut(&mut self, key: K) -> Option<&mut T> {
        let index = key.index();
        let entry = self
            .entries
            .get_mut(index as usize)
            .filter(|entry| entry.version == key.version())?;
        if entry.state == MARKED {
            entry.state = REMEMBERED;
            self.remembered.push(index);
        }
        // SAFETY: as in `get`.
        Some(unsafe { entry.value.assume_init_mut() })
    }

    /// [`Self::get_mut`] without the write barrier, for changes that give
    /// the object no new references (an iterator's position).
    #[inline]
    pub(crate) fn get_mut_untracked(&mut self, key: K) -> Option<&mut T> {
        // SAFETY: as in `get`.
        self.entry_mut(key)
            .map(|entry| unsafe { entry.value.assume_init_mut() })
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Every object in the arena.
    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        // SAFETY: occupied entries hold an object.
        self.entries
            .iter()
            .filter(|entry| entry.occupied())
            .map(|entry| unsafe { entry.value.assume_init_ref() })
    }

    /// Mark the object, returning it if it was not already marked.
    #[inline]
    pub(crate) fn mark(&mut self, key: K) -> Option<&T> {
        let entry = self.entry_mut(key)?;
        if entry.state != UNMARKED {
            return None;
        }
        entry.state = MARKED;
        // SAFETY: as in `get`.
        Some(unsafe { entry.value.assume_init_ref() })
    }

    /// Before a collection of the young generation: forget the objects
    /// changed since the last collection, returning them; the collection
    /// must mark the young objects they refer to (see [`Self::remembered`]).
    pub(crate) fn take_remembered(&mut self) -> Vec<u32> {
        for &index in &self.remembered {
            let entry = &mut self.entries[index as usize];
            debug_assert!(entry.occupied() && entry.state == REMEMBERED);
            entry.state = MARKED;
        }
        std::mem::take(&mut self.remembered)
    }

    /// A remembered object, by the index [`Self::take_remembered`] gave.
    pub(crate) fn remembered(&self, index: u32) -> &T {
        let entry = &self.entries[index as usize];
        assert!(entry.occupied(), "a remembered object was freed");
        // SAFETY: the entry is occupied.
        unsafe { entry.value.assume_init_ref() }
    }

    /// Whether `key` names an object that is not marked: a young one,
    /// during a young collection.
    #[inline]
    pub(crate) fn is_unmarked(&self, key: K) -> bool {
        self.entry(key).is_some_and(|entry| entry.state == UNMARKED)
    }

    /// Before a full collection: clear every mark.
    pub(crate) fn unmark_all(&mut self) {
        for entry in &mut self.entries {
            entry.state = UNMARKED;
        }
        self.remembered.clear();
    }

    /// Free the unmarked objects of `generation`; the survivors stay marked
    /// (they are old now). Returns the number of objects freed and their
    /// estimated size.
    pub(crate) fn sweep(
        &mut self,
        generation: Generation,
        mut size: impl FnMut(&T) -> usize,
    ) -> (usize, usize) {
        self.sweep_with_keys(generation, |_, value| size(value))
    }

    /// [`Self::sweep`], also passing the key of each freed object.
    pub(crate) fn sweep_with_keys(
        &mut self,
        generation: Generation,
        mut size: impl FnMut(K, &T) -> usize,
    ) -> (usize, usize) {
        self.sweep_owned(generation, |key, value| size(key, &value))
    }

    /// [`Self::sweep`], handing each freed object to `reclaim`, which may
    /// keep parts of it, and which returns its size.
    pub(crate) fn sweep_owned(
        &mut self,
        generation: Generation,
        reclaim: impl FnMut(K, T) -> usize,
    ) -> (usize, usize) {
        self.sweep_visiting(generation, reclaim, |_| {})
    }

    /// [`Self::sweep_owned`], also handing each object of `generation` that
    /// survives to `survive`, which may change it.
    pub(crate) fn sweep_visiting(
        &mut self,
        generation: Generation,
        mut reclaim: impl FnMut(K, T) -> usize,
        mut survive: impl FnMut(&mut T),
    ) -> (usize, usize) {
        let mut freed = 0;
        let mut freed_bytes = 0;
        let mut free = |index: u32, entry: &mut Entry<T>| {
            if !entry.occupied() {
                return;
            }
            if entry.state != UNMARKED {
                // SAFETY: the entry is occupied.
                survive(unsafe { entry.value.assume_init_mut() });
                return;
            }
            let key = K::from_parts(index, entry.version);
            // SAFETY: the entry is occupied; it is vacant from here on.
            let value = unsafe { entry.value.assume_init_read() };
            entry.version = entry.version.wrapping_add(1);
            freed += 1;
            self.free.push(index);
            freed_bytes += reclaim(key, value);
        };
        match generation {
            Generation::Young => {
                for &index in &self.young {
                    free(index, &mut self.entries[index as usize]);
                }
            }
            Generation::All => {
                for (index, entry) in self.entries.iter_mut().enumerate() {
                    free(index as u32, entry);
                }
            }
        }
        self.young.clear();
        self.len -= freed;
        (freed, freed_bytes)
    }

    /// The entries, for native code to read (see [`layout`]).
    #[cfg(feature = "jit")]
    pub(crate) fn entries(&self) -> *const Vec<Entry<T>> {
        &self.entries
    }
}

impl<K, T> Drop for Arena<K, T> {
    fn drop(&mut self) {
        for entry in &mut self.entries {
            if entry.occupied() {
                // SAFETY: occupied entries hold an object, dropped once here.
                unsafe { entry.value.assume_init_drop() };
            }
        }
    }
}

impl<K: ArenaKey, T: Clone> Clone for Arena<K, T> {
    fn clone(&self) -> Self {
        let entries = self
            .entries
            .iter()
            .map(|entry| Entry {
                version: entry.version,
                state: entry.state,
                value: if entry.occupied() {
                    // SAFETY: occupied entries hold an object.
                    MaybeUninit::new(unsafe { entry.value.assume_init_ref() }.clone())
                } else {
                    MaybeUninit::uninit()
                },
            })
            .collect();
        Self {
            entries,
            free: self.free.clone(),
            young: self.young.clone(),
            remembered: self.remembered.clone(),
            len: self.len,
            key: PhantomData,
        }
    }
}

impl<K, T> std::fmt::Debug for Arena<K, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena").field("len", &self.len).finish()
    }
}

/// Where native code finds things in an arena.
#[cfg(feature = "jit")]
pub mod layout {
    use super::Entry;
    use std::mem::{offset_of, size_of};

    /// The `u32` version of an entry.
    pub const VERSION: i32 = offset_of!(Entry<()>, version) as i32;
    /// The `u8` mark state of an entry, and the state of an old object that
    /// has not been changed since the last collection: native code must not
    /// change such an object in place, but through the runtime, which
    /// remembers it.
    pub const STATE: i32 = offset_of!(Entry<()>, state) as i32;
    pub const UNCHANGED_OLD: u8 = super::MARKED;

    /// The size of an entry holding a `T`, and the offset of the `T`.
    pub const fn entry<T>() -> (i64, i32) {
        (
            size_of::<Entry<T>>() as i64,
            offset_of!(Entry<T>, value) as i32,
        )
    }

    /// Where a `Vec<T>` keeps its buffer pointer and its length.
    #[derive(Debug, Clone, Copy)]
    pub struct VecLayout {
        pub ptr: i32,
        pub len: i32,
        pub cap: i32,
    }

    /// Find the layout of a `Vec<T>` by looking at one: Rust does not fix
    /// it. `sample` makes the elements. `None` if it cannot be told apart.
    pub fn vec<T>(sample: impl Fn() -> T) -> Option<VecLayout> {
        const WORDS: usize = 3;
        if size_of::<Vec<T>>() != WORDS * size_of::<usize>() || size_of::<T>() == 0 {
            return None;
        }
        let mut probe: Vec<T> = Vec::with_capacity(16);
        probe.extend((0..3).map(|_| sample()));
        if probe.capacity() == probe.len() {
            return None;
        }
        // SAFETY: a `Vec` is three words, checked above; they are read as
        // plain integers.
        let words: [usize; WORDS] = unsafe { std::mem::transmute_copy(&probe) };
        let find = |wanted: usize| {
            let mut found = words.iter().enumerate().filter(|&(_, &w)| w == wanted);
            match (found.next(), found.next()) {
                (Some((index, _)), None) => Some((index * size_of::<usize>()) as i32),
                _ => None,
            }
        };
        let layout = VecLayout {
            ptr: find(probe.as_ptr() as usize)?,
            len: find(probe.len())?,
            cap: find(probe.capacity())?,
        };
        // Three different words.
        (layout.ptr != layout.len && layout.len != layout.cap && layout.ptr != layout.cap)
            .then_some(layout)
    }
}

/// The layout of the entries `Vec` of an arena of `T`s.
#[cfg(feature = "jit")]
pub fn entries_layout<T>() -> Option<layout::VecLayout> {
    layout::vec(|| Entry::<T> {
        version: 0,
        state: UNMARKED,
        value: MaybeUninit::uninit(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    heap_keys!(TestKey);

    #[test]
    fn keys_go_stale_when_freed() {
        let mut arena: Arena<TestKey, String> = Arena::default();
        let a = arena.insert("a".into());
        let b = arena.insert("b".into());
        assert_eq!((a.index(), a.version()), (1, 1));
        assert_eq!(b.index(), 2);
        assert!(arena.mark(b).is_some());
        assert_eq!(arena.sweep(Generation::All, |_| 1), (1, 1));
        assert_eq!(arena.get(a), None);
        assert_eq!(arena.get(b).map(String::as_str), Some("b"));
        // The freed entry is reused, under a new version.
        let c = arena.insert("c".into());
        assert_eq!((c.index(), c.version()), (1, 3));
        assert_eq!(arena.get(a), None);
        assert_eq!(arena.get(c).map(String::as_str), Some("c"));
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.get(TestKey::default()), None);
        // A key survives the trip through its bits.
        assert_eq!(c.to_bits(), c.bits());
    }

    #[test]
    fn freed_entries_are_reused_most_recent_first() {
        let mut arena: Arena<TestKey, u32> = Arena::default();
        let keys: Vec<TestKey> = (0..4).map(|i| arena.insert(i)).collect();
        arena.mark(keys[0]);
        arena.sweep(Generation::All, |_| 0);
        assert_eq!(arena.insert(9).index(), keys[3].index());
        assert_eq!(arena.insert(9).index(), keys[2].index());
    }

    #[test]
    fn young_collections_free_only_young_objects() {
        let mut arena: Arena<TestKey, u32> = Arena::default();
        let old = arena.insert(1);
        let dropped = arena.insert(2);
        arena.mark(old);
        assert_eq!(arena.sweep(Generation::Young, |_| 1), (1, 1));
        assert_eq!(arena.get(dropped), None);
        // Unreachable but old: a young collection keeps it.
        let young = arena.insert(3);
        assert_eq!(arena.sweep(Generation::Young, |_| 1), (1, 1));
        assert_eq!(arena.get(old), Some(&1));
        assert_eq!(arena.get(young), None);
        // A full collection frees it.
        arena.unmark_all();
        assert_eq!(arena.sweep(Generation::All, |_| 1), (1, 1));
        assert_eq!(arena.get(old), None);
    }

    #[test]
    fn changed_old_objects_are_remembered_once() {
        let mut arena: Arena<TestKey, u32> = Arena::default();
        let key = arena.insert(1);
        arena.mark(key);
        arena.sweep(Generation::Young, |_| 0);
        *arena.get_mut(key).unwrap() = 2;
        *arena.get_mut(key).unwrap() = 3;
        let remembered = arena.take_remembered();
        assert_eq!(remembered, [key.index()]);
        assert_eq!(*arena.remembered(remembered[0]), 3);
        assert!(arena.take_remembered().is_empty());
        // Young objects are not remembered.
        let young = arena.insert(4);
        *arena.get_mut(young).unwrap() = 5;
        assert!(arena.take_remembered().is_empty());
        assert!(arena.is_unmarked(young) && !arena.is_unmarked(key));
    }

    #[cfg(feature = "jit")]
    #[test]
    fn vec_layout_is_found() {
        let layout = layout::vec(|| 7u64).expect("layout");
        let v = vec![1u64, 2, 3, 4];
        // SAFETY: reading the words of a live `Vec`.
        let base = (&v as *const Vec<u64>).cast::<u8>();
        unsafe {
            assert_eq!(
                *base.add(layout.ptr as usize).cast::<*const u64>(),
                v.as_ptr()
            );
            assert_eq!(*base.add(layout.len as usize).cast::<usize>(), 4);
            assert_eq!(*base.add(layout.cap as usize).cast::<usize>(), v.capacity());
        }
    }
}
