//! Garbage collection policy and size accounting for the Walrus heap.
//!
//! The collector itself (mark and sweep) lives in [`crate::arenas`], next to
//! the storage it walks. This module decides *when* to collect and keeps the
//! statistics that `std/core` exposes.
//!
//! The heap has two generations (see `arena::Generation`). A collection runs
//! once a number of objects, or of bytes, has been allocated since the last
//! one: the young generation, whose size is fixed. It frees only those of
//! them that are no longer reachable, and its cost follows how many of them
//! survive, not the size of the heap. Survivors are old; once the old
//! generation has grown by as much as it held after the last full
//! collection, the next collection is a full one, so the total work of full
//! collections stays proportional to the allocation volume.

use std::mem::size_of;
use std::sync::OnceLock;

use crate::arena::Generation;
use crate::value::Value;

/// Allocations between collections: the size of the young generation.
pub const DEFAULT_ALLOCATION_THRESHOLD: usize = 4 * 1024;

/// Estimated bytes allocated between collections (4 MiB).
pub const DEFAULT_MEMORY_THRESHOLD: usize = 4 * 1024 * 1024;

/// How much the old generation may grow, relative to the live data left
/// after a full collection, before the next full collection.
const OLD_GROWTH_FACTOR: usize = 1;

/// The allocation trigger a heap starts with: `WALRUS_GC_THRESHOLD` if set
/// (a small one collects often, to test the collector), else the default.
fn initial_allocation_threshold() -> usize {
    static THRESHOLD: OnceLock<usize> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("WALRUS_GC_THRESHOLD")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|&threshold| threshold > 0)
            .unwrap_or(DEFAULT_ALLOCATION_THRESHOLD)
    })
}

/// Whether to check after each collection that no object refers to a freed
/// one (`WALRUS_GC_VERIFY=1`), which a missed write barrier would cause.
pub fn verify_heap() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| std::env::var_os("WALRUS_GC_VERIFY").is_some_and(|v| v != "0"))
}

const VALUE_SIZE: usize = size_of::<Value>();

/// Estimated footprint of a list with the given capacity.
pub fn estimate_list_size(capacity: usize) -> usize {
    size_of::<Vec<Value>>() + capacity * VALUE_SIZE
}

/// Estimated footprint of a tuple with the given length.
pub fn estimate_tuple_size(len: usize) -> usize {
    size_of::<Vec<Value>>() + len * VALUE_SIZE
}

/// Estimated footprint of a dictionary with the given number of entries.
pub fn estimate_dict_size(len: usize) -> usize {
    // Key, value and roughly one control word of bucket overhead per entry.
    size_of::<rustc_hash::FxHashMap<Value, Value>>() + len * (2 * VALUE_SIZE + 8)
}

/// Estimated footprint of a string with the given byte length.
pub fn estimate_string_size(len: usize) -> usize {
    len + 2 * size_of::<usize>()
}

/// Estimated footprint of a function object.
pub fn estimate_function_size(capture_count: usize) -> usize {
    128 + capture_count * size_of::<usize>()
}

/// Estimated footprint of an async task holding `value_count` values.
pub fn estimate_task_size(value_count: usize) -> usize {
    48 + value_count * VALUE_SIZE
}

/// Estimated footprint of a struct instance with `field_count` fields.
pub fn estimate_struct_instance_size(field_count: usize) -> usize {
    16 + estimate_dict_size(field_count)
}

/// Estimated footprint of a struct definition with `method_count` methods.
pub fn estimate_struct_def_size(method_count: usize) -> usize {
    64 + method_count * 128
}

/// Estimated footprint of a range object.
pub const RANGE_SIZE: usize = 32;

/// Estimated footprint of an iterator object.
pub const ITERATOR_SIZE: usize = 64;

/// What a collection found and did, for [`GcPolicy::finish_collection`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CollectionWork {
    /// Objects left, all of them old now.
    pub live_objects: usize,
    /// The estimated size of the objects marked: for a young collection,
    /// those it made old.
    pub marked_bytes: usize,
    pub freed_bytes: usize,
    /// Values of changed old objects that a young collection looked at.
    pub rescanned: usize,
}

/// Allocation accounting and trigger policy for one heap.
#[derive(Debug, Clone)]
pub struct GcPolicy {
    /// The allocation trigger, which the user can set.
    min_allocations: usize,
    /// The byte trigger.
    min_bytes: usize,
    /// Allocations since the last collection.
    allocations: usize,
    /// Estimated bytes allocated since the last collection.
    bytes: usize,
    /// Allocation count at which the next collection runs.
    next_allocations: usize,
    /// Estimated byte count at which the next collection runs.
    next_bytes: usize,
    /// The old generation: the number of objects that survived the last
    /// collection, and their estimated size.
    old_objects: usize,
    old_bytes: usize,
    /// The old generation's size at which the next collection is full.
    next_full_objects: usize,
    next_full_bytes: usize,
    /// Estimated bytes freed over the lifetime of the heap.
    total_bytes_freed: usize,
    /// Number of completed collections, and how many of them were full.
    total_collections: usize,
    full_collections: usize,
}

/// Offsets of the counters [`GcPolicy::should_collect`] compares, for native
/// code that checks them inline.
#[cfg(feature = "jit")]
pub mod policy_offset {
    use super::GcPolicy;
    use std::mem::offset_of;

    pub const ALLOCATIONS: i32 = offset_of!(GcPolicy, allocations) as i32;
    pub const NEXT_ALLOCATIONS: i32 = offset_of!(GcPolicy, next_allocations) as i32;
    pub const BYTES: i32 = offset_of!(GcPolicy, bytes) as i32;
    pub const NEXT_BYTES: i32 = offset_of!(GcPolicy, next_bytes) as i32;
}

impl Default for GcPolicy {
    fn default() -> Self {
        let threshold = initial_allocation_threshold();
        Self {
            min_allocations: threshold,
            min_bytes: DEFAULT_MEMORY_THRESHOLD,
            allocations: 0,
            bytes: 0,
            next_allocations: threshold,
            next_bytes: DEFAULT_MEMORY_THRESHOLD,
            old_objects: 0,
            old_bytes: 0,
            next_full_objects: threshold,
            next_full_bytes: DEFAULT_MEMORY_THRESHOLD,
            total_bytes_freed: 0,
            total_collections: 0,
            full_collections: 0,
        }
    }
}

impl GcPolicy {
    /// Account for a new allocation of roughly `bytes` bytes.
    #[inline]
    pub fn record_allocation(&mut self, bytes: usize) {
        self.allocations += 1;
        self.bytes += bytes;
    }

    /// Account for an object that grew by roughly `bytes` bytes, so that
    /// garbage which grew after it was allocated still brings on a
    /// collection.
    #[inline]
    pub fn record_growth(&mut self, bytes: usize) {
        self.bytes += bytes;
    }

    /// Whether enough has been allocated since the last collection to run one.
    #[inline]
    pub fn should_collect(&self) -> bool {
        self.allocations >= self.next_allocations || self.bytes >= self.next_bytes
    }

    /// Whether the collection that is due should be a full one: the old
    /// generation has grown enough since the last.
    pub fn full_collection_due(&self) -> bool {
        self.old_objects >= self.next_full_objects || self.old_bytes >= self.next_full_bytes
    }

    /// Reset the counters after a collection of `generation` and schedule
    /// the next ones.
    ///
    /// A young collection looks at every value of the old objects changed
    /// since the last one: one large list that keeps changing would make
    /// each young collection as costly as its length. The next one is put
    /// off until as many objects have been allocated, which keeps the work
    /// per allocation bounded.
    pub(crate) fn finish_collection(&mut self, generation: Generation, work: CollectionWork) {
        let CollectionWork {
            live_objects,
            marked_bytes,
            freed_bytes,
            rescanned,
        } = work;
        self.allocations = 0;
        self.bytes = 0;
        let scale = rescanned.div_ceil(self.min_allocations.max(1)).max(1);
        self.next_allocations = self.min_allocations.saturating_mul(scale);
        self.next_bytes = self.min_bytes.saturating_mul(scale);
        self.total_bytes_freed += freed_bytes;
        self.total_collections += 1;
        self.old_objects = live_objects;
        match generation {
            Generation::Young => self.old_bytes += marked_bytes,
            Generation::All => {
                self.full_collections += 1;
                self.old_bytes = marked_bytes;
                let growth = OLD_GROWTH_FACTOR + 1;
                self.next_full_objects = self
                    .min_allocations
                    .max(live_objects.saturating_mul(growth));
                self.next_full_bytes = self.min_bytes.max(marked_bytes.saturating_mul(growth));
            }
        }
    }

    /// Set the minimum allocation trigger, returning the previous value.
    pub fn set_allocation_threshold(&mut self, threshold: usize) -> usize {
        let previous = self.min_allocations;
        self.min_allocations = threshold;
        self.next_allocations = threshold;
        previous
    }

    pub fn allocation_threshold(&self) -> usize {
        self.min_allocations
    }

    pub fn memory_threshold(&self) -> usize {
        self.min_bytes
    }

    pub fn allocation_count(&self) -> usize {
        self.allocations
    }

    pub fn bytes_allocated(&self) -> usize {
        self.bytes
    }

    pub fn total_bytes_freed(&self) -> usize {
        self.total_bytes_freed
    }

    pub fn total_collections(&self) -> usize {
        self.total_collections
    }

    pub fn full_collections(&self) -> usize {
        self.full_collections
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(live_objects: usize, marked_bytes: usize) -> CollectionWork {
        CollectionWork {
            live_objects,
            marked_bytes,
            freed_bytes: 0,
            rescanned: 0,
        }
    }

    #[test]
    fn full_collections_follow_old_generation_growth() {
        let mut policy = GcPolicy::default();
        for _ in 0..DEFAULT_ALLOCATION_THRESHOLD - 1 {
            policy.record_allocation(1);
        }
        assert!(!policy.should_collect());
        policy.record_allocation(1);
        assert!(policy.should_collect());

        // Survivors of young collections make the old generation grow,
        // until it has doubled since the last full collection.
        policy.finish_collection(Generation::All, work(40_000, 1024));
        assert!(!policy.full_collection_due());
        policy.finish_collection(Generation::Young, work(60_000, 1024));
        assert!(!policy.full_collection_due());
        policy.finish_collection(Generation::Young, work(80_000, 1024));
        assert!(policy.full_collection_due());
        policy.finish_collection(Generation::All, work(50_000, 2048));
        assert!(!policy.full_collection_due());
        assert_eq!(policy.full_collections(), 2);
    }

    #[test]
    fn rescanning_defers_young_collections() {
        let mut policy = GcPolicy::default();
        let rescanned = 10 * DEFAULT_ALLOCATION_THRESHOLD;
        policy.finish_collection(
            Generation::Young,
            CollectionWork {
                rescanned,
                ..work(0, 0)
            },
        );
        for _ in 0..rescanned - 1 {
            policy.record_allocation(1);
        }
        assert!(!policy.should_collect());
        policy.record_allocation(1);
        assert!(policy.should_collect());
    }

    #[test]
    fn threshold_override_applies_immediately() {
        let mut policy = GcPolicy::default();
        assert_eq!(
            policy.set_allocation_threshold(4),
            DEFAULT_ALLOCATION_THRESHOLD
        );
        for _ in 0..4 {
            policy.record_allocation(1);
        }
        assert!(policy.should_collect());
    }
}
