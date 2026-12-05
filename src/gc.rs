//! Garbage collection policy and size accounting for the Walrus heap.
//!
//! The collector itself (mark and sweep) lives in [`crate::arenas`], next to
//! the storage it walks. This module decides *when* to collect and keeps the
//! statistics that `std/core` exposes.
//!
//! Collections are triggered by allocation volume. After each collection the
//! next trigger point is scaled to the amount of live data, so a program with a
//! large live heap does not pay for a full trace every few allocations: the
//! total tracing work stays proportional to the allocation volume.

use std::mem::size_of;

use crate::value::Value;

/// Minimum number of allocations between collections.
pub const DEFAULT_ALLOCATION_THRESHOLD: usize = 1024;

/// Minimum estimated bytes allocated between collections (4 MiB).
pub const DEFAULT_MEMORY_THRESHOLD: usize = 4 * 1024 * 1024;

/// How much the heap may grow, relative to the live data left after a
/// collection, before the next collection is triggered.
const HEAP_GROWTH_FACTOR: usize = 1;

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

/// Allocation accounting and trigger policy for one heap.
#[derive(Debug, Clone)]
pub struct GcPolicy {
    /// User-configurable lower bound for the allocation trigger.
    min_allocations: usize,
    /// Lower bound for the byte trigger.
    min_bytes: usize,
    /// Allocations since the last collection.
    allocations: usize,
    /// Estimated bytes allocated since the last collection.
    bytes: usize,
    /// Allocation count at which the next collection runs.
    next_allocations: usize,
    /// Estimated byte count at which the next collection runs.
    next_bytes: usize,
    /// Estimated bytes freed over the lifetime of the heap.
    total_bytes_freed: usize,
    /// Number of completed collections.
    total_collections: usize,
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
        Self {
            min_allocations: DEFAULT_ALLOCATION_THRESHOLD,
            min_bytes: DEFAULT_MEMORY_THRESHOLD,
            allocations: 0,
            bytes: 0,
            next_allocations: DEFAULT_ALLOCATION_THRESHOLD,
            next_bytes: DEFAULT_MEMORY_THRESHOLD,
            total_bytes_freed: 0,
            total_collections: 0,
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

    /// Whether enough has been allocated since the last collection to run one.
    #[inline]
    pub fn should_collect(&self) -> bool {
        self.allocations >= self.next_allocations || self.bytes >= self.next_bytes
    }

    /// Reset the counters after a collection and schedule the next one.
    pub fn finish_collection(&mut self, live_objects: usize, live_bytes: usize, freed: usize) {
        self.allocations = 0;
        self.bytes = 0;
        self.total_bytes_freed += freed;
        self.total_collections += 1;
        self.next_allocations = self
            .min_allocations
            .max(live_objects.saturating_mul(HEAP_GROWTH_FACTOR));
        self.next_bytes = self
            .min_bytes
            .max(live_bytes.saturating_mul(HEAP_GROWTH_FACTOR));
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigger_scales_with_live_data() {
        let mut policy = GcPolicy::default();
        for _ in 0..DEFAULT_ALLOCATION_THRESHOLD - 1 {
            policy.record_allocation(1);
        }
        assert!(!policy.should_collect());
        policy.record_allocation(1);
        assert!(policy.should_collect());

        policy.finish_collection(10_000, 1024, 0);
        for _ in 0..DEFAULT_ALLOCATION_THRESHOLD {
            policy.record_allocation(1);
        }
        assert!(
            !policy.should_collect(),
            "a large live heap should defer the next collection"
        );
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
