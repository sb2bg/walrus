//! The garbage-collected heap.
//!
//! Every heap object lives in a typed [`Arena`] and is referenced from
//! [`Value`]s by a generational key. The heap is owned by the VM that runs the
//! program, so all access is checked by the borrow checker; there is no global
//! or thread-local state.
//!
//! Collection is a precise, generational, non-moving mark-and-sweep. The
//! caller supplies the complete root set (see
//! [`crate::vm::VM::collect_roots`]); marking uses an explicit work list, so
//! arbitrarily deep object graphs cannot overflow the native stack. Most
//! collections free only the objects allocated since the last one (see
//! [`Generation`]); the policy in [`crate::gc`] decides when to collect, and
//! when to collect everything.

use std::collections::VecDeque;
use std::fmt::Write as _;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::WalrusResult;
use crate::arena::heap_keys;
pub(crate) use crate::arena::{Arena, Generation};
use crate::error::WalrusError;
use crate::function::{VmModuleBinding, WalrusFunction};
use crate::gc::{
    CollectionWork, GcPolicy, ITERATOR_SIZE, RANGE_SIZE, estimate_dict_size,
    estimate_function_size, estimate_list_size, estimate_string_size, estimate_struct_def_size,
    estimate_struct_instance_size, estimate_task_size, estimate_tuple_size,
};
use crate::iter::{CollectionIter, CollectionSource, DictIter, RangeIter, StrIter, ValueIter};
use crate::range::RangeValue;
use crate::string_table::{Interned, StringTable};
use crate::structs::{StructDefinition, StructInstance};
use crate::value::{AsyncTask, F64, Value};

heap_keys!(
    ListKey,
    DictKey,
    FuncKey,
    TupleKey,
    IterKey,
    TaskKey,
    StructDefKey,
    StructInstKey,
    StringKey,
    ChannelKey,
    RangeKey,
);

/// Maximum nesting depth followed when printing or comparing values. Deeper
/// structures produce an error instead of exhausting the native stack.
const MAX_VALUE_DEPTH: usize = 1_000;

/// A user-facing channel created by `asyncx.channel()`.
#[derive(Debug, Clone, Default)]
pub struct UserChannel {
    buffer: VecDeque<Value>,
    closed: bool,
}

/// Modules that have been loaded into this heap, keyed by resolved path.
/// Cached modules are GC roots for as long as the heap lives.
#[derive(Debug, Clone, Default)]
struct ModuleRegistry {
    loaded: FxHashMap<String, Value>,
    loading: FxHashSet<String>,
}

/// The key under which a module's dict holds the list of its values; no
/// member can have it as its name.
const MODULE_VALUES: Value = Value::Void;

pub enum HeapValue<'a> {
    List(Vec<Value>),
    Tuple(&'a [Value]),
    Dict(FxHashMap<Value, Value>),
    /// A module: its values (for a module written in Walrus, its globals,
    /// in the order its code numbers them) and the slot of each name it
    /// exports. See [`ValueHolder::module_get`].
    Module(Vec<Value>, Vec<(StringKey, u32)>),
    Function(WalrusFunction),
    String(&'a str),
    Iter(ValueIter),
    Task(AsyncTask),
    StructDef(StructDefinition),
    StructInst(StructInstance),
}

/// The Walrus heap: typed arenas, the string intern table and GC bookkeeping.
#[derive(Debug, Clone, Default)]
pub struct ValueHolder {
    dicts: Arena<DictKey, FxHashMap<Value, Value>>,
    lists: Arena<ListKey, Vec<Value>>,
    tuples: Arena<TupleKey, Vec<Value>>,
    /// Every string is interned, so string equality and hashing operate on
    /// keys.
    strings: StringTable,
    ranges: Arena<RangeKey, RangeValue>,
    /// Ranges are interned like strings, so equal ranges share a key and
    /// `Value` equality and hashing never need the heap.
    range_intern: FxHashMap<RangeValue, RangeKey>,
    functions: Arena<FuncKey, WalrusFunction>,
    iterators: Arena<IterKey, ValueIter>,
    tasks: Arena<TaskKey, AsyncTask>,
    struct_defs: Arena<StructDefKey, StructDefinition>,
    struct_instances: Arena<StructInstKey, StructInstance>,
    channels: Arena<ChannelKey, UserChannel>,
    modules: ModuleRegistry,
    gc: GcPolicy,
    /// The value buffers of freed tuples and struct instances.
    buffers: ValueBuffers,
}

/// Small value buffers (`Vec<Value>`s with room for a few values) of freed
/// objects, by capacity, for new objects to reuse instead of allocating:
/// programs make and drop small tuples and struct instances at a high rate.
#[derive(Debug, Clone, Default)]
struct ValueBuffers {
    free: [Vec<Vec<Value>>; ValueBuffers::MAX_CAPACITY + 1],
}

impl ValueBuffers {
    /// The largest capacity kept.
    const MAX_CAPACITY: usize = 8;
    /// The most buffers kept of each capacity.
    const MAX_KEPT: usize = 4096;

    /// An empty buffer with room for exactly `capacity` values.
    #[inline]
    fn take(&mut self, capacity: usize) -> Vec<Value> {
        self.free
            .get_mut(capacity)
            .and_then(Vec::pop)
            .unwrap_or_else(|| Vec::with_capacity(capacity))
    }

    /// Keep `buffer` for reuse, if it is small and there is room.
    #[inline]
    fn give(&mut self, mut buffer: Vec<Value>) {
        let capacity = buffer.capacity();
        if let Some(kept) = self.free.get_mut(capacity)
            && capacity > 0
            && kept.len() < Self::MAX_KEPT
        {
            buffer.clear();
            kept.push(buffer);
        }
    }
}

impl ValueHolder {
    pub fn new() -> Self {
        Self::default()
    }

    // ------------------------------------------------------------------
    // Allocation
    // ------------------------------------------------------------------

    pub fn push(&mut self, value: HeapValue) -> Value {
        match value {
            HeapValue::List(list) => {
                self.gc
                    .record_allocation(estimate_list_size(list.capacity()));
                Value::List(self.lists.insert(list))
            }
            HeapValue::Tuple(tuple) => {
                self.gc.record_allocation(estimate_tuple_size(tuple.len()));
                let mut items = self.buffers.take(tuple.len());
                items.extend_from_slice(tuple);
                Value::Tuple(self.tuples.insert(items))
            }
            HeapValue::Dict(dict) => {
                self.gc.record_allocation(estimate_dict_size(dict.len()));
                Value::Dict(self.dicts.insert(dict))
            }
            HeapValue::Module(values, names) => {
                self.gc
                    .record_allocation(estimate_list_size(values.capacity()));
                let values = self.lists.insert(values);
                let mut dict = FxHashMap::default();
                dict.insert(MODULE_VALUES, Value::List(values));
                for (name, slot) in names {
                    dict.insert(Value::String(name), Value::Int(i64::from(slot)));
                }
                self.gc.record_allocation(estimate_dict_size(dict.len()));
                Value::Module(self.dicts.insert(dict))
            }
            HeapValue::Function(func) => Value::Function(self.alloc_function(func)),
            HeapValue::String(string) => Value::String(self.intern(string)),
            HeapValue::Iter(iter) => {
                self.gc.record_allocation(ITERATOR_SIZE);
                Value::Iter(self.iterators.insert(iter))
            }
            HeapValue::Task(task) => {
                self.gc.record_allocation(task_size(&task));
                Value::Task(self.tasks.insert(task))
            }
            HeapValue::StructDef(def) => {
                self.gc
                    .record_allocation(estimate_struct_def_size(def.methods().len()));
                Value::StructDef(self.struct_defs.insert(def))
            }
            HeapValue::StructInst(inst) => Value::StructInst(self.alloc_struct_instance(inst)),
        }
    }

    /// A new instance of struct definition `key` whose `field_init` fields
    /// are `values`, or `None` if it has no `field_init` taking as many.
    pub fn construct_struct(
        &mut self,
        key: StructDefKey,
        values: &[Value],
    ) -> WalrusResult<Option<StructInstKey>> {
        let def = Self::check(self.struct_defs.get(key))?;
        let Some(capacity) = def.init_capacity(values.len()) else {
            return Ok(None);
        };
        let buffer = self.buffers.take(capacity);
        let Some(instance) = def.construct(key, values, buffer) else {
            return Ok(None);
        };
        Ok(Some(self.alloc_struct_instance(instance)))
    }

    #[inline]
    pub fn alloc_struct_instance(&mut self, instance: StructInstance) -> StructInstKey {
        self.gc
            .record_allocation(estimate_struct_instance_size(instance.field_count()));
        self.struct_instances.insert(instance)
    }

    pub fn alloc_function(&mut self, function: WalrusFunction) -> FuncKey {
        self.gc.record_allocation(function_size(&function));
        self.functions.insert(function)
    }

    /// Allocate a single-slot cell holding a captured local.
    pub fn alloc_cell(&mut self, value: Value) -> ListKey {
        self.gc.record_allocation(estimate_list_size(1));
        self.lists.insert(vec![value])
    }

    /// Intern a string, returning the existing key when the contents are
    /// already on the heap.
    pub fn intern(&mut self, text: &str) -> StringKey {
        let interned = self.strings.intern(text);
        self.record_string(interned)
    }

    /// Intern `range` (in bytes, on character boundaries) of the string
    /// `key`.
    pub fn intern_substring(
        &mut self,
        key: StringKey,
        range: std::ops::Range<usize>,
    ) -> WalrusResult<StringKey> {
        let interned = Self::check(self.strings.intern_substring(key, range))?;
        Ok(self.record_string(interned))
    }

    /// Intern the concatenation of two strings.
    pub fn concat_strings(&mut self, left: StringKey, right: StringKey) -> WalrusResult<StringKey> {
        let interned = Self::check(self.strings.concat(left, right))?;
        Ok(self.record_string(interned))
    }

    fn record_string(&mut self, interned: Interned) -> StringKey {
        if interned.is_new {
            let len = self.strings.footprint(interned.key).unwrap_or(0);
            self.gc.record_allocation(estimate_string_size(len));
        }
        interned.key
    }

    /// Intern a range, returning the existing key for an equal range.
    pub fn alloc_range(&mut self, range: RangeValue) -> Value {
        if let Some(&key) = self.range_intern.get(&range) {
            return Value::Range(key);
        }
        self.gc.record_allocation(RANGE_SIZE);
        let key = self.ranges.insert(range);
        self.range_intern.insert(range, key);
        Value::Range(key)
    }

    /// Look up an already interned string without allocating.
    pub fn lookup_interned(&self, text: &str) -> Option<StringKey> {
        self.strings.lookup(text)
    }

    // ------------------------------------------------------------------
    // Access
    // ------------------------------------------------------------------

    fn check<T>(result: Option<T>) -> WalrusResult<T> {
        // Keys are only invalidated by the collector, which only frees
        // unreachable objects, so reaching this is an interpreter bug.
        result.ok_or_else(|| {
            Box::new(WalrusError::UnknownError {
                message: "Attempt to access released memory".into(),
            })
        })
    }

    pub fn get_dict(&self, key: DictKey) -> WalrusResult<&FxHashMap<Value, Value>> {
        Self::check(self.dicts.get(key))
    }

    pub fn get_mut_dict(&mut self, key: DictKey) -> WalrusResult<&mut FxHashMap<Value, Value>> {
        Self::check(self.dicts.get_mut(key))
    }

    /// Set `dict[key] = value`, accounting for the table's growth.
    pub fn dict_insert(&mut self, dict: DictKey, key: Value, value: Value) -> WalrusResult<()> {
        let entries = self.get_mut_dict(dict)?;
        let before = entries.capacity();
        entries.insert(key, value);
        let after = entries.capacity();
        if after > before {
            self.gc
                .record_growth(estimate_dict_size(after) - estimate_dict_size(before));
        }
        Ok(())
    }

    /// Push `value` onto a list, accounting for its growth.
    /// Count a list's buffer growing from `before` to `after` values towards
    /// the next collection.
    pub fn record_list_growth(&mut self, before: usize, after: usize) {
        if after > before {
            self.gc
                .record_growth(estimate_list_size(after) - estimate_list_size(before));
        }
    }

    pub fn list_push(&mut self, list: ListKey, value: Value) -> WalrusResult<()> {
        let items = self.get_mut_list(list)?;
        let before = items.capacity();
        items.push(value);
        let after = items.capacity();
        if after > before {
            self.gc
                .record_growth(estimate_list_size(after) - estimate_list_size(before));
        }
        Ok(())
    }

    // A module is a dict from each exported name to its slot, plus an entry
    // under `MODULE_VALUES` for the list of values. Code in the module reads
    // and writes its globals in that list in place, by index; everyone else
    // finds them by name.

    /// The list of a module's values.
    pub fn module_values(&self, key: DictKey) -> WalrusResult<ListKey> {
        match Self::check(self.dicts.get(key))?.get(&MODULE_VALUES) {
            Some(&Value::List(values)) => Ok(values),
            _ => Err(Box::new(WalrusError::GenericError {
                message: "a module without values".to_string(),
            })),
        }
    }

    /// The slot of the member `name` of a module.
    pub fn module_slot(&self, key: DictKey, name: Value) -> WalrusResult<Option<usize>> {
        if name == MODULE_VALUES {
            return Ok(None);
        }
        Ok(match Self::check(self.dicts.get(key))?.get(&name) {
            Some(&Value::Int(slot)) => Some(slot as usize),
            _ => None,
        })
    }

    /// The member `name` of a module, if it exports one.
    pub fn module_get(&self, key: DictKey, name: Value) -> WalrusResult<Option<Value>> {
        let Some(slot) = self.module_slot(key, name)? else {
            return Ok(None);
        };
        let values = self.get_list(self.module_values(key)?)?;
        Ok(values.get(slot).copied())
    }

    /// A module's exported members, as `(name, value)`.
    pub fn module_members(&self, key: DictKey) -> WalrusResult<Vec<(Value, Value)>> {
        let names = Self::check(self.dicts.get(key))?;
        let values = self.get_list(self.module_values(key)?)?;
        Ok(names
            .iter()
            .filter_map(|(&name, &slot)| match slot {
                Value::Int(slot) if name != MODULE_VALUES => Some((
                    name,
                    values.get(slot as usize).copied().unwrap_or(Value::Void),
                )),
                _ => None,
            })
            .collect())
    }

    /// How many members a module exports.
    pub fn module_len(&self, key: DictKey) -> WalrusResult<usize> {
        Ok(Self::check(self.dicts.get(key))?.len().saturating_sub(1))
    }

    /// Store `value` in slot `slot` of a module, which grows to have it,
    /// and export it as `name` if it has one and nothing has that name.
    pub fn module_store(
        &mut self,
        key: DictKey,
        slot: usize,
        name: Option<StringKey>,
        value: Value,
    ) -> WalrusResult<()> {
        let values = self.module_values(key)?;
        let list = Self::check(self.lists.get_mut(values))?;
        if slot >= list.len() {
            list.resize(slot + 1, Value::Void);
        }
        list[slot] = value;
        if let Some(name) = name {
            let names = Self::check(self.dicts.get_mut(key))?;
            names
                .entry(Value::String(name))
                .or_insert(Value::Int(slot as i64));
        }
        Ok(())
    }

    /// Stop exporting `name` from a module; its code still has the value.
    pub fn module_unexport(&mut self, key: DictKey, name: StringKey) -> WalrusResult<()> {
        Self::check(self.dicts.get_mut(key))?.remove(&Value::String(name));
        Ok(())
    }

    pub fn get_list(&self, key: ListKey) -> WalrusResult<&Vec<Value>> {
        Self::check(self.lists.get(key))
    }

    pub fn get_mut_list(&mut self, key: ListKey) -> WalrusResult<&mut Vec<Value>> {
        Self::check(self.lists.get_mut(key))
    }

    pub fn get_tuple(&self, key: TupleKey) -> WalrusResult<&Vec<Value>> {
        Self::check(self.tuples.get(key))
    }

    pub fn get_string(&self, key: StringKey) -> WalrusResult<&str> {
        Self::check(self.strings.get(key))
    }

    /// A string and its length in characters, which equals its length in
    /// bytes exactly when it is ASCII.
    #[inline]
    pub fn get_string_chars(&self, key: StringKey) -> WalrusResult<(&str, usize)> {
        Self::check(self.strings.get_with_chars(key))
    }

    pub fn get_range(&self, key: RangeKey) -> WalrusResult<RangeValue> {
        Self::check(self.ranges.get(key).copied())
    }

    #[inline]
    pub fn get_function(&self, key: FuncKey) -> WalrusResult<&WalrusFunction> {
        Self::check(self.functions.get(key))
    }

    pub fn get_iter(&self, key: IterKey) -> WalrusResult<&ValueIter> {
        Self::check(self.iterators.get(key))
    }

    pub fn get_task(&self, key: TaskKey) -> WalrusResult<&AsyncTask> {
        Self::check(self.tasks.get(key))
    }

    pub fn get_mut_task(&mut self, key: TaskKey) -> WalrusResult<&mut AsyncTask> {
        Self::check(self.tasks.get_mut(key))
    }

    #[inline]
    pub fn get_struct_def(&self, key: StructDefKey) -> WalrusResult<&StructDefinition> {
        Self::check(self.struct_defs.get(key))
    }

    pub fn get_struct_inst(&self, key: StructInstKey) -> WalrusResult<&StructInstance> {
        Self::check(self.struct_instances.get(key))
    }

    pub fn get_mut_struct_inst(&mut self, key: StructInstKey) -> WalrusResult<&mut StructInstance> {
        Self::check(self.struct_instances.get_mut(key))
    }

    /// Read the value held by a closure cell.
    #[inline]
    pub fn read_cell(&self, key: ListKey) -> WalrusResult<Value> {
        Ok(self.get_list(key)?.first().copied().unwrap_or(Value::Void))
    }

    /// Overwrite the value held by a closure cell.
    #[inline]
    pub fn write_cell(&mut self, key: ListKey, value: Value) -> WalrusResult<()> {
        let cell = self.get_mut_list(key)?;
        match cell.first_mut() {
            Some(slot) => *slot = value,
            None => cell.push(value),
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Iterators
    // ------------------------------------------------------------------

    pub fn value_to_iter(&mut self, value: Value) -> WalrusResult<Value> {
        let iter = match value {
            Value::List(list) => ValueIter::Collection(CollectionIter::from_list(list)),
            Value::Tuple(tuple) => ValueIter::Collection(CollectionIter::from_tuple(tuple)),
            Value::Dict(dict) => ValueIter::Dict(DictIter::new(dict, self.get_dict(dict)?)),
            Value::String(string) => ValueIter::Str(StrIter::new(string)),
            Value::Range(range) => ValueIter::Range(RangeIter::new(self.get_range(range)?)),
            Value::Iter(iter) => return Ok(Value::Iter(iter)),
            other => {
                return Err(Box::new(WalrusError::GenericError {
                    message: format!("Type '{}' is not iterable", other.get_type()),
                }));
            }
        };
        Ok(self.push(HeapValue::Iter(iter)))
    }

    /// Advance an iterator, returning `None` once it is exhausted.
    pub fn iter_next(&mut self, key: IterKey) -> WalrusResult<Option<Value>> {
        // Advancing an iterator gives it no new references.
        let iter = Self::check(self.iterators.get_mut_untracked(key))?;
        match iter {
            ValueIter::Range(range) => Ok(range.next().map(Value::Int)),
            ValueIter::Collection(collection) => {
                let items = match collection.source {
                    CollectionSource::List(list) => Self::check(self.lists.get(list))?,
                    CollectionSource::Tuple(tuple) => Self::check(self.tuples.get(tuple))?,
                };
                Ok(collection.next(items))
            }
            ValueIter::Dict(dict_iter) => {
                let dict = Self::check(self.dicts.get(dict_iter.dict))?;
                let Some((key, value)) = dict_iter.next_entry(dict) else {
                    return Ok(None);
                };
                Ok(Some(self.push(HeapValue::Tuple(&[key, value]))))
            }
            ValueIter::Str(str_iter) => {
                let text = Self::check(self.strings.get(str_iter.string))?;
                let Some(ch) = str_iter.next_char(text) else {
                    return Ok(None);
                };
                let mut buf = [0u8; 4];
                Ok(Some(Value::String(self.intern(ch.encode_utf8(&mut buf)))))
            }
        }
    }

    // ------------------------------------------------------------------
    // Channels
    // ------------------------------------------------------------------

    /// Create a channel and return its `(sender, receiver)` endpoints.
    pub fn create_channel(&mut self) -> (Value, Value) {
        self.gc.record_allocation(estimate_list_size(0));
        let key = self.channels.insert(UserChannel::default());
        (Value::Sender(key), Value::Receiver(key))
    }

    /// Buffer a value. Returns `false` if the channel is closed.
    pub fn channel_send(&mut self, key: ChannelKey, value: Value) -> WalrusResult<bool> {
        let channel = Self::check(self.channels.get_mut(key))?;
        if channel.closed {
            return Ok(false);
        }
        channel.buffer.push_back(value);
        Ok(true)
    }

    /// Take the next buffered value, if any.
    pub fn channel_try_recv(&mut self, key: ChannelKey) -> WalrusResult<Option<Value>> {
        Ok(Self::check(self.channels.get_mut(key))?.buffer.pop_front())
    }

    pub fn channel_is_closed(&self, key: ChannelKey) -> WalrusResult<bool> {
        Ok(Self::check(self.channels.get(key))?.closed)
    }

    pub fn channel_close(&mut self, key: ChannelKey) -> WalrusResult<()> {
        Self::check(self.channels.get_mut(key))?.closed = true;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Module registry
    // ------------------------------------------------------------------

    pub fn cached_module(&self, path: &str) -> Option<Value> {
        self.modules.loaded.get(path).copied()
    }

    pub fn cache_module(&mut self, path: String, module: Value) {
        self.modules.loaded.insert(path, module);
    }

    /// Mark a module as being loaded. Returns `false` if it already was,
    /// which indicates a circular import.
    pub fn begin_module_load(&mut self, path: &str) -> bool {
        self.modules.loading.insert(path.to_string())
    }

    pub fn end_module_load(&mut self, path: &str) {
        self.modules.loading.remove(path);
    }

    // ------------------------------------------------------------------
    // Garbage collection
    // ------------------------------------------------------------------

    /// Whether enough has been allocated since the last collection to run one.
    #[inline]
    pub fn should_collect(&self) -> bool {
        self.gc.should_collect()
    }

    /// The entries of the list, tuple and struct instance arenas, which
    /// native code reads (see `arena::layout`).
    #[cfg(feature = "jit")]
    pub fn native_arenas(&self) -> (*const (), *const (), *const ()) {
        (
            self.lists.entries().cast(),
            self.tuples.entries().cast(),
            self.struct_instances.entries().cast(),
        )
    }

    /// The collection policy, whose counters native code reads to tell
    /// whether a collection is due (see `gc::policy_offset`).
    #[cfg(feature = "jit")]
    pub fn gc_policy(&self) -> *const crate::gc::GcPolicy {
        &self.gc
    }

    pub fn set_allocation_threshold(&mut self, threshold: usize) -> usize {
        self.gc.set_allocation_threshold(threshold)
    }

    /// Run a full collection. `roots` must contain every value the program can
    /// still reach outside the heap; module cache entries are added
    /// automatically.
    pub fn collect(&mut self, roots: Vec<Value>) -> GcResult {
        self.collect_generation(roots, Generation::All)
    }

    /// Run the collection that is due: of the young generation, or of
    /// everything once enough has survived young collections (see
    /// [`GcPolicy::full_collection_due`]). `roots` as for [`Self::collect`].
    pub fn collect_due(&mut self, roots: Vec<Value>) -> GcResult {
        let generation = if self.gc.full_collection_due() {
            Generation::All
        } else {
            Generation::Young
        };
        self.collect_generation(roots, generation)
    }

    fn collect_generation(&mut self, mut roots: Vec<Value>, generation: Generation) -> GcResult {
        let objects_before = self.total_objects();
        let bytes_before = self.gc.bytes_allocated();

        let rescanned = match generation {
            Generation::Young => self.trace_remembered(&mut roots),
            Generation::All => {
                self.unmark_all();
                0
            }
        };
        let marked_bytes = self.mark(roots);
        let (freed, freed_bytes) = self.sweep(generation);
        if crate::gc::verify_heap() {
            self.verify();
        }
        let live_objects = self.total_objects();
        self.gc.finish_collection(
            generation,
            CollectionWork {
                live_objects,
                marked_bytes,
                freed_bytes,
                rescanned,
            },
        );
        log::debug!("GC ({generation:?}): freed {freed} objects, {live_objects} live");

        GcResult {
            objects_freed: freed,
            objects_before,
            objects_after: live_objects,
            bytes_before,
            collections_total: self.gc.total_collections(),
        }
    }

    /// Check that no object refers to a freed one (see
    /// [`crate::gc::verify_heap`]).
    fn verify(&self) {
        let mut refs = Vec::new();
        for items in self.lists.values().chain(self.tuples.values()) {
            refs.extend_from_slice(items);
        }
        for entries in self.dicts.values() {
            refs.extend(entries.iter().flat_map(|(&k, &v)| [k, v]));
        }
        for function in self.functions.values() {
            push_function_references(function, &mut refs);
        }
        for iter in self.iterators.values() {
            refs.extend(iter.referenced_value());
            refs.extend_from_slice(iter.captured_keys());
        }
        for task in self.tasks.values() {
            push_task_references(task, &mut refs);
        }
        for def in self.struct_defs.values() {
            for (name, method) in def.methods().iter() {
                refs.push(Value::String(name));
                push_function_references(method, &mut refs);
            }
        }
        for inst in self.struct_instances.values() {
            push_instance_references(inst, &mut refs);
        }
        for channel in self.channels.values() {
            refs.extend(channel.buffer.iter().copied());
        }
        refs.extend(self.modules.loaded.values().copied());
        for value in refs {
            assert!(
                self.is_live(value),
                "GC verification: a live object refers to a freed {value:?}"
            );
        }
    }

    /// Whether `value` is not a reference to a freed object.
    fn is_live(&self, value: Value) -> bool {
        match value {
            Value::List(key) | Value::Cell(key) => self.lists.get(key).is_some(),
            Value::Tuple(key) => self.tuples.get(key).is_some(),
            Value::Dict(key) | Value::Module(key) => self.dicts.get(key).is_some(),
            Value::String(key) => self.strings.get(key).is_some(),
            Value::Function(key) => self.functions.get(key).is_some(),
            Value::Iter(key) => self.iterators.get(key).is_some(),
            Value::Task(key) => self.tasks.get(key).is_some(),
            Value::StructDef(key) => self.struct_defs.get(key).is_some(),
            Value::StructInst(key) => self.struct_instances.get(key).is_some(),
            Value::Range(key) => self.ranges.get(key).is_some(),
            Value::Sender(key) | Value::Receiver(key) => self.channels.get(key).is_some(),
            Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Void => true,
        }
    }

    /// Clear every mark, before a full collection.
    fn unmark_all(&mut self) {
        self.lists.unmark_all();
        self.tuples.unmark_all();
        self.dicts.unmark_all();
        self.strings.unmark_all();
        self.functions.unmark_all();
        self.iterators.unmark_all();
        self.tasks.unmark_all();
        self.struct_defs.unmark_all();
        self.struct_instances.unmark_all();
        self.ranges.unmark_all();
        self.channels.unmark_all();
    }

    /// Add to `work` the young objects that the old objects changed since
    /// the last collection refer to, before a young collection: the only
    /// references from old objects to young ones are there. (Tuples,
    /// functions, struct definitions, ranges and strings never change, and
    /// iterators gain no references as they advance.) Returns the number of
    /// values looked at.
    fn trace_remembered(&mut self, work: &mut Vec<Value>) -> usize {
        let lists = self.lists.take_remembered();
        let dicts = self.dicts.take_remembered();
        let tasks = self.tasks.take_remembered();
        let instances = self.struct_instances.take_remembered();
        let channels = self.channels.take_remembered();

        let mut rescanned = 0;
        let mut scan = |values: &mut dyn Iterator<Item = Value>| {
            for value in values {
                rescanned += 1;
                if self.is_young(value) {
                    work.push(value);
                }
            }
        };
        for index in lists {
            scan(&mut self.lists.remembered(index).iter().copied());
        }
        for index in dicts {
            let entries = self.dicts.remembered(index);
            scan(&mut entries.iter().flat_map(|(&k, &v)| [k, v]));
        }
        let mut refs = Vec::new();
        for index in tasks {
            push_task_references(self.tasks.remembered(index), &mut refs);
        }
        for index in instances {
            push_instance_references(self.struct_instances.remembered(index), &mut refs);
        }
        for index in channels {
            refs.extend(self.channels.remembered(index).buffer.iter().copied());
        }
        scan(&mut refs.into_iter());
        rescanned
    }

    /// Whether `value` refers to an object not marked yet: during a young
    /// collection, a young one.
    fn is_young(&self, value: Value) -> bool {
        match value {
            Value::List(key) | Value::Cell(key) => self.lists.is_unmarked(key),
            Value::Tuple(key) => self.tuples.is_unmarked(key),
            Value::Dict(key) | Value::Module(key) => self.dicts.is_unmarked(key),
            Value::String(key) => self.strings.is_unmarked(key),
            Value::Function(key) => self.functions.is_unmarked(key),
            Value::Iter(key) => self.iterators.is_unmarked(key),
            Value::Task(key) => self.tasks.is_unmarked(key),
            Value::StructDef(key) => self.struct_defs.is_unmarked(key),
            Value::StructInst(key) => self.struct_instances.is_unmarked(key),
            Value::Range(key) => self.ranges.is_unmarked(key),
            Value::Sender(key) | Value::Receiver(key) => self.channels.is_unmarked(key),
            Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Void => false,
        }
    }

    /// Mark everything reachable from `work` that is not marked yet.
    /// Returns the estimated size of what it marked.
    fn mark(&mut self, mut work: Vec<Value>) -> usize {
        work.extend(self.modules.loaded.values().copied());
        let mut marked_bytes = 0;

        while let Some(value) = work.pop() {
            match value {
                Value::List(key) | Value::Cell(key) => {
                    if let Some(items) = self.lists.mark(key) {
                        marked_bytes += estimate_list_size(items.capacity());
                        work.extend_from_slice(items);
                    }
                }
                Value::Tuple(key) => {
                    if let Some(items) = self.tuples.mark(key) {
                        marked_bytes += estimate_tuple_size(items.len());
                        work.extend_from_slice(items);
                    }
                }
                Value::Dict(key) | Value::Module(key) => {
                    if let Some(entries) = self.dicts.mark(key) {
                        marked_bytes += estimate_dict_size(entries.len());
                        for (&k, &v) in entries {
                            work.push(k);
                            work.push(v);
                        }
                    }
                }
                Value::String(key) => {
                    if let Some(len) = self.strings.mark(key) {
                        marked_bytes += estimate_string_size(len);
                    }
                }
                Value::Function(key) => {
                    if let Some(function) = self.functions.mark(key) {
                        marked_bytes += function_size(function);
                        push_function_references(function, &mut work);
                    }
                }
                Value::Iter(key) => {
                    if let Some(iter) = self.iterators.mark(key) {
                        marked_bytes += ITERATOR_SIZE;
                        work.extend(iter.referenced_value());
                        work.extend_from_slice(iter.captured_keys());
                    }
                }
                Value::Task(key) => {
                    if let Some(task) = self.tasks.mark(key) {
                        marked_bytes += task_size(task);
                        push_task_references(task, &mut work);
                    }
                }
                Value::StructDef(key) => {
                    if let Some(def) = self.struct_defs.mark(key) {
                        marked_bytes += estimate_struct_def_size(def.methods().len());
                        for (name, method) in def.methods().iter() {
                            work.push(Value::String(name));
                            push_function_references(method, &mut work);
                        }
                    }
                }
                Value::StructInst(key) => {
                    if let Some(inst) = self.struct_instances.mark(key) {
                        marked_bytes += estimate_struct_instance_size(inst.field_count());
                        push_instance_references(inst, &mut work);
                    }
                }
                Value::Range(key) => {
                    if self.ranges.mark(key).is_some() {
                        marked_bytes += RANGE_SIZE;
                    }
                }
                Value::Sender(key) | Value::Receiver(key) => {
                    if let Some(channel) = self.channels.mark(key) {
                        marked_bytes += estimate_list_size(channel.buffer.len());
                        work.extend(channel.buffer.iter().copied());
                    }
                }
                Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Void => {}
            }
        }

        marked_bytes
    }

    /// Free the unmarked objects of `generation`. Returns the number freed
    /// and their estimated size.
    fn sweep(&mut self, generation: Generation) -> (usize, usize) {
        let mut freed = 0;
        let mut freed_bytes = 0;
        let mut tally = |(count, bytes): (usize, usize)| {
            freed += count;
            freed_bytes += bytes;
        };
        let g = generation;

        tally(
            self.lists
                .sweep(g, |list| estimate_list_size(list.capacity())),
        );
        let buffers = &mut self.buffers;
        tally(self.tuples.sweep_owned(g, |_, tuple| {
            let size = estimate_tuple_size(tuple.len());
            buffers.give(tuple);
            size
        }));
        tally(self.dicts.sweep(g, |dict| estimate_dict_size(dict.len())));
        tally(self.functions.sweep(g, function_size));
        tally(self.iterators.sweep(g, |_| ITERATOR_SIZE));
        tally(self.tasks.sweep(g, task_size));
        tally(
            self.struct_defs
                .sweep(g, |def| estimate_struct_def_size(def.methods().len())),
        );
        tally(self.struct_instances.sweep_owned(g, |_, instance| {
            let size = estimate_struct_instance_size(instance.field_count());
            buffers.give(instance.into_values());
            size
        }));
        tally(
            self.channels
                .sweep(g, |channel| estimate_list_size(channel.buffer.len())),
        );

        let range_intern = &mut self.range_intern;
        tally(self.ranges.sweep(g, |range| {
            range_intern.remove(range);
            RANGE_SIZE
        }));

        tally(self.strings.sweep(g, estimate_string_size));

        (freed, freed_bytes)
    }

    /// Total number of heap objects, excluding strings.
    pub fn total_objects(&self) -> usize {
        self.lists.len()
            + self.tuples.len()
            + self.dicts.len()
            + self.functions.len()
            + self.iterators.len()
            + self.tasks.len()
            + self.struct_defs.len()
            + self.struct_instances.len()
            + self.channels.len()
    }

    pub fn gc_stats(&self) -> GcInfo {
        GcInfo {
            allocation_count: self.gc.allocation_count(),
            bytes_allocated: self.gc.bytes_allocated(),
            total_bytes_freed: self.gc.total_bytes_freed(),
            total_collections: self.gc.total_collections(),
            full_collections: self.gc.full_collections(),
            allocation_threshold: self.gc.allocation_threshold(),
            memory_threshold: self.gc.memory_threshold(),
        }
    }

    pub fn heap_stats(&self) -> HeapStats {
        HeapStats {
            lists: self.lists.len(),
            tuples: self.tuples.len(),
            dicts: self.dicts.len(),
            functions: self.functions.len(),
            iterators: self.iterators.len(),
            tasks: self.tasks.len(),
            struct_defs: self.struct_defs.len(),
            struct_instances: self.struct_instances.len(),
            channels: self.channels.len(),
        }
    }

    // ------------------------------------------------------------------
    // Value semantics
    // ------------------------------------------------------------------

    pub fn is_truthy(&self, value: Value) -> WalrusResult<bool> {
        Ok(match value {
            Value::Bool(b) => b.get(),
            Value::Int(i) => i != 0,
            Value::Float(f) => f != F64::new(0.0),
            Value::String(s) => !self.get_string(s)?.is_empty(),
            Value::List(l) => !self.get_list(l)?.is_empty(),
            Value::Cell(cell) => self.is_truthy(self.read_cell(cell)?)?,
            Value::Dict(d) => !self.get_dict(d)?.is_empty(),
            Value::Module(m) => self.module_len(m)? > 0,
            Value::Tuple(t) => !self.get_tuple(t)?.is_empty(),
            Value::Range(range) => !self.get_range(range)?.is_empty(),
            Value::Function(_)
            | Value::Iter(_)
            | Value::Task(_)
            | Value::StructDef(_)
            | Value::StructInst(_)
            | Value::Sender(_)
            | Value::Receiver(_) => true,
            Value::Void => false,
        })
    }

    /// Structural equality: containers compare by contents.
    pub fn values_equal(&self, left: Value, right: Value) -> WalrusResult<bool> {
        if left == right {
            return Ok(true);
        }
        let is_container = |value: Value| {
            matches!(
                value,
                Value::List(_) | Value::Tuple(_) | Value::Dict(_) | Value::Cell(_)
            )
        };
        if !is_container(left) && !is_container(right) {
            return Ok(false);
        }
        self.values_equal_inner(left, right, &mut FxHashSet::default(), 0)
    }

    fn values_equal_inner(
        &self,
        left: Value,
        right: Value,
        seen: &mut FxHashSet<(Value, Value)>,
        depth: usize,
    ) -> WalrusResult<bool> {
        if depth > MAX_VALUE_DEPTH {
            return Err(nesting_too_deep("compare"));
        }
        let depth = depth + 1;

        match (left, right) {
            (Value::Cell(left), right) => {
                self.values_equal_inner(self.read_cell(left)?, right, seen, depth)
            }
            (left, Value::Cell(right)) => {
                self.values_equal_inner(left, self.read_cell(right)?, seen, depth)
            }
            (Value::List(left_key), Value::List(right_key)) => {
                if left_key == right_key || !seen.insert((left, right)) {
                    return Ok(true);
                }
                let left_items = self.get_list(left_key)?;
                let right_items = self.get_list(right_key)?;
                self.sequences_equal(left_items, right_items, seen, depth)
            }
            (Value::Tuple(left_key), Value::Tuple(right_key)) => {
                if left_key == right_key || !seen.insert((left, right)) {
                    return Ok(true);
                }
                let left_items = self.get_tuple(left_key)?;
                let right_items = self.get_tuple(right_key)?;
                self.sequences_equal(left_items, right_items, seen, depth)
            }
            (Value::Dict(left_key), Value::Dict(right_key)) => {
                if left_key == right_key || !seen.insert((left, right)) {
                    return Ok(true);
                }
                let left_entries = self.get_dict(left_key)?;
                let right_entries = self.get_dict(right_key)?;
                if left_entries.len() != right_entries.len() {
                    return Ok(false);
                }
                for (key, &left_value) in left_entries {
                    let Some(&right_value) = right_entries.get(key) else {
                        return Ok(false);
                    };
                    if !self.values_equal_inner(left_value, right_value, seen, depth)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(left == right),
        }
    }

    fn sequences_equal(
        &self,
        left: &[Value],
        right: &[Value],
        seen: &mut FxHashSet<(Value, Value)>,
        depth: usize,
    ) -> WalrusResult<bool> {
        if left.len() != right.len() {
            return Ok(false);
        }
        for (&l, &r) in left.iter().zip(right) {
            if !self.values_equal_inner(l, r, seen, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The user-visible string form of a value, as printed by `println`.
    pub fn stringify(&self, value: Value) -> WalrusResult<String> {
        if let Value::String(key) = value {
            return Ok(self.get_string(key)?.to_string());
        }
        let mut out = String::new();
        self.write_value(&mut out, value, &mut Vec::new())?;
        Ok(out)
    }

    /// Append the string form of `value` (as [`Self::stringify`] gives it)
    /// to `out`, without copying a string first.
    pub fn write_str(&self, out: &mut String, value: Value) -> WalrusResult<()> {
        match value {
            Value::String(key) => {
                out.push_str(self.get_string(key)?);
                Ok(())
            }
            _ => self.write_value(out, value, &mut Vec::new()),
        }
    }

    /// The string forms of `parts` joined into one string, interned once.
    pub fn build_string(&mut self, parts: &[Value]) -> WalrusResult<Value> {
        let mut capacity = 0;
        for &part in parts {
            capacity += match part {
                Value::String(key) => self.get_string(key)?.len(),
                _ => 8,
            };
        }
        let mut text = String::with_capacity(capacity);
        for &part in parts {
            self.write_str(&mut text, part)?;
        }
        Ok(Value::String(self.intern(&text)))
    }

    /// Append the string form of `value` to `out`. `open` holds the
    /// containers currently being printed, so cycles print as `[...]`.
    fn write_value(
        &self,
        out: &mut String,
        value: Value,
        open: &mut Vec<Value>,
    ) -> WalrusResult<()> {
        let is_container = matches!(
            value,
            Value::List(_) | Value::Tuple(_) | Value::Dict(_) | Value::Module(_)
        );
        if is_container {
            if open.contains(&value) {
                out.push_str(match value {
                    Value::List(_) => "[...]",
                    Value::Tuple(_) => "(...)",
                    _ => "{...}",
                });
                return Ok(());
            }
            if open.len() >= MAX_VALUE_DEPTH {
                return Err(nesting_too_deep("print"));
            }
            open.push(value);
        }

        match value {
            Value::Int(i) => write_display(out, i),
            Value::Float(f) => write_display(out, f.get()),
            Value::Bool(b) => write_display(out, b.get()),
            Value::Range(r) => write_display(out, self.get_range(r)?),
            Value::String(s) => out.push_str(self.get_string(s)?),
            Value::List(l) => self.write_sequence(out, '[', ']', self.get_list(l)?, open)?,
            Value::Tuple(t) => self.write_sequence(out, '(', ')', self.get_tuple(t)?, open)?,
            Value::Cell(cell) => self.write_value(out, self.read_cell(cell)?, open)?,
            Value::Dict(_) | Value::Module(_) => {
                let pairs = match value {
                    Value::Dict(d) => self.get_dict(d)?.iter().map(|(&k, &v)| (k, v)).collect(),
                    Value::Module(m) => self.module_members(m)?,
                    _ => unreachable!("matched a dict or module"),
                };
                let mut entries = Vec::with_capacity(pairs.len());
                for (key, value) in pairs {
                    entries.push((self.stringify(key)?, value));
                }
                entries.sort_by(|(left, _), (right, _)| left.cmp(right));

                out.push('{');
                for (i, (key, value)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&key);
                    out.push_str(": ");
                    self.write_value(out, value, open)?;
                }
                out.push('}');
            }
            Value::Function(f) => write_display(out, self.get_function(f)?),
            Value::Iter(_) => out.push_str("<iter object>"),
            Value::Task(task) => {
                let _ = write!(out, "<task:{}>", self.get_task(task)?.state_name());
            }
            Value::StructDef(s) => {
                let _ = write!(out, "<struct {}>", self.get_struct_def(s)?.name());
            }
            Value::StructInst(s) => {
                let def = self.get_struct_def(self.get_struct_inst(s)?.struct_def())?;
                let _ = write!(out, "<instance of {}>", def.name());
            }
            Value::Sender(_) => out.push_str("<channel sender>"),
            Value::Receiver(_) => out.push_str("<channel receiver>"),
            Value::Void => out.push_str("void"),
        }

        if is_container {
            open.pop();
        }
        Ok(())
    }

    fn write_sequence(
        &self,
        out: &mut String,
        open_char: char,
        close_char: char,
        items: &[Value],
        open: &mut Vec<Value>,
    ) -> WalrusResult<()> {
        out.push(open_char);
        for (i, &item) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            self.write_value(out, item, open)?;
        }
        out.push(close_char);
        Ok(())
    }
}

fn write_display(out: &mut String, value: impl std::fmt::Display) {
    // Writing to a String cannot fail.
    let _ = write!(out, "{value}");
}

fn nesting_too_deep(action: &str) -> Box<WalrusError> {
    Box::new(WalrusError::GenericError {
        message: format!("Value is nested too deeply to {action} (limit {MAX_VALUE_DEPTH})"),
    })
}

fn function_size(function: &WalrusFunction) -> usize {
    match function {
        WalrusFunction::Vm(f) => estimate_function_size(f.upvalues.len()),
        WalrusFunction::Native(_) => estimate_function_size(0),
    }
}

fn task_size(task: &AsyncTask) -> usize {
    let value_count = match task {
        AsyncTask::Pending { args, .. } => args.len(),
        AsyncTask::Gather { tasks }
        | AsyncTask::Race { tasks }
        | AsyncTask::AllSettled { tasks } => tasks.len(),
        AsyncTask::Timeout { .. } | AsyncTask::Ready(_) | AsyncTask::Failed(_) => 1,
        AsyncTask::Sleep { .. }
        | AsyncTask::Channel(_)
        | AsyncTask::Socket
        | AsyncTask::UserRecv { .. }
        | AsyncTask::Cancelled => 0,
    };
    estimate_task_size(value_count)
}

/// Queue every heap value a function object keeps alive.
fn push_function_references(function: &WalrusFunction, work: &mut Vec<Value>) {
    let WalrusFunction::Vm(function) = function else {
        return;
    };
    // Bytecode constants can hold heap values such as strings and nested
    // function templates.
    work.extend_from_slice(&function.code.constants);
    if let Some(binding) = &function.module_binding {
        push_binding_references(binding, work);
    }
    work.extend(function.upvalues.iter().copied().map(Value::Cell));
    work.extend(function.bound_receiver);
}

/// Queue every heap value a module binding keeps alive.
pub(crate) fn push_binding_references(binding: &VmModuleBinding, work: &mut Vec<Value>) {
    work.push(Value::Module(binding.module_key));
    work.extend(binding.global_keys.iter().copied().map(Value::String));
}

/// Queue every heap value an async task keeps alive.
fn push_instance_references(inst: &StructInstance, work: &mut Vec<Value>) {
    work.push(Value::StructDef(inst.struct_def()));
    for (name, &field) in inst.fields() {
        work.push(Value::String(name));
        work.push(field);
    }
}

fn push_task_references(task: &AsyncTask, work: &mut Vec<Value>) {
    match task {
        AsyncTask::Pending { function, args } => {
            work.push(Value::Function(*function));
            work.extend_from_slice(args);
        }
        AsyncTask::Timeout { task, .. } => work.push(Value::Task(*task)),
        AsyncTask::Gather { tasks }
        | AsyncTask::Race { tasks }
        | AsyncTask::AllSettled { tasks } => {
            work.extend(tasks.iter().copied().map(Value::Task));
        }
        AsyncTask::UserRecv { channel } => work.push(Value::Receiver(*channel)),
        AsyncTask::Ready(value) | AsyncTask::Failed(value) => work.push(*value),
        AsyncTask::Sleep { .. }
        | AsyncTask::Channel(_)
        | AsyncTask::Socket
        | AsyncTask::Cancelled => {}
    }
}

/// Object counts per heap arena.
#[derive(Debug, Clone)]
pub struct HeapStats {
    pub lists: usize,
    pub tuples: usize,
    pub dicts: usize,
    pub functions: usize,
    pub iterators: usize,
    pub tasks: usize,
    pub struct_defs: usize,
    pub struct_instances: usize,
    pub channels: usize,
}

impl HeapStats {
    pub fn total_objects(&self) -> usize {
        self.lists
            + self.tuples
            + self.dicts
            + self.functions
            + self.iterators
            + self.tasks
            + self.struct_defs
            + self.struct_instances
            + self.channels
    }
}

/// Result of a garbage collection cycle.
#[derive(Debug, Clone)]
pub struct GcResult {
    pub objects_freed: usize,
    pub objects_before: usize,
    pub objects_after: usize,
    pub bytes_before: usize,
    pub collections_total: usize,
}

/// GC statistics for introspection.
#[derive(Debug, Clone)]
pub struct GcInfo {
    pub allocation_count: usize,
    pub bytes_allocated: usize,
    pub total_bytes_freed: usize,
    pub total_collections: usize,
    /// How many of them were full (see [`Generation`]).
    pub full_collections: usize,
    pub allocation_threshold: usize,
    pub memory_threshold: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreachable_objects_are_freed_and_reachable_ones_kept() {
        let mut heap = ValueHolder::new();
        let kept = heap.push(HeapValue::List(vec![Value::Int(1)]));
        let inner = heap.push(HeapValue::String("inner"));
        let outer = heap.push(HeapValue::List(vec![inner]));
        let garbage = heap.push(HeapValue::List(vec![Value::Int(2)]));

        let result = heap.collect(vec![kept, outer]);

        assert_eq!(result.objects_freed, 1);
        let Value::List(garbage_key) = garbage else {
            unreachable!()
        };
        assert!(heap.get_list(garbage_key).is_err());
        let Value::String(inner_key) = inner else {
            unreachable!()
        };
        assert_eq!(heap.get_string(inner_key).unwrap(), "inner");
    }

    #[test]
    fn growing_dicts_and_lists_count_towards_the_next_collection() {
        let mut heap = ValueHolder::new();
        let Value::Dict(dict) = heap.push(HeapValue::Dict(FxHashMap::default())) else {
            unreachable!()
        };
        let Value::List(list) = heap.push(HeapValue::List(Vec::new())) else {
            unreachable!()
        };
        let before = heap.gc_stats().bytes_allocated;
        for i in 0..10_000 {
            heap.dict_insert(dict, Value::Int(i), Value::Int(i))
                .unwrap();
            heap.list_push(list, Value::Int(i)).unwrap();
        }
        let grown = heap.gc_stats().bytes_allocated - before;
        let at_least = estimate_dict_size(10_000) + estimate_list_size(10_000)
            - estimate_dict_size(0)
            - estimate_list_size(0);
        assert!(grown >= at_least, "{grown} < {at_least}");
    }

    #[test]
    fn marking_deeply_nested_lists_does_not_overflow() {
        let mut heap = ValueHolder::new();
        let mut value = heap.push(HeapValue::List(Vec::new()));
        for _ in 0..200_000 {
            value = heap.push(HeapValue::List(vec![value]));
        }
        let result = heap.collect(vec![value]);
        assert_eq!(result.objects_freed, 0);
    }

    #[test]
    fn freed_strings_leave_the_intern_table() {
        let mut heap = ValueHolder::new();
        let first = heap.intern("transient");
        heap.collect(Vec::new());
        assert!(heap.lookup_interned("transient").is_none());
        let second = heap.intern("transient");
        assert_ne!(
            first, second,
            "a freed key must not be reused for new contents"
        );
        assert_eq!(heap.get_string(second).unwrap(), "transient");
    }

    #[test]
    fn channel_buffers_are_traced() {
        let mut heap = ValueHolder::new();
        let (sender, receiver) = heap.create_channel();
        let Value::Sender(channel) = sender else {
            unreachable!()
        };
        let payload = heap.push(HeapValue::List(vec![Value::Int(7)]));
        heap.channel_send(channel, payload).unwrap();

        heap.collect(vec![receiver]);

        let received = heap.channel_try_recv(channel).unwrap().unwrap();
        let Value::List(key) = received else {
            unreachable!()
        };
        assert_eq!(heap.get_list(key).unwrap(), &vec![Value::Int(7)]);
    }

    #[test]
    fn printing_a_cyclic_list_terminates() {
        let mut heap = ValueHolder::new();
        let list = heap.push(HeapValue::List(Vec::new()));
        let Value::List(key) = list else {
            unreachable!()
        };
        heap.get_mut_list(key).unwrap().push(list);
        assert_eq!(heap.stringify(list).unwrap(), "[[...]]");
    }
}
