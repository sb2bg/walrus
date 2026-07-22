use std::cell::RefCell;

use float_ord::FloatOrd;
use log::debug;
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::{DenseSlotMap, new_key_type};

use crate::WalrusResult;
use crate::error::WalrusError;
use crate::function::WalrusFunction;
use crate::gc::{
    GcState, estimate_dict_size, estimate_function_size, estimate_list_size,
    estimate_struct_instance_size, estimate_task_size, estimate_tuple_size,
    get_allocation_threshold,
};
use crate::iter::{CollectionIter, DictIter, RangeIter, StrIter};
use crate::structs::{StructDefinition, StructInstance};
use crate::value::{AsyncTask, Value, ValueIter};

// Thread-local arena for heap-allocated values.
// Using thread_local! with RefCell provides safe interior mutability without
// the undefined behavior of static mut.
thread_local! {
    static ARENA: RefCell<ValueHolder> = RefCell::new(ValueHolder::new());
}

/// Execute a closure with immutable access to the arena.
/// This is the safe way to read from the heap.
#[inline]
pub fn with_arena<F, R>(f: F) -> R
where
    F: FnOnce(&ValueHolder) -> R,
{
    ARENA.with(|arena| f(&arena.borrow()))
}

/// Execute a closure with mutable access to the arena.
/// This is the safe way to write to the heap.
#[inline]
pub fn with_arena_mut<F, R>(f: F) -> R
where
    F: FnOnce(&mut ValueHolder) -> R,
{
    ARENA.with(|arena| f(&mut arena.borrow_mut()))
}

/// Get a raw pointer to the thread-local arena.
///
/// # Safety
/// This is unsafe because it bypasses RefCell's borrow checking.
/// The caller must ensure:
/// - No other code holds a borrow to the arena while this pointer is used
/// - The pointer is not used after the current thread exits
/// - Mutable access through this pointer is not concurrent with other access
///
/// This is provided for performance-critical code (like the VM) that needs
/// direct heap access without closure overhead. Prefer with_arena/with_arena_mut
/// for most use cases.
#[inline]
pub unsafe fn get_arena_ptr() -> *mut ValueHolder {
    ARENA.with(|arena| arena.as_ptr())
}

// todo: maybe instead of this, we can use a single slotmap
// and use a different enum to differentiate between the
// types stored by value and the types stored by key
// todo: maybe use a different arena library, DenseSlotMap is mid-performance
#[derive(Default, Debug, Clone)]
pub struct ValueHolder {
    dicts: DenseSlotMap<DictKey, FxHashMap<Value, Value>>,
    lists: DenseSlotMap<ListKey, Vec<Value>>,
    tuples: DenseSlotMap<TupleKey, Vec<Value>>,
    strings: DenseSlotMap<StringKey, String>,
    /// Reverse lookup for string interning: content -> key
    /// This ensures equal strings get the same StringKey
    string_intern: FxHashMap<String, StringKey>,
    functions: DenseSlotMap<FuncKey, WalrusFunction>,
    iterators: DenseSlotMap<IterKey, ValueIter>,
    tasks: DenseSlotMap<TaskKey, AsyncTask>,
    struct_defs: DenseSlotMap<StructDefKey, StructDefinition>,
    struct_instances: DenseSlotMap<StructInstKey, StructInstance>,
    gc: GcState,
}

impl ValueHolder {
    fn trace_function_contents(&mut self, function: WalrusFunction) {
        match function {
            WalrusFunction::Vm(vm_fn) => {
                // Function bytecode constants can hold heap values (for example strings/lists).
                // They must stay alive while the function object is reachable.
                for constant in vm_fn.code.constants.iter().copied() {
                    self.mark(constant);
                }

                // Exported module functions keep a module dictionary binding.
                if let Some(binding) = vm_fn.module_binding {
                    self.mark(Value::Module(binding.module_key));
                    for value in binding.global_values.iter().copied() {
                        self.mark(value);
                    }
                }
                for cell in vm_fn.upvalues {
                    self.mark(Value::Cell(cell));
                }
                if let Some(receiver) = vm_fn.bound_receiver {
                    self.mark(receiver);
                }
            }
            WalrusFunction::Native(_) => {}
        }
    }

    pub fn new() -> Self {
        Self {
            dicts: DenseSlotMap::with_key(),
            lists: DenseSlotMap::with_key(),
            tuples: DenseSlotMap::with_key(),
            strings: DenseSlotMap::with_key(),
            string_intern: FxHashMap::default(),
            functions: DenseSlotMap::with_key(),
            iterators: DenseSlotMap::with_key(),
            tasks: DenseSlotMap::with_key(),
            struct_defs: DenseSlotMap::with_key(),
            struct_instances: DenseSlotMap::with_key(),
            gc: GcState::new(),
        }
    }

    pub fn free(&mut self, key: Value) -> bool {
        match key {
            Value::Dict(key) => self.dicts.remove(key).is_some(),
            Value::Module(key) => self.dicts.remove(key).is_some(),
            Value::List(key) | Value::Cell(key) => self.lists.remove(key).is_some(),
            Value::String(key) => {
                // Also remove from intern table
                if let Some(s) = self.strings.get(key) {
                    self.string_intern.remove(s);
                }
                self.strings.remove(key).is_some()
            }
            Value::Function(key) => self.functions.remove(key).is_some(),
            Value::Tuple(key) => self.tuples.remove(key).is_some(),
            Value::Iter(key) => self.iterators.remove(key).is_some(),
            Value::Task(key) => self.tasks.remove(key).is_some(),
            Value::StructDef(key) => self.struct_defs.remove(key).is_some(),
            Value::StructInst(key) => self.struct_instances.remove(key).is_some(),
            _ => false,
        }
    }

    // todo: split this into multiple functions for each type
    pub fn push(&mut self, value: HeapValue) -> Value {
        // Estimate allocation size and track for GC
        let bytes = match &value {
            HeapValue::List(list) => estimate_list_size(list.len(), list.capacity()),
            HeapValue::Tuple(tuple) => estimate_tuple_size(tuple.len()),
            HeapValue::Dict(dict) => estimate_dict_size(dict.len()),
            HeapValue::Module(dict) => estimate_dict_size(dict.len()),
            HeapValue::Function(func) => {
                let (bc_len, const_len) = match func {
                    WalrusFunction::Vm(f) => (f.code.instructions.len(), f.code.constants.len()),
                    _ => (0, 0),
                };
                estimate_function_size(bc_len, const_len)
            }
            HeapValue::String(s) => s.len() + 24, // String + overhead
            HeapValue::Iter(_) => 64,             // Rough estimate
            HeapValue::Task(task) => {
                let arg_count = match task {
                    AsyncTask::Pending { args, .. } => args.len(),
                    AsyncTask::Gather { tasks }
                    | AsyncTask::Race { tasks }
                    | AsyncTask::AllSettled { tasks } => tasks.len(),
                    AsyncTask::Ready(_) => 0,
                    AsyncTask::Sleep { .. } => 0,
                    AsyncTask::Timeout { .. } => 1,
                    AsyncTask::Channel(_) => 0,
                    AsyncTask::UserRecv { .. } => 0,
                    AsyncTask::Failed(_) => 0,
                    AsyncTask::Cancelled => 0,
                };
                estimate_task_size(arg_count)
            }
            HeapValue::StructDef(_) => 128, // Rough estimate
            HeapValue::StructInst(inst) => estimate_struct_instance_size(inst.fields().len()),
        };
        self.gc.record_allocation(bytes);

        match value {
            HeapValue::List(list) => Value::List(self.lists.insert(list)),
            HeapValue::Tuple(tuple) => Value::Tuple(self.tuples.insert(tuple.to_vec())),
            HeapValue::Dict(dict) => Value::Dict(self.dicts.insert(dict)),
            HeapValue::Module(dict) => Value::Module(self.dicts.insert(dict)),
            HeapValue::Function(func) => Value::Function(self.functions.insert(func)),
            HeapValue::String(string) => {
                // String interning: return existing key if string already exists
                let string = string.to_string();
                if let Some(&key) = self.string_intern.get(&string) {
                    return Value::String(key);
                }
                let key = self.strings.insert(string.clone());
                self.string_intern.insert(string, key);
                Value::String(key)
            }
            HeapValue::Iter(iter) => Value::Iter(self.iterators.insert(iter)),
            HeapValue::Task(task) => Value::Task(self.tasks.insert(task)),
            HeapValue::StructDef(def) => Value::StructDef(self.struct_defs.insert(def)),
            HeapValue::StructInst(inst) => Value::StructInst(self.struct_instances.insert(inst)),
        }
    }

    /// Check if garbage collection should be triggered
    #[inline]
    pub fn should_collect(&self) -> bool {
        self.gc.allocation_count() >= get_allocation_threshold()
            || self.gc.bytes_allocated() >= crate::gc::get_memory_threshold()
    }

    /// Mark a value and all values it references as reachable
    pub fn mark(&mut self, value: Value) {
        // If not newly marked (already marked or primitive), skip
        if !self.gc.mark(value) {
            return;
        }

        // Trace contained values
        self.trace(value);
    }

    /// Trace and mark all values contained within a heap object
    fn trace(&mut self, value: Value) {
        match value {
            Value::List(key) | Value::Cell(key) => {
                if let Some(list) = self.lists.get(key) {
                    // Clone to avoid borrow issues
                    let items: Vec<Value> = list.clone();
                    for item in items {
                        self.mark(item);
                    }
                }
            }
            Value::Tuple(key) => {
                if let Some(tuple) = self.tuples.get(key) {
                    let items: Vec<Value> = tuple.clone();
                    for item in items {
                        self.mark(item);
                    }
                }
            }
            Value::Dict(key) => {
                if let Some(dict) = self.dicts.get(key) {
                    let entries: Vec<(Value, Value)> = dict.iter().map(|(&k, &v)| (k, v)).collect();
                    for (k, v) in entries {
                        self.mark(k);
                        self.mark(v);
                    }
                }
            }
            Value::Module(key) => {
                if let Some(dict) = self.dicts.get(key) {
                    let entries: Vec<(Value, Value)> = dict.iter().map(|(&k, &v)| (k, v)).collect();
                    for (k, v) in entries {
                        self.mark(k);
                        self.mark(v);
                    }
                }
            }
            Value::StructInst(key) => {
                if let Some(inst) = self.struct_instances.get(key) {
                    let struct_def = inst.struct_def();
                    let fields: Vec<Value> = inst.fields().values().copied().collect();
                    self.mark(Value::StructDef(struct_def));
                    for field in fields {
                        self.mark(field);
                    }
                }
            }
            Value::Iter(key) => {
                let referenced = self
                    .iterators
                    .get(key)
                    .and_then(|iter| iter.referenced_value());

                if let Some(value) = referenced {
                    self.mark(value);
                }
            }
            Value::Task(key) => {
                if let Some(task) = self.tasks.get(key).cloned() {
                    match task {
                        AsyncTask::Pending { function, args } => {
                            self.mark(Value::Function(function));
                            for arg in args {
                                self.mark(arg);
                            }
                        }
                        AsyncTask::Sleep { .. } => {}
                        AsyncTask::Timeout { task, .. } => {
                            self.mark(Value::Task(task));
                        }
                        AsyncTask::Gather { tasks }
                        | AsyncTask::Race { tasks }
                        | AsyncTask::AllSettled { tasks } => {
                            for task in tasks {
                                self.mark(Value::Task(task));
                            }
                        }
                        AsyncTask::Channel(_) => {}
                        AsyncTask::UserRecv { .. } => {}
                        AsyncTask::Ready(value) => {
                            self.mark(value);
                        }
                        AsyncTask::Failed(value) => {
                            self.mark(value);
                        }
                        AsyncTask::Cancelled => {}
                    }
                }
            }
            Value::Function(key) => {
                if let Some(func) = self.functions.get(key).cloned() {
                    self.trace_function_contents(func);
                }
            }
            Value::StructDef(key) => {
                if let Some(def) = self.struct_defs.get(key) {
                    let methods: Vec<WalrusFunction> = def.methods().values().cloned().collect();
                    for method in methods {
                        self.trace_function_contents(method);
                    }
                }
            }
            // Primitives don't contain traceable values
            _ => {}
        }
    }

    /// Mark all values in a slice as reachable (for marking roots)
    pub fn mark_roots(&mut self, roots: &[Value]) {
        for &value in roots {
            self.mark(value);
        }
    }

    /// Sweep (free) all unmarked heap objects
    /// Returns the number of objects freed
    pub fn sweep(&mut self) -> usize {
        let mut freed = 0;

        // Sweep lists
        let unmarked_lists: Vec<ListKey> = self
            .lists
            .keys()
            .filter(|&k| !self.gc.is_list_marked(k))
            .collect();
        for key in unmarked_lists {
            self.lists.remove(key);
            freed += 1;
        }

        // Sweep tuples
        let unmarked_tuples: Vec<TupleKey> = self
            .tuples
            .keys()
            .filter(|&k| !self.gc.is_tuple_marked(k))
            .collect();
        for key in unmarked_tuples {
            self.tuples.remove(key);
            freed += 1;
        }

        // Sweep dicts
        let unmarked_dicts: Vec<DictKey> = self
            .dicts
            .keys()
            .filter(|&k| !self.gc.is_dict_marked(k))
            .collect();
        for key in unmarked_dicts {
            self.dicts.remove(key);
            freed += 1;
        }

        // Sweep functions
        let unmarked_funcs: Vec<FuncKey> = self
            .functions
            .keys()
            .filter(|&k| !self.gc.is_function_marked(k))
            .collect();
        for key in unmarked_funcs {
            self.functions.remove(key);
            freed += 1;
        }

        // Sweep iterators
        let unmarked_iters: Vec<IterKey> = self
            .iterators
            .keys()
            .filter(|&k| !self.gc.is_iter_marked(k))
            .collect();
        for key in unmarked_iters {
            self.iterators.remove(key);
            freed += 1;
        }

        // Sweep async tasks
        let unmarked_tasks: Vec<TaskKey> = self
            .tasks
            .keys()
            .filter(|&k| !self.gc.is_task_marked(k))
            .collect();
        for key in unmarked_tasks {
            self.tasks.remove(key);
            freed += 1;
        }

        // Sweep struct definitions
        let unmarked_struct_defs: Vec<StructDefKey> = self
            .struct_defs
            .keys()
            .filter(|&k| !self.gc.is_struct_def_marked(k))
            .collect();
        for key in unmarked_struct_defs {
            self.struct_defs.remove(key);
            freed += 1;
        }

        // Sweep struct instances
        let unmarked_struct_insts: Vec<StructInstKey> = self
            .struct_instances
            .keys()
            .filter(|&k| !self.gc.is_struct_inst_marked(k))
            .collect();
        for key in unmarked_struct_insts {
            self.struct_instances.remove(key);
            freed += 1;
        }

        // Sweep strings (also clean up intern table)
        let unmarked_strings: Vec<StringKey> = self
            .strings
            .keys()
            .filter(|&k| !self.gc.is_string_marked(k))
            .collect();
        for key in unmarked_strings {
            // Remove from intern table before removing from strings
            if let Some(s) = self.strings.get(key) {
                self.string_intern.remove(s);
            }
            self.strings.remove(key);
            freed += 1;
        }

        // Clear marks and reset for next cycle
        self.gc.clear_marks();
        // Estimate bytes freed (rough estimate based on object count)
        let bytes_freed = freed * 64; // Average object size estimate
        self.gc.finish_collection(bytes_freed);

        freed
    }

    /// Run a full garbage collection cycle
    /// Returns the number of objects freed
    pub fn collect_garbage(&mut self, roots: &[Value]) -> usize {
        debug!("GC: Starting collection with {} roots", roots.len());

        // Mark phase
        self.mark_roots(roots);

        // Sweep phase
        let freed = self.sweep();

        debug!("GC: Freed {} objects", freed);
        freed
    }

    /// Force a garbage collection (for manual triggering via std/core.gc())
    pub fn force_collect(&mut self, roots: &[Value]) -> GcResult {
        let before_objects = self.total_objects();
        let before_bytes = self.gc.bytes_allocated();

        let freed = self.collect_garbage(roots);

        GcResult {
            objects_freed: freed,
            objects_before: before_objects,
            objects_after: self.total_objects(),
            bytes_before: before_bytes,
            collections_total: self.gc.total_collections(),
        }
    }

    /// Get total number of heap objects
    pub fn total_objects(&self) -> usize {
        self.lists.len()
            + self.tuples.len()
            + self.dicts.len()
            + self.functions.len()
            + self.iterators.len()
            + self.tasks.len()
            + self.struct_defs.len()
            + self.struct_instances.len()
    }

    /// Get GC statistics for introspection
    pub fn gc_stats(&self) -> GcInfo {
        GcInfo {
            allocation_count: self.gc.allocation_count(),
            bytes_allocated: self.gc.bytes_allocated(),
            total_bytes_freed: self.gc.total_bytes_freed(),
            total_collections: self.gc.total_collections(),
            allocation_threshold: get_allocation_threshold(),
            memory_threshold: crate::gc::get_memory_threshold(),
        }
    }

    /// Get heap statistics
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
            allocation_count: self.gc.allocation_count(),
        }
    }

    pub fn is_truthy(&self, value: Value) -> WalrusResult<bool> {
        Ok(match value {
            Value::Bool(b) => b,
            Value::Int(i) => i != 0,
            Value::Float(f) => f != FloatOrd(0.0),
            Value::String(s) => !self.get_string(s)?.is_empty(),
            Value::List(l) => !self.get_list(l)?.is_empty(),
            Value::Cell(cell) => {
                self.is_truthy(*self.get_list(cell)?.first().unwrap_or(&Value::Void))?
            }
            Value::Dict(d) => !self.get_dict(d)?.is_empty(),
            Value::Module(d) => !self.get_module(d)?.is_empty(),
            Value::Tuple(t) => !self.get_tuple(t)?.is_empty(),
            Value::Range(range) => !range.is_empty(),
            Value::Function(_) => true,
            Value::Iter(_) => true,
            Value::Task(_) => true,
            Value::StructDef(_) => true,
            Value::StructInst(_) => true,
            Value::Void => false,
        })
    }

    pub fn values_equal(&self, left: Value, right: Value) -> WalrusResult<bool> {
        self.values_equal_inner(left, right, &mut FxHashSet::default())
    }

    fn values_equal_inner(
        &self,
        left: Value,
        right: Value,
        seen: &mut FxHashSet<(Value, Value)>,
    ) -> WalrusResult<bool> {
        match (left, right) {
            (Value::Cell(left), right) => {
                let left = *self.get_list(left)?.first().unwrap_or(&Value::Void);
                self.values_equal_inner(left, right, seen)
            }
            (left, Value::Cell(right)) => {
                let right = *self.get_list(right)?.first().unwrap_or(&Value::Void);
                self.values_equal_inner(left, right, seen)
            }
            (Value::List(left_key), Value::List(right_key)) => {
                if left_key == right_key {
                    return Ok(true);
                }
                if !seen.insert((left, right)) {
                    return Ok(true);
                }

                let left_items = self.get_list(left_key)?;
                let right_items = self.get_list(right_key)?;
                if left_items.len() != right_items.len() {
                    return Ok(false);
                }
                for (&left_item, &right_item) in left_items.iter().zip(right_items) {
                    if !self.values_equal_inner(left_item, right_item, seen)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Value::Tuple(left_key), Value::Tuple(right_key)) => {
                if left_key == right_key {
                    return Ok(true);
                }
                if !seen.insert((left, right)) {
                    return Ok(true);
                }

                let left_items = self.get_tuple(left_key)?;
                let right_items = self.get_tuple(right_key)?;
                if left_items.len() != right_items.len() {
                    return Ok(false);
                }
                for (&left_item, &right_item) in left_items.iter().zip(right_items) {
                    if !self.values_equal_inner(left_item, right_item, seen)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Value::Dict(left_key), Value::Dict(right_key))
            | (Value::Module(left_key), Value::Module(right_key)) => {
                if left_key == right_key {
                    return Ok(true);
                }
                if !seen.insert((left, right)) {
                    return Ok(true);
                }

                let left_entries = self.get_dict(left_key)?;
                let right_entries = self.get_dict(right_key)?;
                if left_entries.len() != right_entries.len() {
                    return Ok(false);
                }
                for (key, left_value) in left_entries {
                    let Some(right_value) = right_entries.get(key) else {
                        return Ok(false);
                    };
                    if !self.values_equal_inner(*left_value, *right_value, seen)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(left == right),
        }
    }

    pub fn push_ident(&mut self, ident: &str) -> StringKey {
        if let Some(&key) = self.string_intern.get(ident) {
            return key;
        }

        let owned = ident.to_string();
        let key = self.strings.insert(owned.clone());
        self.string_intern.insert(owned, key);
        key
    }

    pub fn get_mut_dict(&mut self, key: DictKey) -> WalrusResult<&mut FxHashMap<Value, Value>> {
        Self::check(self.dicts.get_mut(key))
    }

    pub fn get_dict(&self, key: DictKey) -> WalrusResult<&FxHashMap<Value, Value>> {
        Self::check(self.dicts.get(key))
    }

    pub fn get_mut_module(&mut self, key: DictKey) -> WalrusResult<&mut FxHashMap<Value, Value>> {
        Self::check(self.dicts.get_mut(key))
    }

    pub fn get_module(&self, key: DictKey) -> WalrusResult<&FxHashMap<Value, Value>> {
        Self::check(self.dicts.get(key))
    }

    pub fn get_mut_list(&mut self, key: ListKey) -> WalrusResult<&mut Vec<Value>> {
        Self::check(self.lists.get_mut(key))
    }

    pub fn get_list(&self, key: ListKey) -> WalrusResult<&Vec<Value>> {
        Self::check(self.lists.get(key))
    }

    pub fn get_tuple(&self, key: TupleKey) -> WalrusResult<&Vec<Value>> {
        Self::check(self.tuples.get(key))
    }

    pub fn get_string(&self, key: StringKey) -> WalrusResult<&str> {
        Self::check(self.strings.get(key).map(|s| s.as_str()))
    }

    pub fn get_function(&self, key: FuncKey) -> WalrusResult<&WalrusFunction> {
        Self::check(self.functions.get(key))
    }

    pub fn get_iter(&self, key: IterKey) -> WalrusResult<&ValueIter> {
        Self::check(self.iterators.get(key))
    }

    pub fn get_mut_iter(&mut self, key: IterKey) -> WalrusResult<&mut ValueIter> {
        Self::check(self.iterators.get_mut(key))
    }

    pub fn get_task(&self, key: TaskKey) -> WalrusResult<&AsyncTask> {
        Self::check(self.tasks.get(key))
    }

    pub fn get_mut_task(&mut self, key: TaskKey) -> WalrusResult<&mut AsyncTask> {
        Self::check(self.tasks.get_mut(key))
    }

    pub fn get_struct_def(&self, key: StructDefKey) -> WalrusResult<&StructDefinition> {
        Self::check(self.struct_defs.get(key))
    }

    pub fn get_struct_inst(&self, key: StructInstKey) -> WalrusResult<&StructInstance> {
        Self::check(self.struct_instances.get(key))
    }

    pub fn get_mut_struct_inst(&mut self, key: StructInstKey) -> WalrusResult<&mut StructInstance> {
        Self::check(self.struct_instances.get_mut(key))
    }

    pub fn value_to_iter(&mut self, value: Value) -> WalrusResult<Value> {
        let key = match value {
            Value::List(list) => {
                let iter = CollectionIter::from_list(list);
                self.push(HeapValue::Iter(ValueIter::Collection(iter)))
            }
            Value::Tuple(tuple) => {
                let iter = CollectionIter::from_tuple(tuple);
                self.push(HeapValue::Iter(ValueIter::Collection(iter)))
            }
            Value::Dict(dict) => {
                let iter = DictIter::new(dict, self.get_dict(dict)?);
                self.push(HeapValue::Iter(ValueIter::Dict(iter)))
            }
            Value::String(string) => {
                let iter = StrIter::new(string);
                self.push(HeapValue::Iter(ValueIter::Str(iter)))
            }
            Value::Range(range) => {
                self.push(HeapValue::Iter(ValueIter::Range(RangeIter::new(range))))
            }
            Value::Iter(iter) => Value::Iter(iter),
            _ => {
                return Err(WalrusError::TodoError {
                    //todo
                    message: "TODO: implement error for not iterable".into(),
                });
            }
        };

        Ok(key)
    }

    fn check<T>(result: Option<T>) -> WalrusResult<T> {
        result.ok_or(WalrusError::UnknownError {
            message: "Attempt to access released memory".into(), // fixme: use correct AccessReleasedMemory error
        })
    }

    // todo: speed this up
    pub fn stringify(&self, value: Value) -> WalrusResult<String> {
        Ok(match value {
            Value::Int(i) => i.to_string(),
            Value::Float(FloatOrd(f)) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Range(r) => r.to_string(),
            Value::String(s) => self.get_string(s)?.to_string(),
            Value::List(l) => {
                let list = self.get_list(l)?;
                let mut s = String::new();

                s.push('[');

                for (i, &item) in list.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&self.stringify(item)?);
                }

                s.push(']');
                s
            }
            Value::Cell(cell) => {
                self.stringify(*self.get_list(cell)?.first().unwrap_or(&Value::Void))?
            }
            Value::Tuple(t) => {
                let tuple = self.get_tuple(t)?;
                let mut s = String::new();

                s.push('(');

                for (i, &item) in tuple.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&self.stringify(item)?);
                }

                s.push(')');
                s
            }
            Value::Dict(d) => {
                let dict = self.get_dict(d)?;
                let mut s = String::new();
                let mut entries = Vec::with_capacity(dict.len());

                s.push('{');

                for (&key, &value) in dict {
                    entries.push((self.stringify(key)?, value));
                }
                entries.sort_by(|(left, _), (right, _)| left.cmp(right));

                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(key);
                    s.push_str(": ");
                    s.push_str(&self.stringify(*value)?);
                }

                s.push('}');
                s
            }
            Value::Module(d) => {
                let dict = self.get_module(d)?;
                let mut s = String::new();
                let mut entries = Vec::with_capacity(dict.len());

                s.push('{');

                for (&key, &value) in dict {
                    entries.push((self.stringify(key)?, value));
                }
                entries.sort_by(|(left, _), (right, _)| left.cmp(right));

                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(key);
                    s.push_str(": ");
                    s.push_str(&self.stringify(*value)?);
                }

                s.push('}');
                s
            }
            Value::Function(f) => {
                let func = self.get_function(f)?;
                func.to_string()
            }
            Value::Iter(_) => "<iter object>".to_string(),
            Value::Task(task) => {
                let task = self.get_task(task)?;
                match task {
                    AsyncTask::Pending { .. } => "<task:pending>".to_string(),
                    AsyncTask::Sleep { .. } => "<task:pending>".to_string(),
                    AsyncTask::Timeout { .. } => "<task:pending>".to_string(),
                    AsyncTask::Gather { .. } => "<task:pending>".to_string(),
                    AsyncTask::Race { .. } => "<task:pending>".to_string(),
                    AsyncTask::AllSettled { .. } => "<task:pending>".to_string(),
                    AsyncTask::Channel(_) => "<task:pending>".to_string(),
                    AsyncTask::UserRecv { .. } => "<task:pending>".to_string(),
                    AsyncTask::Ready(_) => "<task:ready>".to_string(),
                    AsyncTask::Failed(_) => "<task:failed>".to_string(),
                    AsyncTask::Cancelled => "<task:cancelled>".to_string(),
                }
            }
            Value::StructDef(s) => {
                let def = self.get_struct_def(s)?;
                def.to_string()
            }
            Value::StructInst(s) => {
                let inst = self.get_struct_inst(s)?;
                inst.to_string()
            }
            Value::Void => "void".to_string(),
        })
    }
}

/// Statistics about the heap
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
    pub allocation_count: usize,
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
    }
}

/// Result of a garbage collection cycle
#[derive(Debug, Clone)]
pub struct GcResult {
    pub objects_freed: usize,
    pub objects_before: usize,
    pub objects_after: usize,
    pub bytes_before: usize,
    pub collections_total: usize,
}

/// GC statistics for introspection
#[derive(Debug, Clone)]
pub struct GcInfo {
    pub allocation_count: usize,
    pub bytes_allocated: usize,
    pub total_bytes_freed: usize,
    pub total_collections: usize,
    pub allocation_threshold: usize,
    pub memory_threshold: usize,
}

pub enum HeapValue<'a> {
    List(Vec<Value>),
    Tuple(&'a [Value]),
    Dict(FxHashMap<Value, Value>),
    Module(FxHashMap<Value, Value>),
    Function(WalrusFunction),
    String(&'a str),
    Iter(ValueIter),
    Task(AsyncTask),
    StructDef(StructDefinition),
    StructInst(StructInstance),
}

impl HeapValue<'_> {
    pub fn alloc(self) -> Value {
        with_arena_mut(|arena| arena.push(self))
    }
}

new_key_type! {
    pub struct ListKey;
    pub struct DictKey;
    pub struct FuncKey;
    pub struct TupleKey;
    pub struct IterKey;
    pub struct TaskKey;
    pub struct StructDefKey;
    pub struct StructInstKey;
    pub struct StringKey;
}

/// Trait for resolving arena keys to their values.
/// Returns owned/cloned data for safety (no dangling references).
/// For performance-critical code, use with_arena/with_arena_mut directly.
pub trait Resolve {
    type Output;
    fn resolve(self) -> WalrusResult<Self::Output>;
}

// Note: These Resolve implementations clone data for safety.
// The previous implementation used fabricated lifetimes with unsafe code.
// For performance-critical code, use with_arena/with_arena_mut directly.

impl Resolve for ListKey {
    type Output = Vec<Value>;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_list(self).cloned())
    }
}

impl Resolve for DictKey {
    type Output = FxHashMap<Value, Value>;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_dict(self).cloned())
    }
}

impl Resolve for FuncKey {
    type Output = WalrusFunction;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_function(self).cloned())
    }
}

impl Resolve for StringKey {
    type Output = String;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_string(self).map(|s| s.to_string()))
    }
}

impl Resolve for TupleKey {
    type Output = Vec<Value>;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_tuple(self).cloned())
    }
}

impl Resolve for StructDefKey {
    type Output = StructDefinition;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_struct_def(self).cloned())
    }
}

impl Resolve for StructInstKey {
    type Output = StructInstance;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_struct_inst(self).cloned())
    }
}

impl Resolve for TaskKey {
    type Output = AsyncTask;

    fn resolve(self) -> WalrusResult<Self::Output> {
        with_arena(|arena| arena.get_task(self).cloned())
    }
}
