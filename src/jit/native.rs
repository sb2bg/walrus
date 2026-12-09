//! The interface between JIT-compiled code and the interpreter.
//!
//! A code unit compiles to one native function ([`NativeFn`]). The
//! interpreter calls it with a resume index: where in the code to start (see
//! [`crate::jit::analysis::Analysis::resume_points`]). Native code keeps the
//! frame's locals and operands in registers, and writes them back to the VM
//! stack whenever it hands control back to the interpreter, which carries on
//! from the same instruction. Anything it does not compile itself, it either
//! asks the runtime to do through a helper ([`Helper`]) or leaves to the
//! interpreter by returning [`Status::Exit`] before the instruction.
//!
//! Native code calls compiled functions directly, without the interpreter's
//! `CallFrame`: it records a [`PendingFrame`] instead, and the runtime turns
//! those into real frames only when something needs them (an exit to the
//! interpreter, a garbage collection, an error).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::function::VmFunction;
use crate::value::Value;
use crate::vm::opcode::BinaryOp;

/// State shared by a chain of native frames: one native function calling
/// another directly, all entered from the interpreter at the bottom.
#[repr(C)]
pub struct JitContext {
    /// The VM running the code, for helpers.
    pub vm: *mut (),
    /// The VM stack's buffer, and its capacity in values. Native code
    /// addresses frames by index, and reloads this after every call into the
    /// runtime, which may move it.
    pub stack: *mut Value,
    pub stack_capacity: u64,
    /// The VM's globals.
    pub globals: *mut Value,
    pub globals_len: u64,
    /// The heap's collection policy: whether a collection is due.
    pub gc: *const crate::gc::GcPolicy,
    /// The entries of the heap's list, tuple and struct instance arenas,
    /// which native code reads objects from (see `arena::layout`).
    pub lists: *const (),
    pub tuples: *const (),
    pub instances: *const (),
    /// Frames entered by direct native calls, innermost last. They have no
    /// `CallFrame` until something needs one (see `VM::materialize`): the
    /// first `materialized` of them do.
    pub pending: *mut PendingFrame,
    pub pending_len: u64,
    pub pending_capacity: u64,
    pub materialized: u64,
    /// Where the interpreter continues after an exit: the instruction, and
    /// the stack index and depth of the exiting frame's operands. Calls into
    /// the runtime pass the operand base the same way.
    pub exit_ip: u64,
    pub exit_base: u64,
    pub exit_depth: u64,
    /// The value a function returned.
    pub result: Value,
}

/// A frame entered by a direct native call, as a `CallFrame` would record it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PendingFrame {
    /// Kept alive by the [`CallCache`] the call went through.
    pub function: *const VmFunction,
    /// See [`pending_return`].
    pub return_ip: u64,
    pub frame_pointer: u64,
    pub stack_pointer: u64,
}

/// The function a call site called last, for calling it directly.
#[repr(C)]
pub struct CallCache {
    /// What the call site called: the payload of the function value, or for
    /// a method call, of the receiver's struct definition. 0 when empty.
    pub key: u64,
    /// What kind of call `key` identifies (see [`CallKind`]).
    pub kind: u64,
    pub entry: Option<NativeFn>,
    pub function: *const VmFunction,
    pub frame_size: u64,
    /// Stack slots the callee uses from its frame pointer: locals and
    /// operands.
    pub stack_needed: u64,
    /// The callee's globals (see [`globals_token`]).
    pub globals: u64,
    /// For a call of a module's function, where it is.
    pub member: ModuleMember,
    /// Keeps `function` alive.
    pub owner: Option<Rc<VmFunction>>,
    /// Functions the cache held before: frames entered through it may still
    /// be running them. A call site that changes callees more often than
    /// [`CallCache::MAX_REFILLS`] stops caching.
    pub retired: Vec<Rc<VmFunction>>,
}

/// The shape a field access found last, and the slot of the field there
/// (see `structs::Shape`). Native code checks the instance's shape and the
/// field name against it, and reads the slot without searching.
///
/// A store that adds a field also remembers the shape it added it to and
/// the shape that resulted, so the next instance built alike gains the
/// field in place: the new value goes in the next slot, and the instance
/// takes the new shape.
#[repr(C)]
#[derive(Default)]
pub struct FieldCache {
    /// The address of the shape; 0 when empty. Shapes are never freed.
    pub shape: usize,
    pub name: u64,
    pub slot: u64,
    /// The shape a field was added to (0 when none), the name added, and
    /// the shape after.
    pub add_from: usize,
    pub add_name: u64,
    pub add_to: usize,
}

/// How a call site's callee is identified and where its frame starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum CallKind {
    /// A function value; the frame starts at the arguments.
    Function = 0,
    /// `Def.method(args)`: a method of a struct definition, without `self`.
    /// The frame starts at the arguments, above the definition.
    Static = 1,
    /// `instance.method(args)`: the frame starts at the instance, `self`.
    Instance = 2,
    /// `module.function(args)`: the frame starts at the arguments, above
    /// the module. A module's member can change: the cache also holds where
    /// it is (see [`ModuleMember`]).
    Module = 3,
}

/// Where a module keeps a member a call site called: the key of the list of
/// its values, the slot, and the function value's payload found there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModuleMember {
    pub values: u64,
    pub slot: u64,
    pub function: u64,
}

/// What a call through the runtime called, for the call site's cache.
#[derive(Debug, Clone, Copy)]
pub struct CallTarget {
    /// See [`CallCache::key`].
    pub key: u64,
    pub kind: CallKind,
    pub member: ModuleMember,
}

impl CallTarget {
    pub fn new(key: u64, kind: CallKind) -> Self {
        Self {
            key,
            kind,
            member: ModuleMember::default(),
        }
    }
}

impl CallCache {
    pub const MAX_REFILLS: usize = 8;

    /// Hold `function`, whose value has payload `key`, compiled as `code`.
    /// Returns false if the call site changes callees too often to cache.
    pub fn fill(
        &mut self,
        target: CallTarget,
        function: &Rc<VmFunction>,
        code: &CompiledCode,
        frame_size: usize,
    ) -> bool {
        let CallTarget { key, kind, member } = target;
        if self.key == key
            && self.kind == kind as u64
            && self.member == member
            && self.function == Rc::as_ptr(function)
            && self.entry.map(|entry| entry as usize) == Some(code.entry as usize)
        {
            // Already held (the call went slowly for another reason).
            return true;
        }
        // Another function with the same native code: a closure made again
        // from the same template, say. Calls of it can go the same way, so
        // this does not count as the call site changing callees. The old
        // function needs no keeping if something else (its heap object, or
        // the frame running it) still holds it.
        let same_code = self.entry.map(|entry| entry as usize) == Some(code.entry as usize)
            && self.kind == kind as u64
            && self.member == member;
        if same_code && let Some(old) = self.owner.take_if(|old| Rc::strong_count(old) > 1) {
            drop(old);
        }
        if let Some(old) = self.owner.take() {
            if self.retired.len() >= Self::MAX_REFILLS {
                self.owner = Some(old);
                self.key = 0;
                return false;
            }
            self.retired.push(old);
        }
        self.key = key;
        self.kind = kind as u64;
        self.member = member;
        self.entry = Some(code.entry);
        self.function = Rc::as_ptr(function);
        self.frame_size = frame_size as u64;
        self.stack_needed = (frame_size + code.max_depth) as u64;
        self.globals = globals_token(function);
        self.owner = Some(Rc::clone(function));
        true
    }
}

impl Default for CallCache {
    fn default() -> Self {
        Self {
            key: 0,
            kind: 0,
            entry: None,
            function: std::ptr::null(),
            frame_size: 0,
            stack_needed: 0,
            globals: 0,
            member: ModuleMember::default(),
            owner: None,
            retired: Vec::new(),
        }
    }
}

/// Offsets of the fields native code uses.
pub mod offset {
    use super::{CallCache, FieldCache, JitContext, ModuleMember, PendingFrame};
    use std::mem::offset_of;

    pub const STACK: i32 = offset_of!(JitContext, stack) as i32;
    pub const STACK_CAPACITY: i32 = offset_of!(JitContext, stack_capacity) as i32;
    pub const GLOBALS: i32 = offset_of!(JitContext, globals) as i32;
    pub const GC: i32 = offset_of!(JitContext, gc) as i32;
    pub const LISTS: i32 = offset_of!(JitContext, lists) as i32;
    pub const TUPLES: i32 = offset_of!(JitContext, tuples) as i32;
    pub const INSTANCES: i32 = offset_of!(JitContext, instances) as i32;
    pub const GLOBALS_LEN: i32 = offset_of!(JitContext, globals_len) as i32;
    pub const PENDING: i32 = offset_of!(JitContext, pending) as i32;
    pub const PENDING_LEN: i32 = offset_of!(JitContext, pending_len) as i32;
    pub const PENDING_CAPACITY: i32 = offset_of!(JitContext, pending_capacity) as i32;
    pub const MATERIALIZED: i32 = offset_of!(JitContext, materialized) as i32;
    pub const EXIT_IP: i32 = offset_of!(JitContext, exit_ip) as i32;
    pub const EXIT_BASE: i32 = offset_of!(JitContext, exit_base) as i32;
    pub const EXIT_DEPTH: i32 = offset_of!(JitContext, exit_depth) as i32;
    pub const RESULT: i32 = offset_of!(JitContext, result) as i32;

    pub const PENDING_FUNCTION: i32 = offset_of!(PendingFrame, function) as i32;
    pub const PENDING_RETURN_IP: i32 = offset_of!(PendingFrame, return_ip) as i32;
    pub const PENDING_FRAME_POINTER: i32 = offset_of!(PendingFrame, frame_pointer) as i32;
    pub const PENDING_STACK_POINTER: i32 = offset_of!(PendingFrame, stack_pointer) as i32;
    pub const PENDING_SIZE: i32 = std::mem::size_of::<PendingFrame>() as i32;

    pub const CACHE_KEY: i32 = offset_of!(CallCache, key) as i32;
    pub const CACHE_KIND: i32 = offset_of!(CallCache, kind) as i32;
    pub const CACHE_ENTRY: i32 = offset_of!(CallCache, entry) as i32;
    pub const CACHE_FUNCTION: i32 = offset_of!(CallCache, function) as i32;
    pub const CACHE_FRAME_SIZE: i32 = offset_of!(CallCache, frame_size) as i32;
    pub const CACHE_STACK_NEEDED: i32 = offset_of!(CallCache, stack_needed) as i32;
    pub const CACHE_GLOBALS: i32 = offset_of!(CallCache, globals) as i32;
    pub const CACHE_MEMBER_VALUES: i32 =
        (offset_of!(CallCache, member) + offset_of!(ModuleMember, values)) as i32;
    pub const CACHE_MEMBER_SLOT: i32 =
        (offset_of!(CallCache, member) + offset_of!(ModuleMember, slot)) as i32;
    pub const CACHE_MEMBER_FUNCTION: i32 =
        (offset_of!(CallCache, member) + offset_of!(ModuleMember, function)) as i32;

    pub const FIELD_CACHE_SIZE: i32 = std::mem::size_of::<FieldCache>() as i32;
    pub const FIELD_CACHE_SHAPE: i32 = offset_of!(FieldCache, shape) as i32;
    pub const FIELD_CACHE_NAME: i32 = offset_of!(FieldCache, name) as i32;
    pub const FIELD_CACHE_SLOT: i32 = offset_of!(FieldCache, slot) as i32;
    pub const FIELD_CACHE_ADD_FROM: i32 = offset_of!(FieldCache, add_from) as i32;
    pub const FIELD_CACHE_ADD_NAME: i32 = offset_of!(FieldCache, add_name) as i32;
    pub const FIELD_CACHE_ADD_TO: i32 = offset_of!(FieldCache, add_to) as i32;
}

/// How native code returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Status {
    /// The function returned `JitContext::result`.
    Return = 0,
    /// The function stopped before an instruction for the interpreter to
    /// run, with its state written back (see `JitContext::exit_ip`).
    Exit = 1,
    /// The values at the resume point did not have the types the code was
    /// compiled for. Nothing ran.
    GuardFailed = 2,
    /// A function this one called exited: every native frame stops, and
    /// the interpreter continues in the innermost one.
    Unwind = 3,
    /// A call raised an error, stored in the VM.
    Error = 4,
}

impl Status {
    pub fn from_raw(raw: u32) -> Status {
        match raw {
            0 => Status::Return,
            1 => Status::Exit,
            2 => Status::GuardFailed,
            3 => Status::Unwind,
            _ => Status::Error,
        }
    }
}

/// A compiled code unit's entry point:
/// `(context, frame pointer, operand base, resume index, module bound) -> status`.
///
/// Resume index 0 is the direct call entry: the arguments are in the first
/// local slots and the other locals are taken to be void. Index `i + 1`
/// resumes at the `i`th resume point with the frame's state on the stack.
/// A module-bound frame reads its globals through the runtime.
/// Native code's entry: the context, the frame pointer, the operand base,
/// the resume index and the frame's globals (see [`globals_token`]).
pub type NativeFn = unsafe extern "C" fn(*mut JitContext, u64, u64, u32, u64) -> u32;

/// Which globals the code of `function` reads and writes, as native code is
/// told: 0 for those of the VM running it (`JitContext::globals`), or one
/// more than the key of the list of its module's values.
pub fn globals_token(function: &VmFunction) -> u64 {
    function
        .module_binding
        .as_ref()
        .map_or(0, |binding| binding.globals.to_bits() + 1)
}

/// The runtime services native code calls. Every helper has the same
/// signature, [`HelperFn`]: the context, the instruction calling it, an
/// immediate argument and three value pointers (inputs and outputs, as each
/// helper documents). Helpers return 0 when they succeed. A helper that
/// fails has no effect: native code then exits to the interpreter before the
/// instruction, which runs it again and reports the error itself. Calls are
/// the exception (see [`Helper::Call`]): what a callee did cannot be undone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Helper {
    /// `*c = *a op *b`, with the operator from [`binary_op_code`].
    Binary,
    /// Returns 1 if `*a op *b` holds and 0 if not (2 on failure).
    Compare,
    /// Returns 1 if `*a` is truthy and 0 if not (2 on failure).
    Truthy,
    /// `*c = -*a`.
    Negate,
    /// `(*a)[*b] = *c`.
    StoreIndex,
    /// Print `*a`, then a newline if the immediate is 1.
    Print,
    /// `*c = (*a).(*b)`.
    GetMember,
    /// `*c = next(*a)`. Returns 0 with the next item, 1 when the iterator is
    /// done (2 on failure).
    IterNext,
    /// `*c = str(*a)`.
    ToStr,
    /// `*c = global[imm]`.
    LoadGlobal,
    /// `global[imm] = *a`.
    StoreGlobal,
    /// `*c = local[imm]`, through its cell if it has one.
    ReadLocal,
    /// `local[imm] = *a`, through its cell if it has one.
    WriteLocal,
    /// `*c = upvalue[imm]`.
    LoadUpvalue,
    /// `upvalue[imm] = *a`.
    StoreUpvalue,
    /// `*c =` a closure of the function template in constant `imm`.
    Closure,
    /// `*c = (*a)[*b]`.
    Index,
    /// Collect garbage. The frame's locals and `imm` operands, from
    /// `JitContext::exit_base`, are on the stack.
    Collect,
    /// Call `*a` with `imm` arguments, which with everything below them are
    /// on the stack up to `JitContext::exit_base`. Fills the call cache `b`
    /// when the callee can be called directly. Returns 0 with the result
    /// in `*c`, or the status for native code to return.
    Call,
    /// Call method `*a` (a name) of the object below the `imm` arguments,
    /// like `Call`, filling the call cache `b`.
    CallMethod,
    /// `*a op *(a + 1)` where `*a` is a struct instance, with the operator
    /// from [`operator_immediate`]: calls the instance's operator method,
    /// whose frame starts at `a`, like `Call`, filling the call cache `b`.
    Operator,
    /// `*c =` the struct definition of instance `*a`. Fails for anything
    /// else.
    StructDefOf,
    /// `*c =` built-in method `*a` (a name) of the object at `b`, with the
    /// `imm` arguments after it: a method of a list or string, or an
    /// iterator's `next`, which run no code of the program. Returns 1,
    /// changing nothing, for any other object (call it with `CallMethod`).
    CallBuiltin,
    /// Pop the innermost pending frame's `CallFrame`, after a direct call
    /// to a frame that was materialized returned.
    PopFrame,
    /// Returns 0 if a tail call of `*a` with `imm` arguments can reuse the
    /// frame running the code at `c` (an `InstructionSet`) in place,
    /// recording `*a` in the call cache `b` so later calls skip this.
    TailSelf,
    /// `*c =` a list of the `imm` values from `a`.
    List,
    /// `*c =` a tuple of the `imm` values from `a`.
    Tuple,
    /// `*c =` the string forms of the `imm` values from `a`, joined.
    BuildString,
    /// Install the handler of the `try` block whose `PushExceptionHandler`
    /// is at `ip`, with `imm` operands below it; `JitContext::exit_base` is
    /// the frame's operand base.
    PushHandler,
    /// Remove the frame's innermost handler, as `PopExceptionHandler` does.
    PopHandler,
    /// `*c =` a dict of the `imm` key/value pairs from `a`.
    Dict,
    /// `*c = *b..*a`.
    Range,
    /// `*c = iter(*a)`. Fails, changing nothing, for a struct instance,
    /// whose `iter` method the interpreter runs in a frame.
    GetIter,
    /// `*c =` a new instance of struct definition `*a`, called with the
    /// `imm` arguments from `b`. Returns 1, changing nothing, unless the
    /// definition has no `init` method and `imm` is 0, or its `init` only
    /// sets its `imm` declared fields (otherwise call it with `Call`).
    Construct,
    /// `(*a)[name] = *c`, where `*b` holds the address of the instruction's
    /// `FieldCache` in place of its tag and the name in its payload. Fills
    /// the cache's `add_*` entries when the store added a field and moved
    /// the instance from one shape to another.
    AddField,
}

pub type HelperFn =
    unsafe extern "C" fn(*mut JitContext, u32, u32, *mut Value, *mut Value, *mut Value) -> u32;

const BINARY_OPS: [BinaryOp; 18] = [
    BinaryOp::Add,
    BinaryOp::Subtract,
    BinaryOp::Multiply,
    BinaryOp::Divide,
    BinaryOp::Modulo,
    BinaryOp::Power,
    BinaryOp::BitAnd,
    BinaryOp::BitOr,
    BinaryOp::BitXor,
    BinaryOp::ShiftLeft,
    BinaryOp::ShiftRight,
    BinaryOp::Equal,
    BinaryOp::NotEqual,
    BinaryOp::Less,
    BinaryOp::LessEqual,
    BinaryOp::Greater,
    BinaryOp::GreaterEqual,
    BinaryOp::Index,
];

/// The immediate that passes `op` to a helper.
pub fn binary_op_code(op: BinaryOp) -> u32 {
    BINARY_OPS
        .iter()
        .position(|&candidate| candidate == op)
        .expect("every operator is listed") as u32
}

/// The operator [`binary_op_code`] encoded.
pub fn binary_op_from_code(code: u32) -> Option<BinaryOp> {
    BINARY_OPS.get(code as usize).copied()
}

/// The immediate of [`Helper::Operator`]: the operator's code, and the
/// local the result goes to, if not on the stack.
pub fn operator_immediate(op: BinaryOp, result_slot: Option<u32>) -> u32 {
    binary_op_code(op) | result_slot.map_or(0, |slot| (slot + 1) << 8)
}

/// The operator and result local of a [`Helper::Operator`] immediate.
pub fn operator_from_immediate(immediate: u32) -> (Option<BinaryOp>, Option<u32>) {
    let slot = immediate >> 8;
    (binary_op_from_code(immediate & 0xff), slot.checked_sub(1))
}

/// A [`PendingFrame::return_ip`] that also says which local of the caller
/// the callee's result goes to, if not on the stack.
pub fn pending_return(return_ip: usize, result_slot: Option<u32>) -> u64 {
    return_ip as u64 | result_slot.map_or(0, |slot| u64::from(slot + 1) << 32)
}

/// The return address and result local of a [`pending_return`].
pub fn pending_return_parts(encoded: u64) -> (usize, Option<u32>) {
    let slot = (encoded >> 32) as u32;
    (
        (encoded & u64::from(u32::MAX)) as usize,
        slot.checked_sub(1),
    )
}

/// A compiled code unit.
pub struct CompiledCode {
    pub entry: NativeFn,
    /// The resume index of each instruction, or `u32::MAX` where native code
    /// cannot be entered.
    resume_index: Box<[u32]>,
    /// The operand stack depth at each resume point, by resume index.
    resume_depth: Box<[u32]>,
    /// The most operands the code keeps on the stack.
    pub max_depth: usize,
    /// Compiled without assumptions about the types of the locals on entry.
    pub generic: bool,
    /// One cache per call site, which the code addresses directly.
    pub call_caches: Box<[CallCache]>,
    /// One cache per instruction of the code and of the functions inlined
    /// into it, for field accesses; the code addresses them directly.
    pub field_caches: Box<[FieldCache]>,
    /// The functions inlined into the code: when inlined code falls back to
    /// the interpreter, it makes a frame for one.
    pub inlined: Box<[Rc<VmFunction>]>,
    guard_failures: Cell<u32>,
    /// How often the types the code assumed values read have were wrong
    /// (see `analysis::speculated`); the code counts them itself.
    pub misspeculations: Box<Cell<u32>>,
}

impl CompiledCode {
    pub fn new(
        entry: NativeFn,
        code_len: usize,
        resume_points: &[(usize, usize)],
        max_depth: usize,
        generic: bool,
        call_caches: Box<[CallCache]>,
    ) -> Self {
        let mut resume_index = vec![u32::MAX; code_len].into_boxed_slice();
        let mut resume_depth = Vec::with_capacity(resume_points.len());
        for (index, &(ip, depth)) in resume_points.iter().enumerate() {
            // Index 0 is the direct call entry.
            resume_index[ip] = index as u32 + 1;
            resume_depth.push(depth as u32);
        }
        Self {
            entry,
            resume_index,
            resume_depth: resume_depth.into_boxed_slice(),
            max_depth,
            generic,
            call_caches,
            field_caches: Box::default(),
            inlined: Box::default(),
            guard_failures: Cell::new(0),
            misspeculations: Box::default(),
        }
    }

    /// The resume index of `ip` and the operand stack depth there, if native
    /// code can be entered at `ip`.
    #[inline]
    pub fn resume_point(&self, ip: usize) -> Option<(u32, usize)> {
        let index = *self.resume_index.get(ip)?;
        let depth = *self.resume_depth.get(index.checked_sub(1)? as usize)?;
        Some((index, depth as usize))
    }

    /// Count a failed type guard; returns the count so far.
    pub fn guard_failed(&self) -> u32 {
        let failures = self.guard_failures.get().saturating_add(1);
        self.guard_failures.set(failures);
        failures
    }
}

/// The JIT state of one code unit: how often it ran, the types its locals
/// had on entry so far, and its native code once compiled.
#[derive(Default)]
pub struct CodeJit {
    hotness: Cell<u32>,
    failed: Cell<bool>,
    /// A compilation is on its way.
    compiling: Cell<bool>,
    /// The code has native code, or will soon: `compiled` or `compiling`.
    active: Cell<bool>,
    compiled: RefCell<Option<Rc<CompiledCode>>>,
    /// Code replaced by a recompilation. Native frames may still be running
    /// it, and its call caches with it, so it is kept.
    retired: RefCell<Vec<Rc<CompiledCode>>>,
    entry_types: RefCell<Option<Vec<super::analysis::Ty>>>,
    /// The types of the values instructions that read them (fields,
    /// elements, globals) produced while the code was profiled, by
    /// instruction; `Bottom` where none ran. Native code assumes them.
    results: RefCell<Vec<super::analysis::Ty>>,
}

impl CodeJit {
    #[inline]
    pub fn compiled(&self) -> Option<Rc<CompiledCode>> {
        self.compiled.borrow().clone()
    }

    pub fn set_compiled(&self, code: Option<Rc<CompiledCode>>) {
        self.active.set(code.is_some() || self.compiling.get());
        let old = std::mem::replace(&mut *self.compiled.borrow_mut(), code);
        self.retired.borrow_mut().extend(old);
    }

    /// Whether the code may still be compiled, or has been.
    #[inline]
    pub fn is_viable(&self) -> bool {
        !self.failed.get()
    }

    #[inline]
    pub fn is_compiling(&self) -> bool {
        self.compiling.get()
    }

    pub fn set_compiling(&self, compiling: bool) {
        self.compiling.set(compiling);
        self.active
            .set(compiling || self.compiled.borrow().is_some());
    }

    /// Whether the interpreter should offer native code a chance to run:
    /// the code has (or is getting) native code, or is close enough to
    /// `threshold` that the runtime profiles it. Counts one run otherwise.
    #[inline(always)]
    pub fn wants_native(&self, threshold: u32, profile: u32) -> bool {
        if self.active.get() {
            return true;
        }
        if self.failed.get() {
            return false;
        }
        let hotness = self.hotness.get().saturating_add(1);
        self.hotness.set(hotness);
        hotness.saturating_add(profile) >= threshold
    }

    pub fn mark_failed(&self) {
        self.failed.set(true);
        self.set_compiled(None);
    }

    /// How often the code ran so far.
    #[inline]
    pub fn hotness(&self) -> u32 {
        self.hotness.get()
    }

    /// Record the types the locals had on one entry.
    pub fn observe_entry(&self, types: impl Iterator<Item = super::analysis::Ty>) {
        let mut seen = self.entry_types.borrow_mut();
        match seen.as_mut() {
            None => *seen = Some(types.collect()),
            Some(seen) => {
                for (seen, ty) in seen.iter_mut().zip(types) {
                    *seen = seen.join(ty);
                }
            }
        }
    }

    pub fn entry_types(&self) -> Option<Vec<super::analysis::Ty>> {
        self.entry_types.borrow().clone()
    }

    /// Whether the interpreter profiles the code for native code: it is
    /// within `profile` runs of `threshold`, and not compiled yet.
    #[inline]
    pub fn profiling(&self, threshold: u32, profile: u32) -> bool {
        !self.active.get()
            && !self.failed.get()
            && self.hotness.get().saturating_add(profile) >= threshold
    }

    /// Record the type of the value instruction `ip` produced.
    pub fn observe_result(&self, ip: usize, ty: super::analysis::Ty) {
        let mut results = self.results.borrow_mut();
        if results.len() <= ip {
            results.resize(ip + 1, super::analysis::Ty::Bottom);
        }
        results[ip] = results[ip].join(ty);
    }

    pub fn result_types(&self) -> Vec<super::analysis::Ty> {
        self.results.borrow().clone()
    }
}

impl std::fmt::Debug for CodeJit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodeJit")
            .field("hotness", &self.hotness.get())
            .field("failed", &self.failed.get())
            .field("compiling", &self.compiling.get())
            .field("compiled", &self.compiled.borrow().is_some())
            .finish()
    }
}

/// A copy of a code unit starts cold: its JIT state is not shared.
impl Clone for CodeJit {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Counts of what the JIT did, for `--jit-stats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct JitStats {
    pub compiled: usize,
    pub recompiled: usize,
    pub failed: usize,
    /// Call sites with the callee's code inlined.
    pub inlined: usize,
    /// Time the compiler threads spent compiling, failures included.
    pub compile_time: std::time::Duration,
}

impl std::fmt::Display for JitStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "=== JIT Statistics ===")?;
        writeln!(f, "Functions compiled: {}", self.compiled)?;
        writeln!(f, "Recompiled without type guesses: {}", self.recompiled)?;
        writeln!(f, "Call sites inlined: {}", self.inlined)?;
        writeln!(f, "Failed to compile: {}", self.failed)?;
        write!(
            f,
            "Time compiling: {:.1} ms",
            self.compile_time.as_secs_f64() * 1000.0
        )
    }
}
