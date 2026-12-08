//! The Walrus bytecode virtual machine.
//!
//! # Execution model
//!
//! The VM is a stack machine with one value stack shared by all call frames.
//! A frame's locals are the fixed-size slice of the stack that starts at its
//! `frame_pointer`, and expressions push and pop its operands above them. A
//! call's arguments are pushed where the callee's first locals go, so entering
//! a function copies nothing (as in Lua). Calls push a [`CallFrame`] instead
//! of recursing on the native stack, so the depth of Walrus recursion is
//! bounded by [`MAX_CALL_DEPTH`], not by the Rust stack.
//!
//! # Memory
//!
//! The VM owns the heap ([`ValueHolder`]). Garbage is only collected at
//! safepoints (backward jumps and function entry) and the root set is built
//! explicitly by [`VM::collect_roots`]: the running context, execution contexts
//! set aside by the scheduler, globals, tasks, and the roots of any VM further
//! up an import chain. Nothing on the heap is reachable through a Rust local
//! at a safepoint, which is what makes this precise collection sound.
//!
//! # Layout of this module
//!
//! - `mod.rs`: the dispatch loop and simple opcodes.
//! - `state.rs`: construction, stack and local access, roots, exceptions.
//! - `calls.rs`: calls, returns, method dispatch and member access.
//! - `ops.rs`: arithmetic, comparison and indexing.
//! - `modules.rs`: globals, module bindings and imports.
//! - `scheduler.rs`: async tasks and channels.
//! - `methods.rs`: built-in methods of lists, strings and dicts.

use std::collections::VecDeque;
use std::rc::Rc;

use log::{debug, log_enabled};
use rustc_hash::{FxHashMap, FxHashSet};

use instruction_set::InstructionSet;

use crate::WalrusResult;
use crate::arenas::{HeapValue, ListKey, StructInstKey, TaskKey, ValueHolder};
use crate::error::WalrusError;
use crate::function::VmFunction;
use crate::jit::{HotSpotDetector, TypeProfile, WalrusType};
use crate::source_ref::SourceRef;
use crate::value::Value;
use crate::vm::opcode::{BinaryOp, Opcode};

mod calls;
pub mod compiler;
mod debug_runtime;
pub mod debugger;
pub mod instruction_set;
mod io_pool;
#[cfg(feature = "jit")]
mod jit_support;
pub mod methods;
mod modules;
pub mod opcode;
mod ops;
pub mod optimize;
mod peephole;
mod scheduler;
mod state;
mod symbol_table;

/// Maximum number of nested Walrus calls. Deeper recursion raises a catchable
/// error instead of exhausting memory.
pub const MAX_CALL_DEPTH: usize = 100_000;

/// One function invocation.
#[derive(Debug, Clone)]
struct CallFrame {
    /// Instruction to resume at in the caller.
    return_ip: u32,
    /// The caller's local slot the result is stored in, or [`PUSH_RESULT`]
    /// to push it. An operator method called by an instruction that stores
    /// its result (`c = a + b`) stores it.
    result_slot: u32,
    /// Index into the stack where this frame's locals start.
    frame_pointer: usize,
    /// Operand stack height to restore when this frame returns.
    stack_pointer: usize,
    /// The function being executed: its bytecode, name, closed-over cells
    /// and, for functions defined in an imported module, the module whose
    /// globals it reads.
    function: Rc<VmFunction>,
    /// Struct constructors return the new instance instead of the result
    /// of `init`.
    return_override: Option<StructInstKey>,
    /// The task this frame completes when it returns (root frames of tasks).
    awaiting_task: Option<TaskKey>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CallFrame>() == 48);

/// See [`CallFrame::result_slot`].
const PUSH_RESULT: u32 = u32::MAX;

impl CallFrame {
    fn new(
        function: Rc<VmFunction>,
        return_ip: usize,
        frame_pointer: usize,
        stack_pointer: usize,
    ) -> Self {
        Self {
            // Code is addressed with `u32` operands, so an offset fits.
            return_ip: return_ip as u32,
            frame_pointer,
            stack_pointer,
            function,
            result_slot: PUSH_RESULT,
            return_override: None,
            awaiting_task: None,
        }
    }

    #[inline]
    fn code(&self) -> &Rc<InstructionSet> {
        &self.function.code
    }
}

#[derive(Debug, Clone, Copy)]
struct ExceptionHandler {
    /// Frame index where this handler was installed.
    frame_index: usize,
    /// Inclusive start of the protected instruction range.
    start_ip: usize,
    /// Exclusive end of the protected range (the catch block entry).
    end_ip: usize,
    /// Instruction where the catch block starts.
    catch_ip: usize,
    /// Stack height to restore before entering the catch block.
    stack_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskResolution {
    Pending,
    Ready(Value),
    Failed(Value),
    Cancelled,
}

/// Everything needed to resume a suspended computation.
#[derive(Debug, Default, Clone)]
struct ExecutionContext {
    stack: Vec<Value>,
    call_stack: Vec<CallFrame>,
    exception_handlers: Vec<ExceptionHandler>,
    ip: usize,
}

#[derive(Debug, Clone)]
struct SuspendedExecution {
    context: ExecutionContext,
    waiting_on: TaskKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunSignal {
    Returned(Value),
    Suspended(TaskKey),
}

/// The Walrus virtual machine. See the module documentation for an overview.
pub struct VM<'a> {
    // State of the running execution context.
    /// Locals and operands of every frame. A frame's locals start at its
    /// frame pointer, and its operands go above them.
    stack: Vec<Value>,
    call_stack: Vec<CallFrame>,
    exception_handlers: Vec<ExceptionHandler>,
    ip: usize,

    heap: ValueHolder,
    globals: Vec<Value>,
    global_names: Vec<String>,
    /// Roots owned by the VMs that are importing this one.
    inherited_roots: Vec<Value>,
    /// Contexts set aside while another one runs on this VM (for example the
    /// caller of `asyncx.yield` while queued tasks run). They are GC roots.
    saved_contexts: Vec<ExecutionContext>,
    /// Methods written in Walrus found so far, by receiver kind and name
    /// (see `methods::WALRUS_METHODS`). Their module keeps them alive.
    walrus_methods: FxHashMap<(&'static str, crate::arenas::StringKey), Value>,

    // Scheduler state.
    async_task_queue: VecDeque<TaskKey>,
    suspended_main: Option<SuspendedExecution>,
    suspended_tasks: FxHashMap<TaskKey, SuspendedExecution>,
    task_waiters: FxHashMap<TaskKey, Vec<TaskKey>>,
    /// The tasks in `task_waiters` the scheduler polls (see
    /// `refresh_waiting_tasks`).
    polled_waits: FxHashSet<TaskKey>,
    /// Worker threads send `()` here to wake the event loop.
    /// Wakes the event loop when the blocking I/O pool finishes a job.
    io_waker: std::sync::Arc<crate::stdlib::Waker>,

    source_ref: SourceRef<'a>,

    debugger: Option<debugger::Debugger>,
    debug_mode: bool,

    // JIT profiling and compilation.
    hotspot_detector: HotSpotDetector,
    type_profile: TypeProfile,
    profiling_enabled: bool,
    #[cfg(feature = "jit")]
    jit_enabled: bool,
    /// Runs before a code unit is compiled (see `jit_support`).
    #[cfg(feature = "jit")]
    jit_threshold: u32,
    /// Storage for the frames native code enters without a `CallFrame`.
    #[cfg(feature = "jit")]
    jit_pending: Box<[crate::jit::native::PendingFrame]>,
    /// An error a native call raised, on its way to the dispatch loop.
    #[cfg(feature = "jit")]
    jit_error: Option<Box<WalrusError>>,
    /// Module functions native code called that run no code, like
    /// `math.sqrt`, found by module and name (see `jit_support::LeafCall`).
    #[cfg(feature = "jit")]
    leaf_calls: Box<[Option<jit_support::LeafCall>; jit_support::LEAF_CALLS]>,
}

impl<'a> VM<'a> {
    /// Values on the stack: locals and operands.
    #[cfg(test)]
    pub(crate) fn stack_len(&self) -> usize {
        self.stack.len()
    }

    /// Run the program to completion, driving the async scheduler whenever the
    /// main context waits on a task.
    pub fn run(&mut self) -> WalrusResult<Value> {
        loop {
            match self.run_until_signal() {
                Ok(RunSignal::Returned(value)) => return Ok(value),
                Ok(RunSignal::Suspended(waiting_on)) => {
                    self.suspended_main = Some(SuspendedExecution {
                        context: self.take_context(),
                        waiting_on,
                    });

                    let mut steps = 0u32;
                    while self.suspended_main.is_some() {
                        self.refresh_waiting_tasks()?;
                        if self.resume_main_if_ready()? {
                            break;
                        }

                        if let Some(task_key) = self.next_runnable_task()? {
                            self.run_pending_task_to_completion(task_key)?;
                            // Tasks that keep each other busy must not
                            // starve sockets: look at them now and then.
                            steps += 1;
                            if steps.is_multiple_of(64) && crate::stdlib::has_parked() {
                                self.poll_io(Some(std::time::Duration::ZERO))?;
                            }
                            continue;
                        }

                        self.wait_for_scheduler_progress()?;
                    }
                }
                Err(err) => {
                    let stack_trace = self.format_stack_trace();
                    return if stack_trace.is_empty() {
                        Err(err)
                    } else {
                        Err(Box::new(WalrusError::RuntimeErrorWithStackTrace {
                            error: err,
                            stack_trace,
                        }))
                    };
                }
            }
        }
    }

    /// Execute until the current context returns or suspends. Runtime errors
    /// raised while a `try` block is active become catchable string values.
    fn run_until_signal(&mut self) -> WalrusResult<RunSignal> {
        loop {
            match self.run_inner() {
                Err(err) if !self.exception_handlers.is_empty() => {
                    let message = err.to_string();
                    let value = self.heap.push(HeapValue::String(&message));
                    self.throw_value(value)?;
                }
                outcome => return outcome,
            }
        }
    }

    /// Run the dispatch loop. Tracing, profiling and the debugger run in a
    /// separate instantiation, so the common case pays nothing for them.
    fn run_inner(&mut self) -> WalrusResult<RunSignal> {
        if self.debug_mode || self.profiling_enabled || log_enabled!(log::Level::Debug) {
            self.dispatch::<true>()
        } else {
            self.dispatch::<false>()
        }
    }

    /// The dispatch loop.
    ///
    /// The instruction pointer, the current frame's code and its frame
    /// pointer are kept in locals. `self.ip` always holds the address of the
    /// next instruction while one executes, for helpers that save it or
    /// report errors; instructions that change frames update it, and the
    /// locals are then reloaded from the new frame.
    fn dispatch<const INSTRUMENTED: bool>(&mut self) -> WalrusResult<RunSignal> {
        let trace = INSTRUMENTED && log_enabled!(log::Level::Debug);
        let profiling = INSTRUMENTED && self.profiling_enabled;
        let debugging = INSTRUMENTED && self.debug_mode;
        // Native code runs unless the debugger steps through the bytecode.
        #[cfg(feature = "jit")]
        let native = self.jit_enabled && !self.debug_mode;

        let mut code = Rc::clone(self.frame().code());
        let mut fp = self.frame().frame_pointer;
        // Whether the current code reads its globals through a module
        // binding rather than from `self.globals`.
        let mut module_globals = self.frame().function.module_binding.is_some();
        // The next instruction to execute.
        let mut pc = self.ip;
        // Whether to record the types of values instructions read, for
        // native code to assume (see `CodeJit::observe_result`).
        #[cfg(feature = "jit")]
        let mut observe = native
            && code
                .jit
                .profiling(self.jit_threshold, jit_support::ENTRY_PROFILE);

        macro_rules! reload_frame {
            () => {{
                let frame = self.frame();
                // Recursion and returns into the same function keep their
                // code: skip the reference count traffic.
                if !Rc::ptr_eq(&code, frame.code()) {
                    code = Rc::clone(frame.code());
                }
                fp = frame.frame_pointer;
                module_globals = frame.function.module_binding.is_some();
                pc = self.ip;
                #[cfg(feature = "jit")]
                {
                    observe = native
                        && code
                            .jit
                            .profiling(self.jit_threshold, jit_support::ENTRY_PROFILE);
                }
            }};
        }

        // Record the type of `$value`, which instruction `$ip` read.
        macro_rules! observe {
            ($ip:expr, $value:expr) => {
                #[cfg(feature = "jit")]
                if observe {
                    code.jit
                        .observe_result($ip, crate::jit::analysis::Ty::of(&$value));
                }
            };
        }

        macro_rules! load_global {
            ($index:expr) => {{
                let index = $index;
                let value = match self.globals.get(index) {
                    Some(&value) if !module_globals => value,
                    _ => self.load_global(index)?,
                };
                observe!(pc - 1, value);
                self.push(value);
            }};
        }

        // Replace the top two stack values `a` and `b` (pushed in that order)
        // with the value of `$result`, without popping and pushing.
        macro_rules! binary {
            (|$a:ident, $b:ident| $result:expr) => {{
                let len = self.stack.len();
                if len < 2 {
                    return Err(self.stack_underflow());
                }
                let $a = self.stack[len - 2];
                let $b = self.stack[len - 1];
                let result: Value = $result;
                self.stack[len - 2] = result;
                self.stack.truncate(len - 1);
            }};
        }

        // Run native code for the current frame from `pc`, if it has some
        // that starts there (see `jit_support`).
        macro_rules! enter_native {
            () => {
                #[cfg(feature = "jit")]
                if native
                    && code
                        .jit
                        .wants_native(self.jit_threshold, jit_support::ENTRY_PROFILE)
                {
                    self.ip = pc;
                    match self.run_native()? {
                        jit_support::Native::NotEntered => {
                            observe = code
                                .jit
                                .profiling(self.jit_threshold, jit_support::ENTRY_PROFILE);
                        }
                        jit_support::Native::Reload => reload_frame!(),
                        jit_support::Native::Finished(signal) => return Ok(signal),
                    }
                }
            };
        }

        // After a call: run the callee natively if it got a frame (and so
        // starts at 0), not a caller a built-in call returned to.
        macro_rules! enter_callee {
            () => {
                if pc == 0 {
                    enter_native!();
                }
            };
        }

        // Jump back to `$target` in the loop headed by `$header`. A backward
        // jump closes a loop iteration: count it, and collect garbage if due.
        macro_rules! back_edge {
            ($target:expr, $header:expr) => {{
                let target: usize = $target;
                if profiling {
                    // `pc` is still the instruction after the back edge.
                    self.profile_loop(&code, $header, pc - 1, pc);
                }
                self.safepoint();
                pc = target;
                enter_native!();
            }};
        }

        // Replace the top stack value `a` with `a op b`.
        macro_rules! binary_with_top {
            ($op:expr, $b:expr) => {{
                let b = $b;
                let Some(&a) = self.stack.last() else {
                    return Err(self.stack_underflow());
                };
                if let Value::StructInst(_) = a {
                    self.stack.pop();
                    struct_operator!($op, a, b, PUSH_RESULT);
                } else {
                    let result = self.binary_op($op, a, b)?;
                    if let Some(top) = self.stack.last_mut() {
                        *top = result;
                    }
                }
            }};
        }

        // `a op b` for a struct instance `a`, whose operands are off the
        // stack: call its operator method, which then runs, or fail.
        macro_rules! struct_operator {
            ($op:expr, $a:expr, $b:expr, $result_slot:expr) => {{
                self.struct_operator($op, $a, $b, $result_slot)?;
                reload_frame!();
                enter_callee!();
            }};
        }

        // `a op b` for an arithmetic operator, on the top two stack values,
        // at instruction `$ip`.
        macro_rules! arithmetic {
            ($op:expr, $ip:expr) => {{
                let len = self.stack.len();
                if len < 2 {
                    return Err(self.stack_underflow());
                }
                let (a, b) = (self.stack[len - 2], self.stack[len - 1]);
                if profiling && $op == BinaryOp::Add {
                    self.profile_operands(&code, $ip, a, b);
                }
                if let Value::StructInst(_) = a {
                    self.stack.truncate(len - 2);
                    struct_operator!($op, a, b, PUSH_RESULT);
                } else {
                    self.stack[len - 2] = self.binary_op($op, a, b)?;
                    self.stack.truncate(len - 1);
                }
            }};
        }

        loop {
            let ip = pc;
            let Some(&opcode) = code.opcodes().get(ip) else {
                return Err(ip_out_of_bounds(ip));
            };

            if debugging {
                self.ip = ip;
                if self.debugger_should_quit(&code)? {
                    return Err(Box::new(WalrusError::UnknownError {
                        message: "Debugger quit".to_string(),
                    }));
                }
            }
            if trace {
                code.disassemble_single(ip, self.function_name());
            }

            pc = ip + 1;
            self.ip = pc;

            match opcode {
                // ---------------------------------------------------------
                // Constants and literals
                // ---------------------------------------------------------
                Opcode::LoadConst(index) => self.push(code.get_constant(index)),
                Opcode::LoadConst0 => self.push(code.get_constant(0)),
                Opcode::LoadConst1 => self.push(code.get_constant(1)),
                Opcode::True => self.push(Value::bool(true)),
                Opcode::False => self.push(Value::bool(false)),
                Opcode::Void => self.push(Value::Void),
                Opcode::Closure(index) => {
                    let closure = self.make_closure(code.get_constant(index), fp)?;
                    self.push(closure);
                }
                Opcode::List(count) => {
                    let items = self.pop_many(count as usize)?;
                    let list = self.heap.push(HeapValue::List(items));
                    self.push(list);
                }
                Opcode::Tuple(count) => {
                    let start = self.stack_start_of(count as usize)?;
                    let tuple = self.heap.push(HeapValue::Tuple(&self.stack[start..]));
                    self.stack.truncate(start);
                    self.push(tuple);
                }
                Opcode::Dict(count) => {
                    let dict = self.build_dict(count as usize)?;
                    self.push(dict);
                }
                Opcode::Range => {
                    let range = self.build_range()?;
                    self.push(range);
                }

                // ---------------------------------------------------------
                // Locals, upvalues and globals
                // ---------------------------------------------------------
                Opcode::Load(index) => {
                    let value = self.read_local(fp, index)?;
                    self.push(value);
                }
                Opcode::LoadLocal0 => {
                    let value = self.read_local(fp, 0)?;
                    self.push(value);
                }
                Opcode::LoadLocal1 => {
                    let value = self.read_local(fp, 1)?;
                    self.push(value);
                }
                Opcode::LoadLocal2 => {
                    let value = self.read_local(fp, 2)?;
                    self.push(value);
                }
                Opcode::LoadLocal3 => {
                    let value = self.read_local(fp, 3)?;
                    self.push(value);
                }
                Opcode::StoreAt(index) | Opcode::Reassign(index) => {
                    let value = self.pop()?;
                    self.write_local(fp, index, value)?;
                }
                Opcode::Define(index) => {
                    let value = self.pop()?;
                    self.define_local(fp, index, value)?;
                }
                Opcode::IncrementLocal(index) | Opcode::DecrementLocal(index) => {
                    let (op, delta) = match opcode {
                        Opcode::IncrementLocal(_) => (BinaryOp::Add, 1),
                        _ => (BinaryOp::Subtract, -1),
                    };
                    match self.read_local(fp, index)? {
                        a @ Value::StructInst(_) => struct_operator!(op, a, Value::Int(1), index),
                        _ => self.add_to_local(fp, index, delta)?,
                    }
                }
                Opcode::LoadUpvalue(index) => {
                    let value = self.read_upvalue(index)?;
                    self.push(value);
                }
                Opcode::StoreUpvalue(index) => {
                    let value = self.pop()?;
                    self.write_upvalue(index, value)?;
                }
                Opcode::LoadGlobal(index) => load_global!(index as usize),
                Opcode::LoadGlobal0 => load_global!(0),
                Opcode::LoadGlobal1 => load_global!(1),
                Opcode::LoadGlobal2 => load_global!(2),
                Opcode::LoadGlobal3 => load_global!(3),
                Opcode::StoreGlobal(index) | Opcode::ReassignGlobal(index) => {
                    let value = self.pop()?;
                    self.store_global(index as usize, value)?;
                }

                // ---------------------------------------------------------
                // Stack manipulation
                // ---------------------------------------------------------
                Opcode::Pop => {
                    self.pop()?;
                }
                Opcode::Dup => {
                    let value = self.peek()?;
                    self.push(value);
                }

                // ---------------------------------------------------------
                // Control flow
                // ---------------------------------------------------------
                Opcode::Jump(target) => {
                    let target = target as usize;
                    if target < ip {
                        back_edge!(target, target);
                    } else {
                        pc = target;
                    }
                }
                Opcode::JumpIfFalse(target) => {
                    let condition = self.pop()?;
                    if !self.truthy(condition)? {
                        pc = target as usize;
                    }
                }
                Opcode::ForRangeInit(index) => {
                    let end = self.pop()?;
                    let start = self.pop()?;
                    // The counter, the end bound and the loop variable.
                    self.define_local(fp, index, start)?;
                    self.define_local(fp, index + 1, end)?;
                    self.define_local(fp, index + 2, Value::Void)?;
                }
                Opcode::ForRangeNext(exit, index) => match self.range_step(fp, index)? {
                    Some(index) => self.push(Value::Int(index)),
                    None => pc = exit as usize,
                },
                Opcode::GetIter => {
                    let value = self.pop()?;
                    if self.get_iter(value)? {
                        reload_frame!();
                        enter_native!();
                    }
                }
                Opcode::IterNext(exit, index) => {
                    let iter = self.peek()?;
                    let item = match iter {
                        Value::List(_) | Value::Tuple(_) => {
                            self.sequence_next(fp + index as usize, iter)?
                        }
                        Value::Iter(key) => self.heap.iter_next(key)?,
                        _ => {
                            return Err(Box::new(WalrusError::NotIterable {
                                type_name: iter.get_type().to_string(),
                                context: self.error_context(),
                            }));
                        }
                    };
                    match item {
                        Some(item) => self.push(item),
                        None => {
                            self.pop()?;
                            pc = exit as usize;
                        }
                    }
                }

                // ---------------------------------------------------------
                // Calls
                // ---------------------------------------------------------
                Opcode::Call(argc) => {
                    let callee = self.pop()?;
                    if profiling {
                        let call_site = crate::jit::CodeLocation::new(code.id(), ip);
                        self.profile_call(call_site, callee, argc as usize);
                    }
                    self.call_value(callee, argc as usize)?;
                    reload_frame!();
                    enter_callee!();
                }
                Opcode::TailCall(argc) => {
                    let callee = self.pop()?;
                    if let Some(signal) = self.tail_call_value(callee, argc as usize)? {
                        return Ok(signal);
                    }
                    reload_frame!();
                    enter_callee!();
                }
                Opcode::CallMethod(name, argc) => {
                    self.call_method(code.get_constant(name), argc as usize)?;
                    reload_frame!();
                    enter_callee!();
                }
                Opcode::Return => {
                    let value = self.pop()?;
                    if let Some(signal) = self.return_from_frame(value)? {
                        return Ok(signal);
                    }
                    // Native code is not entered where a call returns: the
                    // caller continues natively from its next loop header.
                    reload_frame!();
                }
                Opcode::GetMethod => {
                    let member = self.pop()?;
                    let object = self.pop()?;
                    let value = self.get_member(object, member)?;
                    observe!(ip, value);
                    self.push(value);
                }

                // ---------------------------------------------------------
                // Exceptions and async
                // ---------------------------------------------------------
                Opcode::PushExceptionHandler(catch_ip) => {
                    self.push_exception_handler(catch_ip as usize, self.stack.len());
                }
                Opcode::PopExceptionHandler => self.pop_exception_handler(),
                Opcode::Throw => {
                    let value = self.pop()?;
                    self.throw_value(value)?;
                    reload_frame!();
                }
                Opcode::Await => {
                    let awaited = self.pop()?;
                    let Value::Task(task_key) = awaited else {
                        return Err(Box::new(WalrusError::TypeMismatch {
                            expected: "task".to_string(),
                            found: awaited.get_type().to_string(),
                            context: self.error_context(),
                        }));
                    };
                    match self.poll_task_resolution(task_key)? {
                        TaskResolution::Ready(value) => self.push(value),
                        TaskResolution::Failed(error) => {
                            self.throw_value(error)?;
                            reload_frame!();
                        }
                        TaskResolution::Cancelled => {
                            let error = self.cancelled_task_error_value();
                            self.throw_value(error)?;
                            reload_frame!();
                        }
                        TaskResolution::Pending => {
                            // Re-execute the await once the task resolves.
                            self.ip = ip;
                            self.push(awaited);
                            return Ok(RunSignal::Suspended(task_key));
                        }
                    }
                }

                // ---------------------------------------------------------
                // Operators
                // ---------------------------------------------------------
                Opcode::Add => arithmetic!(BinaryOp::Add, ip),
                Opcode::Subtract => arithmetic!(BinaryOp::Subtract, ip),
                Opcode::Multiply => arithmetic!(BinaryOp::Multiply, ip),
                Opcode::Divide => arithmetic!(BinaryOp::Divide, ip),
                Opcode::Modulo => arithmetic!(BinaryOp::Modulo, ip),
                Opcode::Power => binary!(|a, b| self.binary_op(BinaryOp::Power, a, b)?),
                Opcode::BitAnd => binary!(|a, b| self.binary_op(BinaryOp::BitAnd, a, b)?),
                Opcode::BitOr => binary!(|a, b| self.binary_op(BinaryOp::BitOr, a, b)?),
                Opcode::BitXor => binary!(|a, b| self.binary_op(BinaryOp::BitXor, a, b)?),
                Opcode::ShiftLeft => binary!(|a, b| self.binary_op(BinaryOp::ShiftLeft, a, b)?),
                Opcode::ShiftRight => binary!(|a, b| self.binary_op(BinaryOp::ShiftRight, a, b)?),
                Opcode::BitNot => {
                    let a = self.pop()?;
                    let result = self.bit_not(a)?;
                    self.push(result);
                }
                Opcode::Negate => {
                    let a = self.pop()?;
                    let result = self.negate(a)?;
                    self.push(result);
                }
                Opcode::Not => {
                    let a = self.pop()?;
                    let truthy = self.truthy(a)?;
                    self.push(Value::bool(!truthy));
                }
                Opcode::And => binary!(|a, b| Value::bool(self.truthy(a)? && self.truthy(b)?)),
                Opcode::Or => binary!(|a, b| Value::bool(self.truthy(a)? || self.truthy(b)?)),
                Opcode::Equal => binary!(|a, b| self.binary_op(BinaryOp::Equal, a, b)?),
                Opcode::NotEqual => binary!(|a, b| self.binary_op(BinaryOp::NotEqual, a, b)?),
                Opcode::Less => binary!(|a, b| self.binary_op(BinaryOp::Less, a, b)?),
                Opcode::LessEqual => binary!(|a, b| self.binary_op(BinaryOp::LessEqual, a, b)?),
                Opcode::Greater => binary!(|a, b| self.binary_op(BinaryOp::Greater, a, b)?),
                Opcode::GreaterEqual => {
                    binary!(|a, b| self.binary_op(BinaryOp::GreaterEqual, a, b)?)
                }
                Opcode::Index => binary!(|object, index| {
                    let value = self.index(object, index)?;
                    observe!(ip, value);
                    value
                }),
                // `object[index] = value` is a statement: it leaves nothing.
                Opcode::StoreIndex => {
                    let value = self.pop()?;
                    let (object, index) = self.pop2()?;
                    self.store_index(object, index, value)?;
                }

                // ---------------------------------------------------------
                // Superinstructions (see peephole.rs)
                // ---------------------------------------------------------
                Opcode::BinaryLL(op, a, b) => {
                    let a = self.read_local(fp, a)?;
                    let b = self.read_local(fp, b)?;
                    if profiling && op == BinaryOp::Add {
                        self.profile_operands(&code, ip, a, b);
                    }
                    if let Value::StructInst(_) = a {
                        struct_operator!(op, a, b, PUSH_RESULT);
                    } else {
                        let result = self.binary_op(op, a, b)?;
                        self.push(result);
                    }
                }
                Opcode::BinaryLK(op, a, k) => {
                    let a = self.read_local(fp, a)?;
                    let b = code.get_constant(k);
                    if profiling && op == BinaryOp::Add {
                        self.profile_operands(&code, ip, a, b);
                    }
                    if let Value::StructInst(_) = a {
                        struct_operator!(op, a, b, PUSH_RESULT);
                    } else {
                        let result = self.binary_op(op, a, b)?;
                        self.push(result);
                    }
                }
                Opcode::BinaryLLTo(op, a, b, dst) => {
                    let a = self.read_local(fp, a)?;
                    let b = self.read_local(fp, b)?;
                    if profiling && op == BinaryOp::Add {
                        self.profile_operands(&code, ip, a, b);
                    }
                    if let Value::StructInst(_) = a {
                        struct_operator!(op, a, b, dst);
                    } else {
                        let result = self.binary_op(op, a, b)?;
                        self.write_local(fp, dst, result)?;
                    }
                }
                Opcode::BinaryLKTo(op, a, k, dst) => {
                    let a = self.read_local(fp, a)?;
                    let b = code.get_constant(k);
                    if profiling && op == BinaryOp::Add {
                        self.profile_operands(&code, ip, a, b);
                    }
                    if let Value::StructInst(_) = a {
                        struct_operator!(op, a, b, dst);
                    } else {
                        let result = self.binary_op(op, a, b)?;
                        self.write_local(fp, dst, result)?;
                    }
                }
                Opcode::BinarySL(op, b) => binary_with_top!(op, self.read_local(fp, b)?),
                Opcode::BinarySK(op, k) => binary_with_top!(op, code.get_constant(k)),
                Opcode::JumpUnlessLL(op, a, b, target) => {
                    let a = self.read_local(fp, a)?;
                    let b = self.read_local(fp, b)?;
                    if !self.compare_op(op, a, b)? {
                        pc = target as usize;
                    }
                }
                Opcode::JumpUnlessLK(op, a, k, target) => {
                    let a = self.read_local(fp, a)?;
                    if !self.compare_op(op, a, code.get_constant(k))? {
                        pc = target as usize;
                    }
                }
                Opcode::JumpIfLL(op, a, b, body) => {
                    let a = self.read_local(fp, a)?;
                    let b = self.read_local(fp, b)?;
                    if self.compare_op(op, a, b)? {
                        back_edge!(body as usize, body as usize - 1);
                    }
                }
                Opcode::JumpIfLK(op, a, k, body) => {
                    let a = self.read_local(fp, a)?;
                    if self.compare_op(op, a, code.get_constant(k))? {
                        back_edge!(body as usize, body as usize - 1);
                    }
                }
                Opcode::JumpUnless(op, target) => {
                    let (a, b) = self.pop2()?;
                    if !self.compare_op(op, a, b)? {
                        pc = target as usize;
                    }
                }
                Opcode::ForRangeStep(exit, counter, var) => match self.range_step(fp, counter)? {
                    Some(index) => self.write_local(fp, var, Value::Int(index))?,
                    None => pc = exit as usize,
                },
                Opcode::ForRangeLoop(body, counter, var) => {
                    let header = body as usize - 1;
                    if let Some(index) = self.range_step(fp, counter)? {
                        self.write_local(fp, var, Value::Int(index))?;
                        back_edge!(body as usize, header);
                    }
                }
                Opcode::Move(dst, src) => {
                    let value = self.read_local(fp, src)?;
                    self.write_local(fp, dst, value)?;
                }
                Opcode::ReturnLocal(index) => {
                    let value = self.read_local(fp, index)?;
                    if let Some(signal) = self.return_from_frame(value)? {
                        return Ok(signal);
                    }
                    // Native code is not entered where a call returns: the
                    // caller continues natively from its next loop header.
                    reload_frame!();
                }
                Opcode::CallGlobal(index, argc) => {
                    let index = index as usize;
                    let callee = match self.globals.get(index) {
                        Some(&value) if !module_globals => value,
                        _ => self.load_global(index)?,
                    };
                    if profiling {
                        let call_site = crate::jit::CodeLocation::new(code.id(), ip);
                        self.profile_call(call_site, callee, argc as usize);
                    }
                    self.call_value(callee, argc as usize)?;
                    reload_frame!();
                    enter_callee!();
                }

                // ---------------------------------------------------------
                // Output and runtime helpers
                // ---------------------------------------------------------
                Opcode::Print => {
                    let value = self.pop()?;
                    crate::host::write_output(&self.heap.stringify(value)?);
                }
                Opcode::Println => {
                    let value = self.pop()?;
                    let mut text = self.heap.stringify(value)?;
                    text.push('\n');
                    crate::host::write_output(&text);
                }
                Opcode::BuildString(count) => {
                    let start = self.stack_start_of(count as usize)?;
                    let string = self.heap.build_string(&self.stack[start..])?;
                    self.stack.truncate(start);
                    self.push(string);
                }
                Opcode::Str => {
                    let value = self.pop()?;
                    let string = match value {
                        Value::String(_) => value,
                        other => {
                            let text = self.heap.stringify(other)?;
                            self.heap.push(HeapValue::String(&text))
                        }
                    };
                    self.push(string);
                }
                Opcode::Import => {
                    let name = self.pop()?;
                    let module = self.import(name)?;
                    self.push(module);
                }
            }

            if trace {
                self.log_stack();
            }
        }
    }

    /// Record a loop iteration for hot-spot detection.
    fn profile_loop(
        &mut self,
        code: &InstructionSet,
        header_ip: usize,
        back_edge_ip: usize,
        exit_ip: usize,
    ) {
        let location = crate::jit::CodeLocation::new(code.id(), header_ip);
        if self
            .hotspot_detector
            .record_loop_iteration(location, back_edge_ip, exit_ip)
        {
            debug!("Hot loop detected at {location}");
        }
    }

    /// Advance the range loop whose counter is local `counter` (its end bound
    /// is the next local). Returns the index for this iteration, or `None`
    /// when the loop is done.
    #[inline(always)]
    /// The item of the list or tuple `sequence` at the index in stack slot
    /// `slot`, advancing the index, or `None` past the end.
    fn sequence_next(&mut self, slot: usize, sequence: Value) -> WalrusResult<Option<Value>> {
        let Some(&Value::Int(index)) = self.stack.get(slot) else {
            return Err(self.stack_underflow());
        };
        let items = match sequence {
            Value::List(list) => self.heap.get_list(list)?,
            Value::Tuple(tuple) => self.heap.get_tuple(tuple)?,
            _ => return Ok(None),
        };
        let item = usize::try_from(index)
            .ok()
            .and_then(|index| items.get(index))
            .copied();
        if item.is_some() {
            self.stack[slot] = Value::Int(index + 1);
        }
        Ok(item)
    }

    fn range_step(&mut self, fp: usize, counter: u32) -> WalrusResult<Option<i64>> {
        let slot = fp + counter as usize;
        match (self.stack.get(slot), self.stack.get(slot + 1)) {
            (Some(&Value::Int(current)), Some(&Value::Int(end))) => {
                if current < end {
                    // `current < end <= i64::MAX`, so this cannot overflow.
                    self.stack[slot] = Value::Int(current + 1);
                    Ok(Some(current))
                } else {
                    Ok(None)
                }
            }
            (current, end) => Err(self.range_bounds_error(current.copied(), end.copied())),
        }
    }

    #[cold]
    fn range_bounds_error(&self, current: Option<Value>, end: Option<Value>) -> Box<WalrusError> {
        let found = format!(
            "{} and {}",
            current.as_ref().map_or("nothing", Value::get_type),
            end.as_ref().map_or("nothing", Value::get_type)
        );
        Box::new(WalrusError::TypeMismatch {
            expected: "int and int (range bounds)".to_string(),
            found,
            context: self.error_context(),
        })
    }

    /// Record the operand types of an addition.
    fn profile_operands(&mut self, code: &InstructionSet, ip: usize, a: Value, b: Value) {
        let location = crate::jit::CodeLocation::new(code.id(), ip);
        self.type_profile
            .observe(location, WalrusType::from_value(&a));
        self.type_profile
            .observe(location, WalrusType::from_value(&b));
    }

    /// Record a call, and the argument types seen at its call site.
    fn profile_call(&mut self, call_site: crate::jit::CodeLocation, callee: Value, argc: usize) {
        let Value::Function(key) = callee else {
            return;
        };
        let Ok(crate::function::WalrusFunction::Vm(function)) = self.heap.get_function(key) else {
            return;
        };
        if self
            .hotspot_detector
            .record_function_call(function.code.id(), &function.name)
        {
            debug!("Hot function detected: {}", function.name);
        }
        let args_start = self.stack.len().saturating_sub(argc);
        for arg in &self.stack[args_start..] {
            self.type_profile
                .observe(call_site, WalrusType::from_value(arg));
        }
    }
}

/// Taking the address in the dispatch loop's own error path would keep it in
/// memory on every instruction, so the error is built out of line.
#[cold]
#[inline(never)]
fn ip_out_of_bounds(ip: usize) -> Box<WalrusError> {
    Box::new(WalrusError::UnknownError {
        message: format!("Instruction pointer {ip} is out of bounds"),
    })
}
