//! Running JIT-compiled code from the interpreter, and the runtime helpers
//! native code calls (see [`crate::jit::native`]).
//!
//! The dispatch loop offers native code a chance to run where it can take
//! over: on entry to a function and at loop headers. Code units count those
//! chances, and one that reaches the threshold is compiled on the compiler
//! thread (see [`crate::jit::worker`]) while the interpreter carries on.
//! Native code runs until it returns or reaches something it leaves to the
//! interpreter, and calls compiled functions directly.

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::mpsc::{self, Receiver, Sender};

use super::*;
use crate::arena::ArenaKey;
use crate::arenas::{DictKey, FuncKey, StringKey};
use crate::function::VmFunction;
use crate::function::{CaptureSource, WalrusFunction};
use crate::jit::analysis::{self, Ty};
use crate::jit::codegen::{CacheAddresses, CodeImage, KnownMethods, call_sites};
use crate::jit::inline::{self, Inlinee};
use crate::jit::native::{
    CallCache, CallKind, CallTarget, CompiledCode, FieldCache, Helper, HelperFn, JitContext,
    JitStats, ModuleMember, PendingFrame, Status, binary_op_from_code, operator_from_immediate,
    pending_return, pending_return_parts,
};
use crate::jit::worker::{self, Finished, Job};
use crate::structs::StructInstance;
use rustc_hash::FxHashMap;

thread_local! {
    /// Compilations this thread has queued. Any VM on the thread installs
    /// whichever have finished, so code compiled for a VM that has since
    /// finished (an imported module's) is not lost.
    static QUEUE: RefCell<Queue> = RefCell::new(Queue::new());
    static STATS: Cell<JitStats> = const {
        Cell::new(JitStats {
            compiled: 0,
            recompiled: 0,
            failed: 0,
            inlined: 0,
            compile_time: std::time::Duration::ZERO,
        })
    };
}

/// Native frames a chain of direct calls can nest on the native stack.
pub(super) const NATIVE_FRAME_LIMIT: usize = 1_000;

/// Calls and loop iterations a code unit runs before it is compiled.
const DEFAULT_THRESHOLD: u32 = 1000;
/// Entries over which the types of a function's locals are profiled before
/// it is compiled.
pub(super) const ENTRY_PROFILE: u32 = 100;
/// Failed type guards after which code is compiled again without assuming
/// the types its locals had on entry.
const GUARD_FAILURE_LIMIT: u32 = 64;

/// The compile threshold: `WALRUS_JIT_THRESHOLD` if set (0 compiles code
/// the first time it can run natively, for testing), else the default.
pub(super) fn jit_threshold() -> u32 {
    static THRESHOLD: OnceLock<u32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("WALRUS_JIT_THRESHOLD")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_THRESHOLD)
    })
}

pub(super) fn jit_stats() -> JitStats {
    STATS.with(Cell::get)
}

fn count(update: impl FnOnce(&mut JitStats)) {
    STATS.with(|stats| {
        let mut current = stats.get();
        update(&mut current);
        stats.set(current);
    });
}

/// Compilations waiting for the compiler threads.
struct Queue {
    reply: Sender<Finished>,
    finished: Receiver<Finished>,
    waiting: FxHashMap<u64, Waiting>,
    next_id: u64,
    /// [`worker::finished_count`] when the replies were last read.
    seen: u64,
}

/// What installing a compiled code unit needs that the compiler thread does
/// not.
struct Waiting {
    code: Rc<InstructionSet>,
    call_caches: Box<[CallCache]>,
    field_caches: Box<[FieldCache]>,
    misspeculations: Box<Cell<u32>>,
    max_depth: usize,
    generic: bool,
    name: Rc<str>,
    /// The functions inlined into the code, which its native code names.
    inlined: Vec<Rc<VmFunction>>,
}

impl Queue {
    fn new() -> Self {
        let (reply, finished) = mpsc::channel();
        Self {
            reply,
            finished,
            waiting: FxHashMap::default(),
            next_id: 0,
            seen: 0,
        }
    }

    /// Install the results that have come back: all of them, or until job
    /// `until` has.
    fn install(&mut self, until: Option<u64>) {
        if until.is_none() {
            // Nothing new anywhere: skip touching the channel.
            let finished = worker::finished_count();
            if finished == self.seen {
                return;
            }
            self.seen = finished;
        }
        loop {
            let finished = match until {
                Some(_) => self.finished.recv().ok(),
                None => self.finished.try_recv().ok(),
            };
            let Some(finished) = finished else {
                return;
            };
            let id = finished.id;
            if let Some(waiting) = self.waiting.remove(&id) {
                install(waiting, finished);
            }
            if until == Some(id) {
                return;
            }
        }
    }
}

fn install(waiting: Waiting, finished: Finished) {
    let Waiting {
        code,
        call_caches,
        field_caches,
        misspeculations,
        max_depth,
        generic,
        name,
        inlined,
    } = waiting;
    code.jit.set_compiling(false);
    count(|stats| stats.compile_time += finished.took);
    match finished.result {
        Ok(compiled) => {
            count(|stats| stats.inlined += compiled.inlined);
            let mut compiled = CompiledCode::new(
                compiled.entry,
                code.len(),
                &compiled.resume_points,
                // Inlined functions may need more stack when they fall back.
                compiled.max_depth.max(max_depth),
                generic,
                call_caches,
            );
            compiled.inlined = inlined.into_boxed_slice();
            compiled.field_caches = field_caches;
            compiled.misspeculations = misspeculations;
            code.jit.set_compiled(Some(Rc::new(compiled)));
            count(|stats| stats.compiled += 1);
            if generic {
                count(|stats| stats.recompiled += 1);
            }
            debug!("JIT: compiled {name} in {:?}", finished.took);
        }
        Err(err) => {
            // Generic code that failed leaves the specialized code (if any)
            // in place; anything else stays interpreted.
            if !generic || code.jit.compiled().is_none() {
                code.jit.mark_failed();
            }
            count(|stats| stats.failed += 1);
            debug!("JIT: cannot compile {name}: {err}");
        }
    }
}

/// What running native code leaves the dispatch loop to do.
pub(super) enum Native {
    /// Nothing ran: carry on as before.
    NotEntered,
    /// Native code ran: reload the current frame and continue at `self.ip`.
    Reload,
    /// The context's root frame returned.
    Finished(RunSignal),
}

impl<'a> VM<'a> {
    /// Run the current frame natively from `self.ip` if its code has native
    /// code that can start there, compiling the code first once it is hot.
    pub(super) fn run_native(&mut self) -> WalrusResult<Native> {
        let code = Rc::clone(self.frame().code());
        let Some(compiled) = self.native_code(&code) else {
            return Ok(Native::NotEntered);
        };
        let Some((resume, depth)) = compiled.resume_point(self.ip) else {
            return Ok(Native::NotEntered);
        };

        let mut context = self.new_context();
        let ctx: *mut JitContext = &mut context;
        match self.enter_framed(ctx, &compiled, resume, depth) {
            Status::Return => match self.return_from_frame(context.result)? {
                Some(signal) => Ok(Native::Finished(signal)),
                None => Ok(Native::Reload),
            },
            Status::Exit | Status::Unwind => {
                // SAFETY: native code is done with the context.
                unsafe { self.resume_interpreter(ctx) };
                Ok(Native::Reload)
            }
            Status::Error => {
                // SAFETY: as above.
                unsafe { self.materialize(ctx) };
                Err(self.jit_error.take().unwrap_or_else(|| {
                    Box::new(WalrusError::UnknownError {
                        message: "native code failed without an error".to_string(),
                    })
                }))
            }
            Status::GuardFailed => {
                self.guard_failed(&code, &compiled);
                Ok(Native::NotEntered)
            }
        }
    }

    /// The native code of `code`, which the current frame runs, compiling
    /// it once it is hot. [`CodeJit::wants_native`] has counted this run.
    ///
    /// [`CodeJit::wants_native`]: crate::jit::native::CodeJit::wants_native
    fn native_code(&mut self, code: &Rc<InstructionSet>) -> Option<Rc<CompiledCode>> {
        if let Some(compiled) = code.jit.compiled() {
            if code.jit.is_compiling() {
                // A recompilation: use it once it is done.
                QUEUE.with(|queue| queue.borrow_mut().install(None));
                return code.jit.compiled();
            }
            // Guesses about types that keep failing: stop guessing.
            if compiled.misspeculations.get() >= GUARD_FAILURE_LIMIT && !compiled.generic {
                self.compile_native(code, true);
                return code.jit.compiled();
            }
            return Some(compiled);
        }
        if code.jit.is_compiling() {
            QUEUE.with(|queue| queue.borrow_mut().install(None));
            return code.jit.compiled();
        }
        if !code.jit.is_viable() {
            return None;
        }
        // Profile the types of the locals on entry for the last stretch
        // before compiling: the code assumes them, so that it can skip
        // checking types.
        if self.ip == 0 {
            let fp = self.frame().frame_pointer;
            let locals = &self.stack[fp..fp + code.frame_size()];
            code.jit.observe_entry(locals.iter().map(Ty::of));
        }
        if code.jit.hotness() < self.jit_threshold {
            return None;
        }
        self.compile_native(code, false);
        code.jit.compiled()
    }

    /// The values at a resume point of `compiled` did not have the types it
    /// assumed. If that keeps happening, its guesses about the entry types
    /// were wrong: compile it again without guesses.
    fn guard_failed(&mut self, code: &Rc<InstructionSet>, compiled: &CompiledCode) {
        if !compiled.generic
            && compiled.guard_failed() >= GUARD_FAILURE_LIMIT
            && !code.jit.is_compiling()
        {
            self.compile_native(code, true);
        }
    }

    fn new_context(&mut self) -> JitContext {
        JitContext {
            vm: std::ptr::null_mut(),
            stack: std::ptr::null_mut(),
            stack_capacity: 0,
            globals: std::ptr::null_mut(),
            globals_len: 0,
            gc: std::ptr::null(),
            lists: std::ptr::null(),
            tuples: std::ptr::null(),
            instances: std::ptr::null(),
            pending: self.jit_pending.as_mut_ptr(),
            pending_len: 0,
            pending_capacity: self.jit_pending.len() as u64,
            materialized: 0,
            exit_ip: 0,
            exit_base: 0,
            exit_depth: 0,
            result: Value::Void,
        }
    }

    /// Point the context at the VM, its stack and its globals, which may
    /// have moved.
    ///
    /// # Safety
    ///
    /// `ctx` must point to a live context.
    unsafe fn refresh_context(&mut self, ctx: *mut JitContext) {
        let vm: *mut Self = self;
        // SAFETY: guaranteed by the caller.
        let ctx = unsafe { &mut *ctx };
        ctx.vm = vm.cast();
        ctx.stack = self.stack.as_mut_ptr();
        ctx.stack_capacity = self.stack.capacity() as u64;
        ctx.globals = self.globals.as_mut_ptr();
        ctx.globals_len = self.globals.len() as u64;
        ctx.gc = self.heap.gc_policy();
        (ctx.lists, ctx.tuples, ctx.instances) = self.heap.native_arenas();
    }

    /// Run the current frame, which has a `CallFrame`, natively from resume
    /// index `resume`, where it has `depth` operands on the stack.
    fn enter_framed(
        &mut self,
        ctx: *mut JitContext,
        compiled: &CompiledCode,
        resume: u32,
        depth: usize,
    ) -> Status {
        let frame = self.frame();
        let fp = frame.frame_pointer;
        let globals = crate::jit::native::globals_token(&frame.function);
        // Native code writes operands above the stack's length: make room.
        self.stack.reserve(compiled.max_depth);
        let base = self.stack.len() - depth;
        // SAFETY: the code was compiled for this frame's code, and `resume`
        // is one of its entries. While it runs, the VM is only reached
        // through the context, whose pointers `refresh_context` just set.
        unsafe {
            self.refresh_context(ctx);
            Status::from_raw((compiled.entry)(
                ctx,
                fp as u64,
                base as u64,
                resume,
                globals,
            ))
        }
    }

    /// Give every frame entered by a direct native call its `CallFrame`.
    ///
    /// # Safety
    ///
    /// `ctx` must point to a live context whose pending frames are valid.
    unsafe fn materialize(&mut self, ctx: *mut JitContext) {
        // SAFETY: guaranteed by the caller.
        let ctx = unsafe { &mut *ctx };
        for index in ctx.materialized..ctx.pending_len {
            // SAFETY: records below `pending_len` were written by native
            // code, and their functions are kept alive by call caches.
            let function = unsafe {
                let record = *ctx.pending.add(index as usize);
                Rc::increment_strong_count(record.function);
                (Rc::from_raw(record.function), record)
            };
            let (function, record) = function;
            let (return_ip, result_slot) = pending_return_parts(record.return_ip);
            let mut frame = CallFrame::new(
                function,
                return_ip,
                record.frame_pointer as usize,
                record.stack_pointer as usize,
            );
            frame.result_slot = result_slot.unwrap_or(PUSH_RESULT);
            self.call_stack.push(frame);
        }
        ctx.materialized = ctx.pending_len;
    }

    /// After native code exited: every native frame becomes an interpreted
    /// one, and the interpreter continues where the innermost one stopped.
    ///
    /// # Safety
    ///
    /// As for [`Self::materialize`]; the innermost frame wrote its state
    /// back as the context's exit fields describe.
    unsafe fn resume_interpreter(&mut self, ctx: *mut JitContext) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            self.materialize(ctx);
            let ctx = &*ctx;
            // Native code wrote every value below this, within the
            // stack's capacity.
            self.stack
                .set_len((ctx.exit_base + ctx.exit_depth) as usize);
            self.ip = ctx.exit_ip as usize;
        }
    }

    /// Continue in the interpreter at the start of the frame just entered.
    ///
    /// # Safety
    ///
    /// `ctx` must point to a live context.
    unsafe fn unwind_to_new_frame(&mut self, ctx: *mut JitContext) -> u32 {
        // SAFETY: guaranteed by the caller.
        let ctx = unsafe { &mut *ctx };
        ctx.exit_ip = self.ip as u64;
        ctx.exit_base = self.stack.len() as u64;
        ctx.exit_depth = 0;
        Status::Unwind as u32
    }

    /// Run the frame a call through the runtime just entered: natively when
    /// it can, filling `cache` if the function can be called directly. On
    /// return, the result goes to `out`. Returns a helper status.
    ///
    /// # Safety
    ///
    /// `ctx` must point to the live context of the calling native code,
    /// `out` to a writable value, and `cache` to a call cache or be null.
    unsafe fn run_entered_frame(
        &mut self,
        ctx: *mut JitContext,
        target: Option<CallTarget>,
        argc: usize,
        cache: *mut CallCache,
        out: *mut Value,
    ) -> u32 {
        let code = Rc::clone(self.frame().code());
        // A call from native code counts towards compiling the callee, as a
        // call in the interpreter does.
        let wanted = code.jit.wants_native(self.jit_threshold, ENTRY_PROFILE);
        let Some(compiled) = wanted.then(|| self.native_code(&code)).flatten() else {
            // SAFETY: guaranteed by the caller.
            return unsafe { self.unwind_to_new_frame(ctx) };
        };
        // SAFETY: as above.
        let context = unsafe { &mut *ctx };
        if context.pending_len >= context.pending_capacity {
            // Too deep for more native frames on the native stack.
            return unsafe { self.unwind_to_new_frame(ctx) };
        }

        let function = Rc::clone(&self.frame().function);
        // A call that went exactly as a direct call goes can be one next time.
        if let (Some(cache), Some(target)) = (unsafe { cache.as_mut() }, target)
            && function.arity == argc + usize::from(target.kind == CallKind::Instance)
            && !function.is_async
            && function.bound_receiver.is_none()
            && self.frame().return_override.is_none()
        {
            cache.fill(target, &function, &compiled, code.frame_size());
        }

        // The frame is a native frame with a `CallFrame`.
        let frame = self.frame();
        // SAFETY: `pending_len < pending_capacity`.
        unsafe {
            context
                .pending
                .add(context.pending_len as usize)
                .write(PendingFrame {
                    function: Rc::as_ptr(&frame.function),
                    return_ip: pending_return(
                        frame.return_ip as usize,
                        (frame.result_slot != PUSH_RESULT).then_some(frame.result_slot),
                    ),
                    frame_pointer: frame.frame_pointer as u64,
                    stack_pointer: frame.stack_pointer as u64,
                });
        }
        context.pending_len += 1;
        context.materialized += 1;

        let Some((resume, _)) = compiled.resume_point(0) else {
            return unsafe { self.unwind_to_new_frame(ctx) };
        };
        let status = self.enter_framed(ctx, &compiled, resume, 0);
        // SAFETY: as above.
        let context = unsafe { &mut *ctx };
        match status {
            Status::Return | Status::GuardFailed => {
                context.pending_len -= 1;
                context.materialized -= 1;
            }
            Status::Exit | Status::Unwind | Status::Error => {}
        }
        if status == Status::Return
            && let Some(frame) = self.call_stack.last_mut()
        {
            // Native code puts the result where it goes.
            frame.result_slot = PUSH_RESULT;
        }
        match status {
            Status::Return => match self.return_from_frame(context.result) {
                Ok(_) => {
                    let result = self.stack.pop().unwrap_or(Value::Void);
                    // SAFETY: guaranteed by the caller.
                    unsafe {
                        self.refresh_context(ctx);
                        out.write(result);
                    }
                    OK
                }
                Err(err) => self.fail(err),
            },
            Status::GuardFailed => {
                self.guard_failed(&code, &compiled);
                unsafe { self.unwind_to_new_frame(ctx) }
            }
            Status::Exit | Status::Unwind => Status::Unwind as u32,
            Status::Error => Status::Error as u32,
        }
    }

    /// Record an error for native code to report.
    fn fail(&mut self, err: Box<WalrusError>) -> u32 {
        self.jit_error = Some(err);
        Status::Error as u32
    }

    /// Have `code` compiled, to replace any native code it has once ready.
    /// Generic code makes no assumptions about the types of the locals on
    /// entry. Code is compiled on the compiler thread while the interpreter
    /// runs on, except with a threshold of 0 (for testing), where this waits.
    fn compile_native(&mut self, code: &Rc<InstructionSet>, generic: bool) {
        let frame_size = code.frame_size();
        let entry = match code.jit.entry_types() {
            Some(types) if !generic && types.len() == frame_size => types,
            _ => vec![Ty::Any; frame_size],
        };
        let cells = self.captured_slots(code);
        let known_methods = KnownMethods {
            len: self.heap.lookup_interned("len"),
            push: self.heap.lookup_interned("push"),
            pop: self.heap.lookup_interned("pop"),
            is_empty: self.heap.lookup_interned("is_empty"),
        };
        let image = CodeImage::new(code, known_methods, !generic);
        let analysis = match analysis::analyze(image.view(), entry, cells) {
            Ok(analysis) => analysis,
            Err(err) => {
                code.jit.mark_failed();
                count(|stats| stats.failed += 1);
                debug!("JIT: cannot compile {}: {err}", self.function_name());
                return;
            }
        };
        let mut call_caches: Box<[CallCache]> = (0..call_sites(code.opcodes()))
            .map(|_| CallCache::default())
            .collect();
        let caches = call_caches.as_mut_ptr() as usize;
        let max_depth = analysis.max_depth;
        let arity = self.frame().function.arity;
        let name = Rc::clone(&self.frame().function.name);
        let (inlined, inline) = self.inline_candidates(code, known_methods, !generic);
        let field_cache_count = code.len() + inline.iter().map(|i| i.code.len()).sum::<usize>();
        let mut field_caches: Box<[FieldCache]> = (0..field_cache_count)
            .map(|_| FieldCache::default())
            .collect();
        let field_cache_address = field_caches.as_mut_ptr() as usize;
        let misspeculations: Box<Cell<u32>> = Box::default();
        let misspeculation_address = std::ptr::from_ref::<Cell<u32>>(&misspeculations) as usize;
        code.jit.set_compiling(true);
        QUEUE.with(|queue| {
            let mut queue = queue.borrow_mut();
            let id = queue.next_id;
            queue.next_id += 1;
            queue.waiting.insert(
                id,
                Waiting {
                    code: Rc::clone(code),
                    call_caches,
                    field_caches,
                    misspeculations,
                    max_depth,
                    generic,
                    name,
                    inlined,
                },
            );
            worker::submit(Job {
                id,
                code: image,
                analysis,
                helpers: helper,
                arity,
                caches: CacheAddresses {
                    calls: caches,
                    fields: field_cache_address,
                    misspeculations: misspeculation_address,
                },
                inline,
                reply: queue.reply.clone(),
            });
            if self.jit_threshold == 0 {
                queue.install(Some(id));
            }
        });
    }

    /// What identifies the method `name` that a call with `argc` arguments
    /// on top of the stack calls, if it is a struct's method: a call cache
    /// can hold it. The receiver's struct definition decides the method.
    fn method_target(&self, name: Value, argc: usize) -> Option<CallTarget> {
        let Value::String(name) = name else {
            return None;
        };
        let object = *self.stack.get(self.stack.len().checked_sub(argc + 1)?)?;
        if let Value::Module(module) = object {
            let slot = self.heap.module_slot(module, Value::String(name)).ok()??;
            let values = self.heap.module_values(module).ok()?;
            let Value::Function(function) = *self.heap.get_list(values).ok()?.get(slot)? else {
                return None;
            };
            return Some(CallTarget {
                key: module.to_bits(),
                kind: CallKind::Module,
                member: ModuleMember {
                    values: values.to_bits(),
                    slot: slot as u64,
                    function: function.to_bits(),
                },
            });
        }
        let (def, kind) = match object {
            Value::StructDef(def) => (def, CallKind::Static),
            Value::StructInst(instance) => (
                self.heap.get_struct_inst(instance).ok()?.struct_def(),
                CallKind::Instance,
            ),
            _ => return None,
        };
        match self.heap.get_struct_def(def).ok()?.get_method(name)? {
            WalrusFunction::Vm(_) => Some(CallTarget::new(def.to_bits(), kind)),
            WalrusFunction::Native(_) => None,
        }
    }

    /// The call sites of `code`, the current frame's code, where a function
    /// can be inlined (see `jit::inline`), and the functions to keep alive
    /// while the native code exists.
    fn inline_candidates(
        &self,
        code: &InstructionSet,
        methods: KnownMethods,
        speculate: bool,
    ) -> (Vec<Rc<VmFunction>>, Vec<Inlinee>) {
        let mut functions = Vec::new();
        let mut inline = Vec::new();
        for (ip, &op) in code.opcodes().iter().enumerate() {
            let target = match op {
                Opcode::CallGlobal(index, argc) => self.global_inlinee(index, argc as usize),
                Opcode::CallMethod(name, argc) => {
                    self.method_inlinee(code.get_constant(name), argc as usize)
                }
                _ => None,
            };
            let Some((key, kind, function)) = target else {
                continue;
            };
            inline.push(Inlinee {
                ip,
                key,
                kind,
                function: Rc::as_ptr(&function) as usize,
                code: CodeImage::new(&function.code, methods, speculate),
            });
            functions.push(function);
        }
        (functions, inline)
    }

    /// The function global `index` holds, if a call of it with `argc`
    /// arguments can be inlined.
    fn global_inlinee(&self, index: u32, argc: usize) -> Option<(u64, CallKind, Rc<VmFunction>)> {
        let Value::Function(key) = *self.frame_globals().get(index as usize)? else {
            return None;
        };
        let function = self.inlinable_function(self.heap.get_function(key).ok()?, argc)?;
        Some((key.to_bits(), CallKind::Function, function))
    }

    /// The method `name` of the one struct among the globals that defines
    /// it, if a call of it with `argc` arguments can be inlined.
    fn method_inlinee(&self, name: Value, argc: usize) -> Option<(u64, CallKind, Rc<VmFunction>)> {
        let Value::String(name) = name else {
            return None;
        };
        let mut found = None;
        for &global in self.frame_globals() {
            let Value::StructDef(def) = global else {
                continue;
            };
            let Some(method) = self.heap.get_struct_def(def).ok()?.get_method(name) else {
                continue;
            };
            if found.is_some_and(|(other, _)| other != def) {
                // Which one depends on the receiver.
                return None;
            }
            found = Some((def, method));
        }
        let (def, method) = found?;
        let WalrusFunction::Vm(vm_function) = method else {
            return None;
        };
        let (kind, arity) = if vm_function.arity == argc + 1 {
            (CallKind::Instance, argc + 1)
        } else {
            (CallKind::Static, argc)
        };
        let function = self.inlinable_function(method, arity)?;
        Some((def.to_bits(), kind, function))
    }

    /// `function`, if it can be inlined into a call with `arity` locals
    /// passed.
    fn inlinable_function(
        &self,
        function: &WalrusFunction,
        arity: usize,
    ) -> Option<Rc<VmFunction>> {
        let WalrusFunction::Vm(function) = function else {
            return None;
        };
        // Inlined code reads the caller's globals: the callee must have them.
        let plain = function.is_plain_call(arity)
            && same_globals(function, &self.frame().function)
            && function.captures.is_empty()
            && function.upvalues.is_empty()
            && self
                .captured_slots(&function.code)
                .iter()
                .all(|&cell| !cell)
            && inline::inlinable(&function.code);
        plain.then(|| Rc::clone(function))
    }

    /// The local slots of `code` that closures it creates capture.
    fn captured_slots(&self, code: &InstructionSet) -> Vec<bool> {
        let mut cells = vec![false; code.frame_size()];
        for &op in code.opcodes() {
            let Opcode::Closure(index) = op else {
                continue;
            };
            let Value::Function(key) = code.get_constant(index) else {
                continue;
            };
            let Ok(WalrusFunction::Vm(function)) = self.heap.get_function(key) else {
                continue;
            };
            for &capture in function.captures.iter() {
                if let CaptureSource::Local(slot) = capture
                    && let Some(cell) = cells.get_mut(slot as usize)
                {
                    *cell = true;
                }
            }
        }
        cells
    }
}

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

const OK: u32 = 0;
const FAILED: u32 = 2;

/// The VM running the native code that called a helper, ready to run
/// instruction `ip`.
///
/// # Safety
///
/// `ctx` must be the context of native code that is still running. The VM's
/// lifetime parameter is erased: helpers only call its methods and store
/// nothing borrowed.
unsafe fn vm<'v>(ctx: *mut JitContext, ip: u32) -> &'v mut VM<'static> {
    // SAFETY: see above; the code that entered native code does not touch
    // the VM until it returns, so this is the only reference in use.
    let vm = unsafe { &mut *(*ctx).vm.cast::<VM<'static>>() };
    vm.ip = ip as usize + 1;
    vm
}

/// Store the result of an operation that produces a value.
///
/// # Safety
///
/// `out` must point to a writable value.
unsafe fn output(out: *mut Value, result: WalrusResult<Value>) -> u32 {
    match result {
        Ok(value) => {
            // SAFETY: guaranteed by the caller.
            unsafe { out.write(value) };
            OK
        }
        Err(_) => FAILED,
    }
}

fn status(result: WalrusResult<()>) -> u32 {
    if result.is_ok() { OK } else { FAILED }
}

fn answer(result: WalrusResult<bool>) -> u32 {
    match result {
        Ok(holds) => u32::from(holds),
        Err(_) => FAILED,
    }
}

/// The address of each helper.
fn helper(helper: Helper) -> HelperFn {
    match helper {
        Helper::Binary => helper_binary,
        Helper::Compare => helper_compare,
        Helper::Truthy => helper_truthy,
        Helper::Negate => helper_negate,
        Helper::StoreIndex => helper_store_index,
        Helper::Print => helper_print,
        Helper::GetMember => helper_get_member,
        Helper::IterNext => helper_iter_next,
        Helper::ToStr => helper_to_str,
        Helper::LoadGlobal => helper_load_global,
        Helper::StoreGlobal => helper_store_global,
        Helper::ReadLocal => helper_read_local,
        Helper::WriteLocal => helper_write_local,
        Helper::LoadUpvalue => helper_load_upvalue,
        Helper::StoreUpvalue => helper_store_upvalue,
        Helper::Closure => helper_closure,
        Helper::Index => helper_index,
        Helper::Collect => helper_collect,
        Helper::Call => helper_call,
        Helper::CallMethod => helper_call_method,
        Helper::Operator => helper_operator,
        Helper::StructDefOf => helper_struct_def_of,
        Helper::CallBuiltin => helper_call_builtin,
        Helper::PopFrame => helper_pop_frame,
        Helper::TailSelf => helper_tail_self,
        Helper::List => helper_list,
        Helper::Tuple => helper_tuple,
        Helper::BuildString => helper_build_string,
        Helper::PushHandler => helper_push_handler,
        Helper::PopHandler => helper_pop_handler,
        Helper::Dict => helper_dict,
        Helper::Range => helper_range,
        Helper::GetIter => helper_get_iter,
        Helper::Construct => helper_construct,
        Helper::AddField => helper_add_field,
    }
}

// Every helper has the `HelperFn` signature; `Helper` documents what each
// does with its arguments. Native code passes valid pointers to values.

unsafe extern "C" fn helper_binary(
    ctx: *mut JitContext,
    ip: u32,
    op: u32,
    a: *mut Value,
    b: *mut Value,
    out: *mut Value,
) -> u32 {
    let Some(op) = binary_op_from_code(op) else {
        return FAILED;
    };
    unsafe {
        let vm = vm(ctx, ip);
        output(out, vm.binary_op(op, *a, *b))
    }
}

unsafe extern "C" fn helper_compare(
    ctx: *mut JitContext,
    ip: u32,
    op: u32,
    a: *mut Value,
    b: *mut Value,
    _: *mut Value,
) -> u32 {
    let Some(op) = binary_op_from_code(op) else {
        return FAILED;
    };
    unsafe {
        let vm = vm(ctx, ip);
        answer(vm.compare_op(op, *a, *b))
    }
}

unsafe extern "C" fn helper_truthy(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    a: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        answer(vm.truthy(*a))
    }
}

unsafe extern "C" fn helper_negate(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    a: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        output(out, vm.negate(*a))
    }
}

unsafe extern "C" fn helper_store_index(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    object: *mut Value,
    index: *mut Value,
    value: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        status(vm.store_index(*object, *index, *value))
    }
}

unsafe extern "C" fn helper_print(
    ctx: *mut JitContext,
    ip: u32,
    newline: u32,
    a: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let Ok(text) = vm.heap.stringify(*a) else {
            return FAILED;
        };
        if newline == 1 {
            println!("{text}");
        } else {
            print!("{text}");
        }
    }
    OK
}

unsafe extern "C" fn helper_get_member(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    object: *mut Value,
    member: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        output(out, vm.get_member(*object, *member))
    }
}

unsafe extern "C" fn helper_iter_next(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    iter: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let Value::Iter(key) = *iter else {
            return FAILED;
        };
        match vm.heap.iter_next(key) {
            Ok(Some(item)) => {
                out.write(item);
                0
            }
            Ok(None) => 1,
            Err(_) => FAILED,
        }
    }
}

unsafe extern "C" fn helper_to_str(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    a: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let value = *a;
        let string = match value {
            Value::String(_) => Ok(value),
            other => vm
                .heap
                .stringify(other)
                .map(|text| vm.heap.push(HeapValue::String(&text))),
        };
        output(out, string)
    }
}

unsafe extern "C" fn helper_load_global(
    ctx: *mut JitContext,
    ip: u32,
    index: u32,
    _: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        // Which globals the frame sees depends on its `CallFrame`.
        vm.materialize(ctx);
        output(out, vm.load_global(index as usize))
    }
}

unsafe extern "C" fn helper_store_global(
    ctx: *mut JitContext,
    ip: u32,
    index: u32,
    a: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        vm.materialize(ctx);
        if vm.store_global(index as usize, *a).is_err() {
            return FAILED;
        }
        // Storing may have grown the globals.
        vm.refresh_context(ctx);
    }
    OK
}

unsafe extern "C" fn helper_read_local(
    ctx: *mut JitContext,
    ip: u32,
    slot: u32,
    _: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let value = *local_address(vm, ctx, slot);
        output(out, vm.read_local_value(value))
    }
}

unsafe extern "C" fn helper_write_local(
    ctx: *mut JitContext,
    ip: u32,
    slot: u32,
    a: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let local = local_address(vm, ctx, slot);
        match *local {
            Value::Cell(cell) => status(vm.heap.write_cell(cell, *a)),
            _ => {
                local.write(*a);
                OK
            }
        }
    }
}

/// The function and frame pointer of the frame native code is running: the
/// innermost frame entered by a native call, if any, else the current
/// frame. Frames entered by direct calls have no `CallFrame` to ask.
///
/// # Safety
///
/// `ctx` must point to a live context whose pending frames are valid.
unsafe fn running_frame<'v>(vm: &'v VM<'static>, ctx: *mut JitContext) -> (&'v VmFunction, usize) {
    // SAFETY: guaranteed by the caller; call caches, or the values being
    // called, keep the functions of pending frames alive.
    unsafe {
        let ctx = &*ctx;
        match ctx.pending_len.checked_sub(1) {
            Some(top) => {
                let record = *ctx.pending.add(top as usize);
                (&*record.function, record.frame_pointer as usize)
            }
            None => {
                let frame = vm.frame();
                (&frame.function, frame.frame_pointer)
            }
        }
    }
}

/// The cell of upvalue `index` of the function native code is running.
///
/// # Safety
///
/// As for [`running_frame`].
unsafe fn upvalue_cell(vm: &VM<'static>, ctx: *mut JitContext, index: u32) -> Option<ListKey> {
    let (function, _) = unsafe { running_frame(vm, ctx) };
    function.upvalues.get(index as usize).copied()
}

/// The address of local `slot` of the frame native code is running. Native
/// code keeps captured locals there, within the stack's capacity (though
/// perhaps above its length).
///
/// # Safety
///
/// As for [`running_frame`], and `slot` must be one of the frame's.
unsafe fn local_address(vm: &mut VM<'static>, ctx: *mut JitContext, slot: u32) -> *mut Value {
    unsafe {
        let (_, fp) = running_frame(vm, ctx);
        vm.stack.as_mut_ptr().add(fp + slot as usize)
    }
}

unsafe extern "C" fn helper_load_upvalue(
    ctx: *mut JitContext,
    ip: u32,
    index: u32,
    _: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let Some(cell) = upvalue_cell(vm, ctx, index) else {
            return FAILED;
        };
        output(out, vm.heap.read_cell(cell))
    }
}

unsafe extern "C" fn helper_store_upvalue(
    ctx: *mut JitContext,
    ip: u32,
    index: u32,
    a: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let Some(cell) = upvalue_cell(vm, ctx, index) else {
            return FAILED;
        };
        status(vm.heap.write_cell(cell, *a))
    }
}

unsafe extern "C" fn helper_closure(
    ctx: *mut JitContext,
    ip: u32,
    constant: u32,
    _: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let (function, _) = running_frame(vm, ctx);
        let template = function.code.get_constant(constant);
        let upvalues = Rc::clone(&function.upvalues);
        let locals = local_address(vm, ctx, 0);
        output(out, vm.capture(template, &upvalues, locals))
    }
}

unsafe extern "C" fn helper_index(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    object: *mut Value,
    index: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let (object, index) = (*object, *index);
        // Reading a list element is the common case: skip building an
        // error, which the interpreter does when it runs the access again.
        if let (Value::List(list), Value::Int(index)) = (object, index) {
            return match vm.heap.get_list(list) {
                Ok(items) => match super::ops::normalize_index(index, items.len()) {
                    Some(index) => {
                        out.write(items[index]);
                        OK
                    }
                    None => FAILED,
                },
                Err(_) => FAILED,
            };
        }
        output(out, vm.index(object, index))
    }
}

unsafe extern "C" fn helper_collect(
    ctx: *mut JitContext,
    ip: u32,
    depth: u32,
    _: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        // Frames root their functions' constants.
        vm.materialize(ctx);
        // Native code wrote its locals and `depth` operands back; make the
        // stack cover exactly those, so they are the roots.
        vm.stack.set_len((*ctx).exit_base as usize + depth as usize);
        vm.collect_due_garbage();
    }
    OK
}

unsafe extern "C" fn helper_push_handler(
    ctx: *mut JitContext,
    ip: u32,
    depth: u32,
    _: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        // The handler names the frame it belongs to.
        vm.materialize(ctx);
        let Opcode::PushExceptionHandler(catch_ip) = vm.frame().code().opcodes()[ip as usize]
        else {
            return FAILED;
        };
        let stack_len = (*ctx).exit_base as usize + depth as usize;
        vm.push_exception_handler(catch_ip as usize, stack_len);
    }
    OK
}

unsafe extern "C" fn helper_pop_handler(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    _: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        vm.materialize(ctx);
        vm.pop_exception_handler();
    }
    OK
}

/// The size of `VM::leaf_calls`.
pub(super) const LEAF_CALLS: usize = 64;

/// A module member that held a leaf native function: where it was, so that
/// finding it again takes one read of the module's values to check.
#[derive(Clone, Copy)]
pub(super) struct LeafCall {
    module: DictKey,
    name: StringKey,
    values: ListKey,
    slot: usize,
    function: FuncKey,
    native: crate::function::NativeFunction,
}

impl VM<'_> {
    /// The leaf native function (see `native_registry::is_leaf`) that
    /// `module` exports as `name`, if it exports one.
    fn leaf_function(
        &mut self,
        module: DictKey,
        name: StringKey,
    ) -> Option<crate::function::NativeFunction> {
        let index = (name.to_bits() ^ module.to_bits().rotate_left(7)) as usize % LEAF_CALLS;
        if let Some(call) = self.leaf_calls[index]
            && call.module == module
            && call.name == name
            && self
                .heap
                .get_list(call.values)
                .is_ok_and(|values| values.get(call.slot) == Some(&Value::Function(call.function)))
        {
            return Some(call.native);
        }
        let slot = self.heap.module_slot(module, Value::String(name)).ok()??;
        let values = self.heap.module_values(module).ok()?;
        let Some(&Value::Function(function)) = self.heap.get_list(values).ok()?.get(slot) else {
            return None;
        };
        let Ok(&WalrusFunction::Native(native)) = self.heap.get_function(function) else {
            return None;
        };
        if !crate::native_registry::is_leaf(native) {
            return None;
        }
        self.leaf_calls[index] = Some(LeafCall {
            module,
            name,
            values,
            slot,
            function,
            native,
        });
        Some(native)
    }
}

/// Make the top `JitContext::exit_base` stack values the stack, for a call.
///
/// # Safety
///
/// Native code must have written every value below that.
unsafe fn prepare_call(vm: &mut VM<'static>, ctx: *mut JitContext) {
    unsafe {
        // Every frame below the call needs its `CallFrame`: the callee's
        // goes above them.
        vm.materialize(ctx);
        vm.stack.set_len((*ctx).exit_base as usize);
    }
}

unsafe extern "C" fn helper_call(
    ctx: *mut JitContext,
    ip: u32,
    argc: u32,
    callee: *mut Value,
    cache: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        prepare_call(vm, ctx);
        let callee = *callee;
        let frames = vm.call_stack.len();
        let called = vm.call_value(callee, argc as usize);
        vm.refresh_context(ctx);
        if let Err(err) = called {
            return vm.fail(err);
        }
        if vm.call_stack.len() == frames {
            // A native function or similar: done.
            out.write(vm.stack.pop().unwrap_or(Value::Void));
            return OK;
        }
        let target = match callee {
            Value::Function(key) => Some(CallTarget::new(key.to_bits(), CallKind::Function)),
            _ => None,
        };
        vm.run_entered_frame(ctx, target, argc as usize, cache.cast(), out)
    }
}

unsafe extern "C" fn helper_call_method(
    ctx: *mut JitContext,
    ip: u32,
    argc: u32,
    name: *mut Value,
    cache: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        prepare_call(vm, ctx);
        let name = *name;
        let target = vm.method_target(name, argc as usize);
        let frames = vm.call_stack.len();
        let called = vm.call_method(name, argc as usize);
        vm.refresh_context(ctx);
        if let Err(err) = called {
            return vm.fail(err);
        }
        if vm.call_stack.len() == frames {
            out.write(vm.stack.pop().unwrap_or(Value::Void));
            return OK;
        }
        vm.run_entered_frame(ctx, target, argc as usize, cache.cast(), out)
    }
}

unsafe extern "C" fn helper_operator(
    ctx: *mut JitContext,
    ip: u32,
    immediate: u32,
    operands: *mut Value,
    cache: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let (a, b) = (*operands, *operands.add(1));
        let (Some(op), result_slot) = operator_from_immediate(immediate) else {
            return FAILED;
        };
        prepare_call(vm, ctx);
        match vm.operator_method(op, a) {
            Err(err) => return vm.fail(err),
            // No method: whatever the operator does with these operands.
            Ok(None) => {
                return match vm.binary_op(op, a, b) {
                    Ok(value) => {
                        out.write(value);
                        OK
                    }
                    Err(err) => vm.fail(err),
                };
            }
            Ok(Some(_)) => {}
        }
        let target = match a {
            Value::StructInst(instance) => vm.heap.get_struct_inst(instance).ok().map(|instance| {
                CallTarget::new(instance.struct_def().to_bits(), CallKind::Instance)
            }),
            _ => None,
        };
        let called = vm.struct_operator(op, a, b, result_slot.unwrap_or(PUSH_RESULT));
        vm.refresh_context(ctx);
        if let Err(err) = called {
            return vm.fail(err);
        }
        vm.run_entered_frame(ctx, target, 1, cache.cast(), out)
    }
}

unsafe extern "C" fn helper_call_builtin(
    ctx: *mut JitContext,
    ip: u32,
    argc: u32,
    name: *mut Value,
    object: *mut Value,
    out: *mut Value,
) -> u32 {
    /// The object is not one this helper handles.
    const OTHER: u32 = 1;
    unsafe {
        let vm = vm(ctx, ip);
        let Value::String(name) = *name else {
            return FAILED;
        };
        let args = values(object.add(1), argc);
        // The span only labels errors, and on error the interpreter runs
        // the call again with its frames in place.
        let span = crate::span::Span::default();
        let result = match *object {
            Value::List(list) => {
                methods::dispatch_list_method(&mut vm.heap, list, name, args, span, &vm.source_ref)
            }
            Value::String(string) => methods::dispatch_string_method(
                &mut vm.heap,
                string,
                name,
                args,
                span,
                &vm.source_ref,
            ),
            // An entry named like the method, which shadows it, is called
            // through the runtime.
            Value::Dict(dict) => match vm.heap.get_dict(dict) {
                Ok(entries) if entries.contains_key(&Value::String(name)) => return OTHER,
                Ok(_) => methods::dispatch_dict_method(
                    &mut vm.heap,
                    dict,
                    name,
                    args,
                    span,
                    &vm.source_ref,
                ),
                Err(_) => return FAILED,
            },
            // A function of a module, like `math.sqrt`, that runs no code.
            Value::Module(module) => {
                let Some(native) = vm.leaf_function(module, name) else {
                    return OTHER;
                };
                crate::native_registry::dispatch_native(vm, native, args, span).map(Some)
            }
            Value::Iter(iter)
                if argc == 0 && vm.heap.get_string(name).is_ok_and(|n| n == "next") =>
            {
                vm.heap
                    .iter_next(iter)
                    .map(|item| Some(item.unwrap_or(Value::Void)))
            }
            _ => return OTHER,
        };
        match result {
            Ok(Some(value)) => {
                out.write(value);
                OK
            }
            // A method written in Walrus: a call through the runtime.
            Ok(None) => OTHER,
            Err(_) => FAILED,
        }
    }
}

unsafe extern "C" fn helper_struct_def_of(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    instance: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let Value::StructInst(instance) = *instance else {
            return FAILED;
        };
        match vm.heap.get_struct_inst(instance) {
            Ok(instance) => {
                out.write(Value::StructDef(instance.struct_def()));
                OK
            }
            Err(_) => FAILED,
        }
    }
}

unsafe extern "C" fn helper_construct(
    ctx: *mut JitContext,
    ip: u32,
    argc: u32,
    def: *mut Value,
    args: *mut Value,
    out: *mut Value,
) -> u32 {
    /// Construction runs code, or the arguments do not fit: call it.
    const CALL: u32 = 1;
    unsafe {
        let vm = vm(ctx, ip);
        let Value::StructDef(key) = *def else {
            return FAILED;
        };
        let values = std::slice::from_raw_parts(args, argc as usize);
        let instance = match vm.heap.construct_struct(key, values) {
            Ok(Some(instance)) => instance,
            Ok(None) => {
                let Ok(definition) = vm.heap.get_struct_def(key) else {
                    return FAILED;
                };
                if argc != 0 || definition.field_init().is_some() || definition.init().is_some() {
                    return CALL;
                }
                let empty = StructInstance::with_capacity(key, definition.field_hint());
                vm.heap.alloc_struct_instance(empty)
            }
            Err(_) => return FAILED,
        };
        out.write(Value::StructInst(instance));
    }
    OK
}

unsafe extern "C" fn helper_add_field(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    object: *mut Value,
    name: *mut Value,
    value: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        // See `Helper::AddField`: the tag word holds the cache's address.
        let words = name.cast::<u64>();
        let cache = &mut *(words.read() as usize as *mut FieldCache);
        let Some(bits) = std::num::NonZeroU64::new(words.add(1).read()) else {
            return FAILED;
        };
        let name = StringKey::from_bits(bits);
        let Value::StructInst(key) = *object else {
            return FAILED;
        };
        let Ok(instance) = vm.heap.get_mut_struct_inst(key) else {
            return FAILED;
        };
        let before = instance.shape_address();
        let count = instance.field_count();
        instance.set_field(name, *value);
        let after = instance.shape_address();
        let added = instance.field_count() > count;
        let definition = instance.struct_def();
        if let (true, Some(from), Some(to)) = (added, before, after) {
            cache.add_from = from;
            cache.add_name = bits.get();
            cache.add_to = to;
        }
        if added && let Ok(definition) = vm.heap.get_struct_def(definition) {
            definition.note_field_count(count + 1);
        }
    }
    OK
}

unsafe extern "C" fn helper_pop_frame(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    _: *mut Value,
    _: *mut Value,
    _: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let depth = vm.call_stack.len() - 1;
        vm.call_stack.truncate(depth);
        vm.clear_exception_handlers_from_frame(depth);
        (*ctx).materialized -= 1;
    }
    OK
}

unsafe extern "C" fn helper_tail_self(
    ctx: *mut JitContext,
    ip: u32,
    argc: u32,
    callee: *mut Value,
    cache: *mut Value,
    code: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let Value::Function(key) = *callee else {
            return FAILED;
        };
        let Ok(WalrusFunction::Vm(function)) = vm.heap.get_function(key) else {
            return FAILED;
        };
        // The same code with the same arguments, globals and frame: only the
        // frame's `function` would differ, and nothing reads it but stack
        // traces, which show the same name.
        let reusable = std::ptr::eq(Rc::as_ptr(&function.code), code.cast_const().cast())
            && function.is_plain_call(argc as usize);
        if !reusable {
            return FAILED;
        }
        let cache = &mut *cache.cast::<CallCache>();
        cache.key = key.to_bits();
        // Native code checks these are the caller's globals.
        cache.globals = crate::jit::native::globals_token(function);
    }
    OK
}

/// The `count` values from `items`.
///
/// # Safety
///
/// `items` must point to `count` values native code wrote.
unsafe fn values<'v>(items: *const Value, count: u32) -> &'v [Value] {
    if count == 0 {
        return &[];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { std::slice::from_raw_parts(items, count as usize) }
}

unsafe extern "C" fn helper_list(
    ctx: *mut JitContext,
    ip: u32,
    count: u32,
    items: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let items = values(items, count).to_vec();
        output(out, Ok(vm.heap.push(HeapValue::List(items))))
    }
}

unsafe extern "C" fn helper_build_string(
    ctx: *mut JitContext,
    ip: u32,
    count: u32,
    items: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        output(out, vm.heap.build_string(values(items, count)))
    }
}

unsafe extern "C" fn helper_tuple(
    ctx: *mut JitContext,
    ip: u32,
    count: u32,
    items: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        output(
            out,
            Ok(vm.heap.push(HeapValue::Tuple(values(items, count)))),
        )
    }
}

unsafe extern "C" fn helper_dict(
    ctx: *mut JitContext,
    ip: u32,
    count: u32,
    items: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let pairs = values(items, count * 2);
        output(out, vm.dict_from_pairs(pairs))
    }
}

unsafe extern "C" fn helper_range(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    end: *mut Value,
    start: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        output(out, vm.range_from_bounds(*start, *end))
    }
}

unsafe extern "C" fn helper_get_iter(
    ctx: *mut JitContext,
    ip: u32,
    _: u32,
    value: *mut Value,
    _: *mut Value,
    out: *mut Value,
) -> u32 {
    unsafe {
        let vm = vm(ctx, ip);
        let value = *value;
        match value {
            Value::StructInst(_) => FAILED,
            // `IterNext` walks a list or tuple itself.
            Value::List(_) | Value::Tuple(_) => output(out, Ok(value)),
            _ => output(out, vm.heap.value_to_iter(value)),
        }
    }
}

/// Whether code of `a` and of `b` reads and writes the same globals: both
/// those of the VM running them, or of one module.
fn same_globals(a: &VmFunction, b: &VmFunction) -> bool {
    match (&a.module_binding, &b.module_binding) {
        (None, None) => true,
        (Some(a), Some(b)) => a.module_key == b.module_key,
        _ => false,
    }
}
