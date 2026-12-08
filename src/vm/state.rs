//! VM construction, operand stack and local variable access, GC roots and
//! exception unwinding.

use rustc_hash::FxHashSet;

use super::*;
use crate::arenas::push_binding_references;
use crate::error::ErrorContext;
use crate::function::{CaptureSource, VmFunction, WalrusFunction};
use crate::span::Span;
use crate::vm::instruction_set::OperandSpans;

impl<'a> VM<'a> {
    /// Create a VM that runs `code` on `heap`.
    pub fn new(source_ref: SourceRef<'a>, code: InstructionSet, heap: ValueHolder) -> Self {
        Self::with_inherited_roots(source_ref, code, heap, Vec::new())
    }

    /// Create a VM that runs while another VM (the importer) is paused.
    /// `inherited_roots` must hold every value the importer keeps alive.
    pub(crate) fn with_inherited_roots(
        source_ref: SourceRef<'a>,
        code: InstructionSet,
        heap: ValueHolder,
        inherited_roots: Vec<Value>,
    ) -> Self {
        let global_names = code.globals.get_all_names();
        let frame_size = code.frame_size();
        let main = VmFunction::new("<main>", 0, code);
        let main_frame = CallFrame::new(Rc::new(main), 0, 0, 0);

        Self {
            stack: vec![Value::Void; frame_size],
            call_stack: vec![main_frame],
            exception_handlers: Vec::new(),
            ip: 0,
            heap,
            globals: vec![Value::Void; global_names.len()],
            global_names,
            inherited_roots,
            saved_contexts: Vec::new(),
            walrus_methods: FxHashMap::default(),
            async_task_queue: VecDeque::new(),
            suspended_main: None,
            suspended_tasks: FxHashMap::default(),
            task_waiters: FxHashMap::default(),
            polled_waits: FxHashSet::default(),
            io_waker: crate::stdlib::waker(),
            source_ref,
            debugger: None,
            debug_mode: false,
            hotspot_detector: HotSpotDetector::new(),
            type_profile: TypeProfile::new(),
            profiling_enabled: false,
            #[cfg(feature = "jit")]
            jit_enabled: false,
            #[cfg(feature = "jit")]
            jit_threshold: jit_support::jit_threshold(),
            #[cfg(feature = "jit")]
            jit_pending: vec![
                crate::jit::native::PendingFrame {
                    function: std::ptr::null(),
                    return_ip: 0,
                    frame_pointer: 0,
                    stack_pointer: 0,
                };
                jit_support::NATIVE_FRAME_LIMIT
            ]
            .into_boxed_slice(),
            #[cfg(feature = "jit")]
            jit_error: None,
            #[cfg(feature = "jit")]
            leaf_calls: Box::new([None; jit_support::LEAF_CALLS]),
        }
    }

    /// The names of the globals, by index.
    pub fn global_names(&self) -> &[String] {
        &self.global_names
    }

    /// Give the heap back, for example to the importer of a module.
    pub fn into_heap(self) -> ValueHolder {
        self.heap
    }

    pub fn enable_debugger(&mut self) {
        self.debug_mode = true;
        self.debugger = Some(debugger::Debugger::new());
    }

    /// Enable or disable hot-spot profiling.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling_enabled = enabled;
    }

    /// Enable or disable compiling hot code to native code.
    #[cfg(feature = "jit")]
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        self.jit_enabled = enabled;
    }

    #[cfg(feature = "jit")]
    pub fn jit_stats(&self) -> Option<crate::jit::JitStats> {
        Some(jit_support::jit_stats())
    }

    pub fn hotspot_stats(&self) -> crate::jit::hotspot::HotSpotStats {
        self.hotspot_detector.stats()
    }

    pub fn type_profile(&self) -> &TypeProfile {
        &self.type_profile
    }

    #[inline]
    pub(crate) fn get_heap(&self) -> &ValueHolder {
        &self.heap
    }

    #[inline]
    pub(crate) fn get_heap_mut(&mut self) -> &mut ValueHolder {
        &mut self.heap
    }

    #[inline]
    pub(crate) fn source_ref(&self) -> SourceRef<'a> {
        self.source_ref.clone()
    }

    // ------------------------------------------------------------------
    // Frames and contexts
    // ------------------------------------------------------------------

    /// The active call frame. A running context always has at least one.
    #[inline(always)]
    pub(super) fn frame(&self) -> &CallFrame {
        self.call_stack
            .last()
            .expect("a running context always has a call frame")
    }

    pub(super) fn function_name(&self) -> &str {
        self.call_stack
            .last()
            .map_or("<fn>", |frame| &frame.function.name)
    }

    pub(super) fn take_context(&mut self) -> ExecutionContext {
        ExecutionContext {
            stack: std::mem::take(&mut self.stack),
            call_stack: std::mem::take(&mut self.call_stack),
            exception_handlers: std::mem::take(&mut self.exception_handlers),
            ip: self.ip,
        }
    }

    pub(super) fn restore_context(&mut self, context: ExecutionContext) {
        self.stack = context.stack;
        self.call_stack = context.call_stack;
        self.exception_handlers = context.exception_handlers;
        self.ip = context.ip;
    }

    // ------------------------------------------------------------------
    // Garbage collection
    // ------------------------------------------------------------------

    /// Every value the program can still reach without going through the heap.
    pub(crate) fn collect_roots(&self) -> Vec<Value> {
        let mut roots =
            Vec::with_capacity(self.stack.len() + self.globals.len() + self.inherited_roots.len());
        let mut seen_code = FxHashSet::default();

        let mut add_context = |roots: &mut Vec<Value>, stack: &[Value], frames: &[CallFrame]| {
            roots.extend_from_slice(stack);
            for frame in frames {
                // Recursive calls share code; trace its constants once.
                let function = &frame.function;
                if seen_code.insert(function.code.id()) {
                    roots.extend_from_slice(&function.code.constants);
                }
                if let Some(binding) = &function.module_binding {
                    push_binding_references(binding, roots);
                }
                roots.extend(function.upvalues.iter().copied().map(Value::Cell));
                roots.extend(function.bound_receiver);
                roots.extend(frame.awaiting_task.map(Value::Task));
                roots.extend(frame.return_override.map(Value::StructInst));
            }
        };

        add_context(&mut roots, &self.stack, &self.call_stack);
        for context in &self.saved_contexts {
            add_context(&mut roots, &context.stack, &context.call_stack);
        }
        if let Some(suspended) = &self.suspended_main {
            let context = &suspended.context;
            add_context(&mut roots, &context.stack, &context.call_stack);
            roots.push(Value::Task(suspended.waiting_on));
        }
        for (&task, suspended) in &self.suspended_tasks {
            let context = &suspended.context;
            add_context(&mut roots, &context.stack, &context.call_stack);
            roots.push(Value::Task(task));
            roots.push(Value::Task(suspended.waiting_on));
        }
        for (&task, waiters) in &self.task_waiters {
            roots.push(Value::Task(task));
            roots.extend(waiters.iter().copied().map(Value::Task));
        }
        roots.extend(self.async_task_queue.iter().copied().map(Value::Task));
        roots.extend_from_slice(&self.globals);
        roots.extend_from_slice(&self.inherited_roots);
        roots
    }

    /// Collect garbage if enough has been allocated since the last collection.
    /// Only called where no heap value is held outside the root set.
    #[inline(always)]
    pub(super) fn safepoint(&mut self) {
        if self.heap.should_collect() {
            self.collect_due_garbage();
        }
    }

    /// Run the collection that is due: usually of the young generation.
    #[cold]
    #[inline(never)]
    pub(crate) fn collect_due_garbage(&mut self) {
        let roots = self.collect_roots();
        self.heap.collect_due(roots);
    }

    /// Run a full collection.
    #[cold]
    #[inline(never)]
    pub(crate) fn collect_garbage(&mut self) -> crate::arenas::GcResult {
        let roots = self.collect_roots();
        self.heap.collect(roots)
    }

    // ------------------------------------------------------------------
    // Operand stack
    // ------------------------------------------------------------------

    #[inline(always)]
    pub(super) fn push(&mut self, value: Value) {
        push_value(&mut self.stack, value);
    }

    #[inline(always)]
    pub(super) fn pop(&mut self) -> WalrusResult<Value> {
        match self.stack.pop() {
            Some(value) => Ok(value),
            None => Err(self.stack_underflow()),
        }
    }

    #[inline(always)]
    pub(super) fn peek(&self) -> WalrusResult<Value> {
        match self.stack.last() {
            Some(&value) => Ok(value),
            None => Err(self.stack_underflow()),
        }
    }

    /// Truthiness, with booleans decided inline.
    #[inline(always)]
    pub(super) fn truthy(&self, value: Value) -> WalrusResult<bool> {
        match value {
            Value::Bool(b) => Ok(b.get()),
            other => self.heap.is_truthy(other),
        }
    }

    /// `a == b`, with integers and booleans compared inline.
    #[inline(always)]
    pub(super) fn equal(&self, a: Value, b: Value) -> WalrusResult<bool> {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(x == y),
            (Value::Bool(x), Value::Bool(y)) => Ok(x == y),
            _ => self.heap.values_equal(a, b),
        }
    }

    /// Pop two operands, returning them in push order (`a` was pushed first).
    #[inline(always)]
    pub(super) fn pop2(&mut self) -> WalrusResult<(Value, Value)> {
        let len = self.stack.len();
        if len < 2 {
            return Err(self.stack_underflow());
        }
        let pair = (self.stack[len - 2], self.stack[len - 1]);
        self.stack.truncate(len - 2);
        Ok(pair)
    }

    /// Index of the first of the top `count` stack values.
    #[inline]
    pub(super) fn stack_start_of(&self, count: usize) -> WalrusResult<usize> {
        self.stack
            .len()
            .checked_sub(count)
            .ok_or_else(|| self.stack_underflow())
    }

    /// Pop the top `count` values, returning them in push order.
    pub(super) fn pop_many(&mut self, count: usize) -> WalrusResult<Vec<Value>> {
        let start = self.stack_start_of(count)?;
        Ok(self.stack.split_off(start))
    }

    #[cold]
    pub(super) fn stack_underflow(&self) -> Box<WalrusError> {
        let op = self
            .call_stack
            .last()
            .and_then(|frame| frame.code().opcodes().get(self.ip.wrapping_sub(1)))
            .map_or(Opcode::Void, |op| op.operator());
        Box::new(WalrusError::StackUnderflow {
            op,
            context: self.error_context(),
        })
    }

    // ------------------------------------------------------------------
    // Locals, cells and closures
    // ------------------------------------------------------------------

    /// The value of a local that holds `value`: through its cell if captured.
    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(super) fn read_local_value(&self, value: Value) -> WalrusResult<Value> {
        match value {
            Value::Cell(cell) => self.read_captured_local(cell),
            value => Ok(value),
        }
    }

    #[inline(always)]
    pub(super) fn read_local(&self, fp: usize, index: u32) -> WalrusResult<Value> {
        match self.stack.get(fp + index as usize) {
            Some(&Value::Cell(cell)) => self.read_captured_local(cell),
            Some(&value) => Ok(value),
            None => Err(self.uninitialized_local(index)),
        }
    }

    #[inline(always)]
    pub(super) fn write_local(&mut self, fp: usize, index: u32, value: Value) -> WalrusResult<()> {
        match self.stack.get_mut(fp + index as usize) {
            Some(&mut Value::Cell(cell)) => self.write_captured_local(cell, value),
            Some(local) => {
                *local = value;
                Ok(())
            }
            None => Err(self.uninitialized_local(index)),
        }
    }

    /// Start a new variable in a local slot, replacing whatever the slot
    /// held (see `Opcode::Define`).
    #[inline(always)]
    pub(super) fn define_local(&mut self, fp: usize, index: u32, value: Value) -> WalrusResult<()> {
        match self.stack.get_mut(fp + index as usize) {
            Some(local) => {
                *local = value;
                Ok(())
            }
            None => Err(self.uninitialized_local(index)),
        }
    }

    // The slow paths of local access stay out of line, so that the many
    // instructions which inline `read_local` and `write_local` stay small.

    #[inline(never)]
    fn read_captured_local(&self, cell: ListKey) -> WalrusResult<Value> {
        self.heap.read_cell(cell)
    }

    #[inline(never)]
    fn write_captured_local(&mut self, cell: ListKey, value: Value) -> WalrusResult<()> {
        self.heap.write_cell(cell, value)
    }

    /// `local += delta` for integer locals (loop counters).
    #[inline]
    pub(super) fn add_to_local(&mut self, fp: usize, index: u32, delta: i64) -> WalrusResult<()> {
        match self.read_local(fp, index)? {
            Value::Int(value) => {
                let result = value
                    .checked_add(delta)
                    .ok_or_else(|| self.integer_overflow(if delta < 0 { "-" } else { "+" }))?;
                self.write_local(fp, index, Value::Int(result))
            }
            // `x + 1` on anything else (a float, say) means what it says.
            other => {
                let (op, step) = if delta < 0 {
                    (BinaryOp::Subtract, -delta)
                } else {
                    (BinaryOp::Add, delta)
                };
                let result = self.binary_op(op, other, Value::Int(step))?;
                self.write_local(fp, index, result)
            }
        }
    }

    #[cold]
    fn uninitialized_local(&self, index: u32) -> Box<WalrusError> {
        Box::new(WalrusError::UnknownError {
            message: format!("Read of uninitialized local slot {index}"),
        })
    }

    /// Move a local into a heap cell so closures can share it, returning the
    /// cell. Locals that are already captured keep their cell.
    fn upvalue_cell(&self, index: u32) -> WalrusResult<ListKey> {
        self.frame()
            .function
            .upvalues
            .get(index as usize)
            .copied()
            .ok_or_else(|| {
                Box::new(WalrusError::UnknownError {
                    message: format!("Upvalue {index} is not captured by this function"),
                })
            })
    }

    #[inline]
    pub(super) fn read_upvalue(&self, index: u32) -> WalrusResult<Value> {
        self.heap.read_cell(self.upvalue_cell(index)?)
    }

    #[inline]
    pub(super) fn write_upvalue(&mut self, index: u32, value: Value) -> WalrusResult<()> {
        let cell = self.upvalue_cell(index)?;
        self.heap.write_cell(cell, value)
    }

    /// Instantiate a closure from a function template constant, capturing the
    /// variables it closes over from the current frame (see [`Self::capture`]).
    pub(super) fn make_closure(&mut self, template: Value, fp: usize) -> WalrusResult<Value> {
        let upvalues = Rc::clone(&self.frame().function.upvalues);
        assert!(fp <= self.stack.len());
        // SAFETY: the current frame's locals are on the stack.
        let locals = unsafe { self.stack.as_mut_ptr().add(fp) };
        unsafe { self.capture(template, &upvalues, locals) }
    }

    /// Instantiate a closure from a function template constant, capturing
    /// the variables it closes over from the frame whose locals start at
    /// `locals` and whose function has captured `upvalues`. A captured local
    /// becomes a cell, shared by the frame and the closure.
    ///
    /// # Safety
    ///
    /// `locals` must point at the frame's locals, within the stack's buffer,
    /// and every local the template captures must be initialized.
    pub(super) unsafe fn capture(
        &mut self,
        template: Value,
        upvalues: &[ListKey],
        locals: *mut Value,
    ) -> WalrusResult<Value> {
        let Value::Function(key) = template else {
            return Err(Box::new(WalrusError::NotCallable {
                value: template.get_type().to_string(),
                context: self.error_context(),
            }));
        };
        let function = match self.heap.get_function(key)? {
            WalrusFunction::Vm(function) if !function.captures.is_empty() => Rc::clone(function),
            // Nothing to capture: the template itself is the closure.
            _ => return Ok(template),
        };

        let mut cells = Vec::with_capacity(function.captures.len());
        for &capture in function.captures.iter() {
            cells.push(match capture {
                CaptureSource::Local(index) => {
                    // SAFETY: guaranteed by the caller.
                    let local = unsafe { &mut *locals.add(index as usize) };
                    match *local {
                        Value::Cell(cell) => cell,
                        value => {
                            let cell = self.heap.alloc_cell(value);
                            *local = Value::Cell(cell);
                            cell
                        }
                    }
                }
                CaptureSource::Upvalue(index) => {
                    upvalues.get(index as usize).copied().ok_or_else(|| {
                        Box::new(WalrusError::UnknownError {
                            message: format!("Upvalue {index} is not captured by this function"),
                        })
                    })?
                }
            });
        }

        let closure = Rc::new(VmFunction {
            upvalues: cells.into(),
            ..(*function).clone()
        });
        Ok(Value::Function(
            self.heap.alloc_function(WalrusFunction::Vm(closure)),
        ))
    }

    // ------------------------------------------------------------------
    // Diagnostics
    // ------------------------------------------------------------------

    /// Source span of the instruction being executed.
    pub(super) fn current_span(&self) -> Span {
        self.call_stack.last().map_or_else(Span::default, |frame| {
            frame.code().span(self.ip.saturating_sub(1))
        })
    }

    /// Spans of the operands of the instruction being executed.
    pub(super) fn operand_spans(&self) -> OperandSpans {
        self.call_stack
            .last()
            .map(|frame| frame.code().operand_spans(self.ip.saturating_sub(1)))
            .unwrap_or_default()
    }

    /// Error context pointing at the instruction being executed.
    #[cold]
    pub(super) fn error_context(&self) -> ErrorContext {
        self.source_ref.error_context(self.current_span())
    }

    #[cold]
    pub(super) fn integer_overflow(&self, operation: &str) -> Box<WalrusError> {
        Box::new(WalrusError::IntegerOverflow {
            operation: operation.to_string(),
            context: self.error_context(),
        })
    }

    // ------------------------------------------------------------------
    // Exceptions
    // ------------------------------------------------------------------

    /// Whether `handler` still protects the code its frame is executing.
    ///
    /// Leaving a `try` block with `break`, `continue` or a jump does not pop
    /// its handler, so handlers are validated against the frame's current
    /// instruction when they are used rather than on every instruction.
    fn handler_is_live(&self, handler: &ExceptionHandler) -> bool {
        let depth = self.call_stack.len();
        if handler.frame_index >= depth {
            return false;
        }
        // The instruction the handler's frame is executing: the current one
        // for the active frame, otherwise the call it is waiting on.
        let next_ip = if handler.frame_index + 1 == depth {
            self.ip
        } else {
            self.call_stack[handler.frame_index + 1].return_ip as usize
        };
        let ip = next_ip.saturating_sub(1);
        handler.start_ip <= ip && ip < handler.end_ip
    }

    /// Drop handlers on top of the handler stack that no longer apply.
    pub(super) fn prune_exception_handlers(&mut self) {
        while let Some(handler) = self.exception_handlers.last() {
            if self.handler_is_live(handler) {
                break;
            }
            self.exception_handlers.pop();
        }
    }

    /// Install a handler for the current frame's `try` block, which starts
    /// at `self.ip` and whose catch block is at `catch_ip`.
    pub(super) fn push_exception_handler(&mut self, catch_ip: usize, stack_len: usize) {
        self.prune_exception_handlers();
        self.exception_handlers.push(ExceptionHandler {
            frame_index: self.call_stack.len() - 1,
            start_ip: self.ip,
            end_ip: catch_ip,
            catch_ip,
            stack_len,
        });
    }

    /// Remove the current frame's innermost handler, at the end of its
    /// `try` block.
    pub(super) fn pop_exception_handler(&mut self) {
        self.prune_exception_handlers();
        if self
            .exception_handlers
            .last()
            .is_some_and(|handler| handler.frame_index == self.call_stack.len() - 1)
        {
            self.exception_handlers.pop();
        }
    }

    /// Remove every handler installed by `frame_index` or a deeper frame.
    pub(super) fn clear_exception_handlers_from_frame(&mut self, frame_index: usize) {
        while self
            .exception_handlers
            .last()
            .is_some_and(|handler| handler.frame_index >= frame_index)
        {
            self.exception_handlers.pop();
        }
    }

    /// Transfer control to the innermost live `catch` block, passing it
    /// `value`. Without one, the value becomes an uncaught error.
    pub(super) fn throw_value(&mut self, value: Value) -> WalrusResult<()> {
        while let Some(handler) = self.exception_handlers.pop() {
            if !self.handler_is_live(&handler) {
                continue;
            }

            self.call_stack.truncate(handler.frame_index + 1);
            self.stack.truncate(handler.stack_len);
            self.ip = handler.catch_ip;
            self.push(value);
            return Ok(());
        }

        Err(Box::new(WalrusError::ThrownValue {
            message: self.heap.stringify(value)?,
            context: self.error_context(),
        }))
    }

    // ------------------------------------------------------------------
    // Argument conversion for native functions
    // ------------------------------------------------------------------

    pub(crate) fn value_to_string(&self, value: Value, span: Span) -> WalrusResult<String> {
        match value {
            Value::String(key) => Ok(self.heap.get_string(key)?.to_string()),
            _ => Err(self.type_mismatch("string", value, span)),
        }
    }

    pub(crate) fn value_to_int(&self, value: Value, span: Span) -> WalrusResult<i64> {
        match value {
            Value::Int(n) => Ok(n),
            _ => Err(self.type_mismatch("int", value, span)),
        }
    }

    /// Ints and floats as `f64`.
    pub(crate) fn value_to_number(&self, value: Value, span: Span) -> WalrusResult<f64> {
        match value {
            Value::Int(n) => Ok(n as f64),
            Value::Float(f) => Ok(f.get()),
            _ => Err(self.type_mismatch("number", value, span)),
        }
    }

    fn type_mismatch(&self, expected: &str, found: Value, span: Span) -> Box<WalrusError> {
        Box::new(WalrusError::TypeMismatch {
            expected: expected.to_string(),
            found: found.get_type().to_string(),
            context: self.source_ref.error_context(span),
        })
    }
}

/// `values.push(value)`, keeping `value` in registers.
///
/// `Vec::push` may call out to grow the vector, so the value has to survive
/// that call: it is spilled to the native stack and copied back with one
/// 16-byte load, which stalls on the two 8-byte stores that usually just
/// produced it. Checking the capacity first lets the compiler drop the grow
/// path from the common case.
#[inline(always)]
pub(super) fn push_value(values: &mut Vec<Value>, value: Value) {
    if values.len() < values.capacity() {
        values.push(value);
    } else {
        push_value_and_grow(values, value);
    }
}

#[cold]
#[inline(never)]
fn push_value_and_grow(values: &mut Vec<Value>, value: Value) {
    values.push(value);
}
