//! Calls, returns, method dispatch and member access.

use smallvec::SmallVec;

use super::*;
use crate::arenas::{DictKey, StringKey, StructDefKey, StructInstKey};
use crate::function::{NativeFunction, VmFunction, WalrusFunction};
use crate::structs::StructInstance;

/// What it takes to run a callee.
enum Callee {
    /// A bytecode function. Its arguments are still on the stack and it runs
    /// in a new (or reused) call frame.
    Frame(FrameSetup),
    /// The call has already produced its result.
    Done(Value),
}

/// A bytecode function about to be entered.
struct FrameSetup {
    function: Rc<VmFunction>,
    /// Value placed in local 0 before the arguments (`self` for methods).
    receiver: Option<Value>,
    /// See [`CallFrame::return_override`].
    return_override: Option<StructInstKey>,
}

impl FrameSetup {
    fn new(function: Rc<VmFunction>) -> Self {
        let receiver = function.bound_receiver;
        Self {
            function,
            receiver,
            return_override: None,
        }
    }
}

impl<'a> VM<'a> {
    /// Call `callee` with the top `argc` stack values as arguments. Either
    /// enters a new frame or pushes the result.
    pub(super) fn call_value(&mut self, callee: Value, argc: usize) -> WalrusResult<()> {
        // Fast path: a plain bytecode function given the right arguments.
        if let Value::Function(key) = callee
            && let Ok(WalrusFunction::Vm(function)) = self.heap.get_function(key)
            && function.is_plain_call(argc)
        {
            let function = Rc::clone(function);
            let args_start = self.stack_start_of(argc)?;
            return self.enter_frame(function, None, args_start, args_start);
        }

        match self.resolve_call(callee, argc)? {
            Callee::Frame(setup) => {
                let args_start = self.stack.len() - argc;
                self.push_frame(setup, args_start, args_start)
            }
            Callee::Done(value) => {
                self.push(value);
                Ok(())
            }
        }
    }

    /// Like [`Self::call_value`] for a call in tail position: a bytecode
    /// callee reuses the current frame, and any other result returns from it.
    pub(super) fn tail_call_value(
        &mut self,
        callee: Value,
        argc: usize,
    ) -> WalrusResult<Option<RunSignal>> {
        match self.resolve_call(callee, argc)? {
            Callee::Frame(setup) => {
                self.replace_frame(setup, argc);
                Ok(None)
            }
            Callee::Done(value) => self.return_from_frame(value),
        }
    }

    /// Check the arguments of a call and run whatever does not need a frame.
    fn resolve_call(&mut self, callee: Value, argc: usize) -> WalrusResult<Callee> {
        let args_start = self.stack_start_of(argc)?;
        match callee {
            Value::Function(key) => match self.heap.get_function(key)? {
                WalrusFunction::Vm(function) => {
                    let expected = function.call_arity();
                    if argc != expected {
                        return Err(self.arg_count_error(&function.name, expected, argc));
                    }
                    if function.is_async {
                        let args = self.stack.split_off(args_start);
                        return Ok(Callee::Done(self.create_task_for_function_key(key, args)));
                    }
                    Ok(Callee::Frame(FrameSetup::new(Rc::clone(function))))
                }
                WalrusFunction::Native(native) => {
                    let native = *native;
                    Ok(Callee::Done(self.call_native(native, argc)?))
                }
            },
            Value::StructDef(def_key) => self.construct(def_key, argc),
            other => {
                self.stack.truncate(args_start);
                Err(Box::new(WalrusError::NotCallable {
                    value: other.get_type().to_string(),
                    context: self.error_context(),
                }))
            }
        }
    }

    /// Instantiate a struct, running its `init` method if it has one.
    fn construct(&mut self, def_key: StructDefKey, argc: usize) -> WalrusResult<Callee> {
        let def = self.heap.get_struct_def(def_key)?;
        // An `init` that only sets the declared fields needs no frame.
        if let Some(names) = def.field_init()
            && names.len() == argc
        {
            let start = self.stack.len() - argc;
            let mut instance = StructInstance::with_capacity(def_key, def.field_hint());
            for (&name, &value) in names.iter().zip(&self.stack[start..]) {
                instance.set_field(name, value);
            }
            let instance = self.heap.alloc_struct_instance(instance);
            self.stack.truncate(start);
            return Ok(Callee::Done(Value::StructInst(instance)));
        }
        match def.init() {
            Some(WalrusFunction::Vm(init)) => {
                let expected = init.arity.saturating_sub(1);
                if argc != expected {
                    let name = def.shared_name();
                    return Err(self.arg_count_error(&name, expected, argc));
                }
                let function = Rc::clone(init);
                let instance = StructInstance::with_capacity(def_key, def.field_hint());
                let instance = self.heap.alloc_struct_instance(instance);
                Ok(Callee::Frame(FrameSetup {
                    function,
                    receiver: Some(Value::StructInst(instance)),
                    return_override: Some(instance),
                }))
            }
            Some(WalrusFunction::Native(_)) => {
                Err(Box::new(WalrusError::StructMethodMustBeVmFunction {
                    context: self.error_context(),
                }))
            }
            None => {
                if argc != 0 {
                    let name = def.shared_name();
                    return Err(self.arg_count_error(&name, 0, argc));
                }
                let instance = StructInstance::with_capacity(def_key, def.field_hint());
                Ok(Callee::Done(
                    self.heap.push(HeapValue::StructInst(instance)),
                ))
            }
        }
    }

    /// Run a native function on the top `argc` stack values.
    ///
    /// The arguments stay on the stack while the native runs, so they remain
    /// GC roots if it re-enters the VM (as `asyncx.yield` does).
    pub(super) fn call_native(
        &mut self,
        native: NativeFunction,
        argc: usize,
    ) -> WalrusResult<Value> {
        let start = self.stack_start_of(argc)?;
        let args: SmallVec<[Value; 8]> = SmallVec::from_slice(&self.stack[start..]);
        let span = self.current_span();
        let result = crate::native_registry::dispatch_native(self, native, &args, span);
        self.stack.truncate(start);
        result
    }

    /// Enter `setup.function`, whose arguments are the values from
    /// `args_start` to the top of the stack. The receiver, if any, is
    /// inserted before them. When the frame returns, the stack is truncated
    /// to `stack_pointer` and the result pushed.
    fn push_frame(
        &mut self,
        setup: FrameSetup,
        args_start: usize,
        stack_pointer: usize,
    ) -> WalrusResult<()> {
        let FrameSetup {
            function,
            receiver,
            return_override,
        } = setup;
        if let Some(receiver) = receiver {
            self.stack.insert(args_start, receiver);
        }
        self.enter_frame(function, return_override, args_start, stack_pointer)
    }

    /// Enter `function`. Its arguments, receiver first, are already in place
    /// from `frame_pointer` to the top of the stack, and become its first
    /// locals: a call copies nothing. The rest of its locals are allocated
    /// above them, and its operands go above those.
    #[inline(always)]
    fn enter_frame(
        &mut self,
        function: Rc<VmFunction>,
        return_override: Option<StructInstKey>,
        frame_pointer: usize,
        stack_pointer: usize,
    ) -> WalrusResult<()> {
        if self.call_stack.len() >= MAX_CALL_DEPTH {
            return Err(self.call_depth_exceeded());
        }
        self.allocate_frame_slots(frame_pointer, &function);

        // Write the frame straight into the call stack. `Vec::push` would
        // build it on the native stack first, and copying it from there
        // stalls on the stores that just wrote it.
        self.call_stack.reserve(1);
        let len = self.call_stack.len();
        self.call_stack.spare_capacity_mut()[0].write(CallFrame {
            return_ip: self.ip as u32,
            result_slot: PUSH_RESULT,
            frame_pointer,
            stack_pointer,
            function,
            return_override,
            awaiting_task: None,
        });
        // SAFETY: the slot at `len` was reserved and initialized just above.
        unsafe { self.call_stack.set_len(len + 1) };
        self.ip = 0;

        // Everything the callee needs is now reachable from the frame.
        self.safepoint();
        Ok(())
    }

    /// Run `setup.function` in the current frame (tail call). The arguments
    /// are the top `argc` stack values.
    fn replace_frame(&mut self, setup: FrameSetup, argc: usize) {
        let frame_index = self.call_stack.len() - 1;
        self.clear_exception_handlers_from_frame(frame_index);

        let args_start = self.stack.len() - argc;
        if let Some(receiver) = setup.receiver {
            self.stack.insert(args_start, receiver);
        }
        // Move the arguments down to the frame's base, over its locals.
        let frame_pointer = self.frame().frame_pointer;
        let args_len = self.stack.len() - args_start;
        self.stack.copy_within(args_start.., frame_pointer);
        self.stack.truncate(frame_pointer + args_len);
        self.allocate_frame_slots(frame_pointer, &setup.function);

        let frame = self
            .call_stack
            .last_mut()
            .expect("a running context always has a call frame");
        frame.function = setup.function;
        // A constructor keeps returning its own instance even when its `init`
        // ends in a tail call. The result still goes where the frame's did.
        frame.return_override = frame.return_override.or(setup.return_override);
        self.ip = 0;

        self.safepoint();
    }

    /// Allocate the local slots of the frame starting at `frame_pointer`,
    /// whose arguments end at the top of the stack. Every slot exists while
    /// the frame runs, so locals are written in place and never pushed.
    #[inline(always)]
    pub(super) fn allocate_frame_slots(&mut self, frame_pointer: usize, function: &VmFunction) {
        // The arguments can outnumber the locals: a method declared without
        // `self` still receives its instance when called on one, in a slot
        // its code never reads.
        let end = frame_pointer + function.code.frame_size();
        if self.stack.len() < end {
            self.stack.resize(end, Value::Void);
        }
    }

    /// Pop the current frame, handing `value` to the caller. Returns a signal
    /// when the context's root frame returned.
    #[inline(always)]
    pub(super) fn return_from_frame(&mut self, value: Value) -> WalrusResult<Option<RunSignal>> {
        // Read the fields in place and drop the frame where it is: moving
        // it out would copy it with wide loads that stall on the narrow
        // stores which wrote it, often only a few instructions ago.
        let depth = self.call_stack.len() - 1;
        let frame = &self.call_stack[depth];
        let (frame_pointer, stack_pointer, return_ip) = (
            frame.frame_pointer,
            frame.stack_pointer,
            frame.return_ip as usize,
        );
        let value = frame.return_override.map_or(value, Value::StructInst);
        let result_slot = frame.result_slot;
        let awaiting_task = frame.awaiting_task;
        self.call_stack.truncate(depth);

        self.clear_exception_handlers_from_frame(depth);
        self.complete_task_on_frame_return(awaiting_task, value)?;

        if depth == 0 {
            return Ok(Some(RunSignal::Returned(value)));
        }

        // The callee's locals and operands, and its arguments, go.
        debug_assert!(stack_pointer <= frame_pointer);
        self.stack.truncate(stack_pointer);
        self.ip = return_ip;
        if result_slot == PUSH_RESULT {
            self.push(value);
        } else {
            let fp = self.frame().frame_pointer;
            self.write_local(fp, result_slot, value)?;
        }
        Ok(None)
    }

    #[cold]
    fn call_depth_exceeded(&self) -> Box<WalrusError> {
        Box::new(WalrusError::StackOverflow {
            limit: MAX_CALL_DEPTH,
            context: self.error_context(),
        })
    }

    #[cold]
    pub(super) fn arg_count_error(
        &self,
        name: &str,
        expected: usize,
        got: usize,
    ) -> Box<WalrusError> {
        Box::new(WalrusError::InvalidArgCount {
            name: name.to_string(),
            expected,
            got,
            context: self.error_context(),
        })
    }

    // ------------------------------------------------------------------
    // Methods
    // ------------------------------------------------------------------

    /// `a op b` for a struct instance `a`: enter the method its struct
    /// defines for the operator (`fn + : self, other`) with `a` and `b` as
    /// its arguments, its result going to `result_slot` (see
    /// [`CallFrame::result_slot`]). A struct without one fails as the
    /// operator does on other values.
    pub(super) fn struct_operator(
        &mut self,
        op: BinaryOp,
        a: Value,
        b: Value,
        result_slot: u32,
    ) -> WalrusResult<()> {
        if let Some(method) = self.operator_method(op, a)? {
            if method.arity != 2 {
                let expected = method.arity.saturating_sub(1);
                return Err(self.arg_count_error(&method.name, expected, 1));
            }
            let base = self.stack.len();
            self.push(a);
            self.push(b);
            self.enter_frame(method, None, base, base)?;
            if let Some(frame) = self.call_stack.last_mut() {
                frame.result_slot = result_slot;
            }
            return Ok(());
        }
        let result = self.binary_op(op, a, b)?;
        if result_slot == PUSH_RESULT {
            self.push(result);
            Ok(())
        } else {
            let fp = self.frame().frame_pointer;
            self.write_local(fp, result_slot, result)
        }
    }

    /// The method `a op b` calls: the one the struct of instance `a`
    /// defines for an arithmetic operator.
    pub(super) fn operator_method(
        &self,
        op: BinaryOp,
        a: Value,
    ) -> WalrusResult<Option<Rc<VmFunction>>> {
        let Value::StructInst(instance) = a else {
            return Ok(None);
        };
        let Some(symbol) = op.method_name() else {
            return Ok(None);
        };
        // No struct can define it if its name was never interned.
        let Some(name) = self.heap.lookup_interned(symbol) else {
            return Ok(None);
        };
        let def = self.heap.get_struct_inst(instance)?.struct_def();
        match self.heap.get_struct_def(def)?.get_method(name) {
            Some(WalrusFunction::Vm(method)) => Ok(Some(Rc::clone(method))),
            _ => Ok(None),
        }
    }

    /// `object.name(args...)`. Stack: `[object, args...]`.
    pub(super) fn call_method(&mut self, name: Value, argc: usize) -> WalrusResult<()> {
        let Value::String(name_key) = name else {
            return Err(Box::new(WalrusError::TypeMismatch {
                expected: "string".to_string(),
                found: name.get_type().to_string(),
                context: self.error_context(),
            }));
        };
        let args_start = self.stack_start_of(argc)?;
        let object_index = args_start
            .checked_sub(1)
            .ok_or_else(|| self.stack_underflow())?;
        match self.stack[object_index] {
            Value::StructInst(instance) => {
                self.call_instance_method(instance, name_key, args_start)
            }
            Value::StructDef(def) => self.call_static_method(def, name_key, args_start),
            object => self.call_builtin_method(object, name_key, argc),
        }
    }

    /// A method call on a value that is not a struct: a built-in method, or a
    /// function stored in a dict or module.
    fn call_builtin_method(
        &mut self,
        object: Value,
        name_key: StringKey,
        argc: usize,
    ) -> WalrusResult<()> {
        let name = Value::String(name_key);
        let object_index = self.stack.len() - argc - 1;
        let args_start = object_index + 1;
        let span = self.current_span();

        let result = match object {
            Value::Dict(dict) => {
                // A dict entry holding a function shadows the built-in methods.
                if let Some(&member) = self.heap.get_dict(dict)?.get(&name) {
                    return self.call_detached(object_index, member, argc);
                }
                methods::dispatch_dict_method(
                    &mut self.heap,
                    dict,
                    name_key,
                    &self.stack[args_start..],
                    span,
                    &self.source_ref,
                )?
            }
            Value::Module(module) => {
                let Some(&member) = self.heap.get_module(module)?.get(&name) else {
                    return Err(self.member_not_found("module", name_key));
                };
                return self.call_detached(object_index, member, argc);
            }
            Value::List(list) => methods::dispatch_list_method(
                &mut self.heap,
                list,
                name_key,
                &self.stack[args_start..],
                span,
                &self.source_ref,
            )?,
            Value::String(string) => methods::dispatch_string_method(
                &mut self.heap,
                string,
                name_key,
                &self.stack[args_start..],
                span,
                &self.source_ref,
            )?,
            Value::Iter(iter) if self.heap.get_string(name_key)? == "next" => {
                if argc != 0 {
                    return Err(self.arg_count_error("next", 0, argc));
                }
                Some(self.heap.iter_next(iter)?.unwrap_or(Value::Void))
            }
            Value::Iter(_) => {
                return Err(Box::new(WalrusError::MethodNotFound {
                    type_name: "iter".to_string(),
                    method: self.heap.get_string(name_key)?.to_string(),
                    context: self.error_context(),
                }));
            }
            other => {
                return Err(Box::new(WalrusError::InvalidMethodReceiver {
                    method: self.heap.get_string(name_key)?.to_string(),
                    type_name: other.get_type().to_string(),
                    context: self.error_context(),
                }));
            }
        };

        let Some(result) = result else {
            // A method written in Walrus: the receiver is its first argument.
            let Some(method) = self.walrus_method(object, name_key)? else {
                return Err(Box::new(WalrusError::MethodNotFound {
                    type_name: object.get_type().to_string(),
                    method: self.heap.get_string(name_key)?.to_string(),
                    context: self.error_context(),
                }));
            };
            return self.call_value(method, argc + 1);
        };
        self.stack.truncate(object_index);
        self.push(result);
        Ok(())
    }

    /// The method `name` of `receiver` written in Walrus
    /// (`methods::WALRUS_METHODS`), if there is one.
    fn walrus_method(&mut self, receiver: Value, name: StringKey) -> WalrusResult<Option<Value>> {
        let Some(prefix) = methods::walrus_method_prefix(receiver) else {
            return Ok(None);
        };
        if let Some(&method) = self.walrus_methods.get(&(prefix, name)) {
            return Ok(Some(method));
        }
        let module = self.walrus_methods_module()?;
        let qualified = format!("{prefix}{}", self.heap.get_string(name)?);
        let method = match self.heap.lookup_interned(&qualified) {
            Some(key) => self
                .heap
                .get_module(module)?
                .get(&Value::String(key))
                .copied(),
            None => None,
        };
        if let Some(method) = method {
            self.walrus_methods.insert((prefix, name), method);
        }
        Ok(method)
    }

    /// The module of methods written in Walrus, run on this heap the first
    /// time it is needed and cached like any module (so it is a GC root).
    fn walrus_methods_module(&mut self) -> WalrusResult<DictKey> {
        let module = self.embedded_module("std/methods", methods::WALRUS_METHODS)?;
        match module {
            Value::Module(key) => Ok(key),
            _ => unreachable!("a module run gives a module"),
        }
    }

    /// Call a function stored in a container (dict entry, module member or
    /// struct field). The container is removed from below the arguments and
    /// is not passed to the callee.
    fn call_detached(
        &mut self,
        object_index: usize,
        callee: Value,
        argc: usize,
    ) -> WalrusResult<()> {
        self.stack.remove(object_index);
        self.call_value(callee, argc)
    }

    fn call_instance_method(
        &mut self,
        instance: StructInstKey,
        name: StringKey,
        args_start: usize,
    ) -> WalrusResult<()> {
        let argc = self.stack.len() - args_start;
        let inst = self.heap.get_struct_inst(instance)?;
        let def = self.heap.get_struct_def(inst.struct_def())?;

        match def.get_method(name) {
            Some(WalrusFunction::Vm(method)) => {
                let expected = method.arity.saturating_sub(1);
                if argc != expected {
                    return Err(self.arg_count_error(&method.name, expected, argc));
                }
                // The instance is already on the stack below the arguments,
                // where the method's `self` goes.
                let method = Rc::clone(method);
                let object_index = args_start - 1;
                self.enter_frame(method, None, object_index, object_index)
            }
            Some(WalrusFunction::Native(_)) => {
                Err(Box::new(WalrusError::StructMethodMustBeVmFunction {
                    context: self.error_context(),
                }))
            }
            None => match inst.get_field(name) {
                Some(field @ (Value::Function(_) | Value::StructDef(_))) => {
                    self.call_detached(args_start - 1, field, argc)
                }
                _ => {
                    let type_name = def.shared_name();
                    Err(self.member_not_found(&type_name, name))
                }
            },
        }
    }

    fn call_static_method(
        &mut self,
        def_key: StructDefKey,
        name: StringKey,
        args_start: usize,
    ) -> WalrusResult<()> {
        let argc = self.stack.len() - args_start;
        let def = self.heap.get_struct_def(def_key)?;
        match def.get_method(name) {
            Some(WalrusFunction::Vm(method)) => {
                if argc != method.arity {
                    return Err(self.arg_count_error(&method.name, method.arity, argc));
                }
                let method = Rc::clone(method);
                self.enter_frame(method, None, args_start, args_start - 1)
            }
            Some(WalrusFunction::Native(_)) => {
                Err(Box::new(WalrusError::StructMethodMustBeVmFunction {
                    context: self.error_context(),
                }))
            }
            None => Err(Box::new(WalrusError::MethodNotFound {
                type_name: def.name().to_string(),
                method: self.heap.get_string(name)?.to_string(),
                context: self.error_context(),
            })),
        }
    }

    // ------------------------------------------------------------------
    // Member access and iteration
    // ------------------------------------------------------------------

    /// `object.member` outside a call.
    pub(super) fn get_member(&mut self, object: Value, member: Value) -> WalrusResult<Value> {
        let Value::String(name) = member else {
            return Err(self.invalid_member_target(object, member));
        };

        match object {
            Value::StructDef(def_key) => {
                let def = self.heap.get_struct_def(def_key)?;
                let Some(method) = def.get_method(name) else {
                    return Err(Box::new(WalrusError::MethodNotFound {
                        type_name: def.name().to_string(),
                        method: self.heap.get_string(name)?.to_string(),
                        context: self.error_context(),
                    }));
                };
                let method = method.clone();
                Ok(Value::Function(self.heap.alloc_function(method)))
            }
            Value::StructInst(instance) => {
                let inst = self.heap.get_struct_inst(instance)?;
                if let Some(field) = inst.get_field(name) {
                    return Ok(field);
                }
                let def = self.heap.get_struct_def(inst.struct_def())?;
                let method = match def.get_method(name) {
                    // Extracting a method binds it to the instance.
                    Some(WalrusFunction::Vm(method)) => {
                        WalrusFunction::Vm(Rc::new((**method).clone().bind(object)))
                    }
                    Some(native) => native.clone(),
                    None => {
                        let type_name = def.shared_name();
                        return Err(self.member_not_found(&type_name, name));
                    }
                };
                Ok(Value::Function(self.heap.alloc_function(method)))
            }
            Value::Module(module) => match self.heap.get_module(module)?.get(&member) {
                Some(&value) => Ok(value),
                None => Err(self.member_not_found("module", name)),
            },
            Value::Dict(dict) => match self.heap.get_dict(dict)?.get(&member) {
                Some(&value) => Ok(value),
                None => Err(self.member_not_found("dict", name)),
            },
            _ => Err(self.invalid_member_target(object, member)),
        }
    }

    #[cold]
    fn member_not_found(&self, type_name: &str, member: StringKey) -> Box<WalrusError> {
        Box::new(WalrusError::MemberNotFound {
            type_name: type_name.to_string(),
            member: self
                .heap
                .get_string(member)
                .map_or_else(|_| "<unknown>".to_string(), str::to_string),
            context: self.error_context(),
        })
    }

    #[cold]
    fn invalid_member_target(&self, object: Value, member: Value) -> Box<WalrusError> {
        Box::new(WalrusError::InvalidMemberAccessTarget {
            object_type: object.get_type().to_string(),
            member_type: member.get_type().to_string(),
            context: self.error_context(),
        })
    }

    /// Push an iterator over `value`. Struct instances provide their own
    /// through an `iter` method, which runs in a new frame; returns whether a
    /// frame was entered.
    pub(super) fn get_iter(&mut self, value: Value) -> WalrusResult<bool> {
        match value {
            Value::StructInst(instance) => {
                let def = self
                    .heap
                    .get_struct_def(self.heap.get_struct_inst(instance)?.struct_def())?;
                let method = self
                    .heap
                    .lookup_interned("iter")
                    .and_then(|name| def.get_method(name));
                match method {
                    Some(WalrusFunction::Vm(method)) => {
                        let expected = method.arity.saturating_sub(1);
                        if expected != 0 {
                            return Err(self.arg_count_error(&method.name, expected, 0));
                        }
                        let setup = FrameSetup {
                            function: method.clone(),
                            receiver: Some(value),
                            return_override: None,
                        };
                        let top = self.stack.len();
                        self.push_frame(setup, top, top)?;
                        Ok(true)
                    }
                    Some(WalrusFunction::Native(_)) => {
                        Err(Box::new(WalrusError::StructMethodMustBeVmFunction {
                            context: self.error_context(),
                        }))
                    }
                    None => Err(Box::new(WalrusError::NotIterable {
                        type_name: def.name().to_string(),
                        context: self.error_context(),
                    })),
                }
            }
            Value::List(_)
            | Value::Tuple(_)
            | Value::Dict(_)
            | Value::String(_)
            | Value::Range(_)
            | Value::Iter(_) => {
                let iter = self.heap.value_to_iter(value)?;
                self.push(iter);
                Ok(false)
            }
            other => Err(Box::new(WalrusError::NotIterable {
                type_name: other.get_type().to_string(),
                context: self.error_context(),
            })),
        }
    }
}
