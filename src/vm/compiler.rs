use crate::WalrusResult;
use crate::arenas::{HeapValue, StringKey, ValueHolder};
use crate::ast::FStringPart;
use crate::ast::{Node, NodeKind};
use crate::error::WalrusError;
use crate::function::{CaptureSource, VmFunction, WalrusFunction};
use crate::source_ref::SourceRef;
use crate::span::Span;
use crate::value::{Bool, Value};
use crate::vm::instruction_set::InstructionSet;
use crate::vm::opcode::{Instruction, Opcode};
use crate::vm::optimize;
use crate::vm::peephole;
use rustc_hash::{FxHashMap, FxHashSet};
use std::rc::Rc;

/// BytecodeEmitter compiles AST nodes into VM bytecode.
///
/// # Scope and Locals
/// The compiler tracks variable scopes using a depth counter and a symbol table.
/// Local variables are indexed by their position in the `locals` vector, which
/// is used by the VM at runtime. When a scope ends, `PopLocal` is emitted to
/// clean up the locals vector.
///
/// # Functions
/// Each function is compiled into its own `InstructionSet` by a child emitter.
/// At runtime a call pushes a call frame that shares the instruction set.
/// Closures capture enclosing locals through cells (see `CaptureSource`).
///
/// # Heap
/// Constants such as strings, function templates and struct definitions are
/// allocated on the heap the program will run on, which the emitter borrows.
pub struct BytecodeEmitter<'a, 'h> {
    instructions: InstructionSet,
    heap: &'h mut ValueHolder,
    source_ref: SourceRef<'a>,
    depth: usize,                   // 0 = global scope, >0 = local scope
    loop_stack: Vec<LoopContext>,   // Track nested loops for break/continue
    current_struct: Option<String>, // Name of struct currently being compiled (for method access)
    current_struct_methods: Option<FxHashSet<String>>, // Known method names for current struct
    enclosing_bindings: FxHashMap<String, CaptureSource>,
    captures: Vec<CaptureSource>,
    capture_lookup: FxHashMap<String, u32>,
    /// Local slots that closures defined in this code capture.
    captured_slots: FxHashSet<u32>,
    /// Record a line table and variable names for the debugger.
    debug_info: bool,
    /// How many `try` bodies enclose the code being emitted. A call there
    /// cannot be a tail call: it would discard the frame whose handler
    /// must catch what the callee throws.
    try_depth: usize,
    /// Whether a program's top-level statements are being compiled: a block
    /// inside them (an `if`, `while` or `try` body) is then a scope of its
    /// own, as in a function, and its `let`s are not globals.
    in_top_level: bool,
    /// Top-level `let`s further down the program. Their global slots are
    /// reserved up front so function bodies can use them (functions run
    /// later); top-level code may not use one before its `let`.
    undeclared_lets: FxHashSet<String>,
}

struct LoopContext {
    start: usize,             // Address of loop start (for continue)
    breaks: Vec<usize>,       // Addresses of break jumps to patch
    has_stack_iterator: bool, // True if loop has an iterator on the operand stack (iterator-based for loops only)
}

impl<'a, 'h> BytecodeEmitter<'a, 'h> {
    pub fn new(source_ref: SourceRef<'a>, heap: &'h mut ValueHolder) -> Self {
        Self {
            instructions: InstructionSet::new(),
            heap,
            source_ref,
            depth: 0, // Start at global scope
            loop_stack: Vec::new(),
            current_struct: None,
            current_struct_methods: None,
            enclosing_bindings: FxHashMap::default(),
            captures: Vec::new(),
            capture_lookup: FxHashMap::default(),
            captured_slots: FxHashSet::default(),
            debug_info: false,
            try_depth: 0,
            in_top_level: false,
            undeclared_lets: FxHashSet::default(),
        }
    }

    pub fn new_with_globals(
        source_ref: SourceRef<'a>,
        heap: &'h mut ValueHolder,
        global_names: &[String],
    ) -> Self {
        let mut emitter = Self::new(source_ref, heap);
        for name in global_names {
            emitter.instructions.push_global(name.clone());
        }
        emitter
    }

    fn new_child(&mut self, inherit_lexical_scope: bool) -> BytecodeEmitter<'a, '_> {
        let mut enclosing_bindings = FxHashMap::default();
        if inherit_lexical_scope {
            for (index, local) in self.instructions.locals.iter_locals().enumerate() {
                enclosing_bindings
                    .insert(local.name().to_string(), CaptureSource::Local(index as u32));
            }

            // Propagate outer bindings through intermediate functions. A grandchild may
            // capture a grandparent local even when the parent never reads it itself.
            let outer_names: Vec<String> = self.enclosing_bindings.keys().cloned().collect();
            for name in outer_names {
                if enclosing_bindings.contains_key(&name) {
                    continue;
                }
                if let Some(index) = self.ensure_upvalue(&name) {
                    enclosing_bindings.insert(name, CaptureSource::Upvalue(index));
                }
            }
        }

        BytecodeEmitter {
            instructions: InstructionSet::new_child_with_globals(self.instructions.globals.clone()),
            heap: &mut *self.heap,
            source_ref: self.source_ref.clone(),
            depth: 1,               // Functions start at local scope depth 1
            loop_stack: Vec::new(), // Functions get their own loop stack
            current_struct: self.current_struct.clone(),
            current_struct_methods: self.current_struct_methods.clone(),
            enclosing_bindings,
            captures: Vec::new(),
            capture_lookup: FxHashMap::default(),
            captured_slots: FxHashSet::default(),
            debug_info: false,
            try_depth: 0,
            in_top_level: false,
            undeclared_lets: FxHashSet::default(),
        }
    }

    /// The captures of a nested function compiled by `child`, noting which
    /// of this code's local slots they capture.
    fn note_captures(&mut self, child_captures: &[CaptureSource]) {
        for &source in child_captures {
            if let CaptureSource::Local(slot) = source {
                self.captured_slots.insert(slot);
            }
        }
    }

    fn ensure_upvalue(&mut self, name: &str) -> Option<u32> {
        if let Some(index) = self.capture_lookup.get(name) {
            return Some(*index);
        }
        let source = *self.enclosing_bindings.get(name)?;
        let index = self.captures.len() as u32;
        self.captures.push(source);
        self.capture_lookup.insert(name.to_string(), index);
        Some(index)
    }

    pub fn emit(&mut self, node: Node) -> WalrusResult<()> {
        let span = *node.span();

        match node.into_kind() {
            NodeKind::Program(nodes) => {
                // Two-pass compilation for forward declarations:
                // Pass 1: Pre-register all top-level function and struct names
                for node in &nodes {
                    self.pre_register_declarations(node)?;
                }
                // Pass 2: Compile everything normally
                let was_top_level = std::mem::replace(&mut self.in_top_level, true);
                let result = nodes.into_iter().try_for_each(|node| self.emit(node));
                self.in_top_level = was_top_level;
                result?;
            }
            NodeKind::Int(value) => {
                let index = self.instructions.push_constant(Value::Int(value));
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));
            }
            NodeKind::Float(value) => {
                let index = self.instructions.push_constant(Value::float(value.0));
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));
            }
            NodeKind::Bool(value) => {
                self.instructions.push(Instruction::new(
                    if value { Opcode::True } else { Opcode::False },
                    span,
                ));
            }
            NodeKind::String(value) => {
                let value = self.heap.push(HeapValue::String(&value));
                let index = self.instructions.push_constant(value);
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));
            }
            NodeKind::FString(parts) => {
                // Compile f-strings by emitting each part and joining them
                let mut part_count = 0;
                let lone_expr = matches!(parts.as_slice(), [FStringPart::Expr(_)]);

                for part in parts {
                    match part {
                        FStringPart::Literal(s) => {
                            // Push literal string constant
                            let value = self.heap.push(HeapValue::String(&s));
                            let index = self.instructions.push_constant(value);
                            let opcode = match index {
                                0 => Opcode::LoadConst0,
                                1 => Opcode::LoadConst1,
                                _ => Opcode::LoadConst(index),
                            };
                            self.instructions.push(Instruction::new(opcode, span));
                            part_count += 1;
                        }
                        FStringPart::Expr(node) => {
                            // Expression is already parsed with proper span
                            self.emit(*node)?;
                            // A lone expression is converted here; several
                            // parts are converted as they are joined.
                            if lone_expr {
                                self.instructions.push(Instruction::new(Opcode::Str, span));
                            }
                            part_count += 1;
                        }
                    }
                }

                if part_count == 0 {
                    // Ensure empty f-strings still push an empty string value.
                    let value = self.heap.push(HeapValue::String(""));
                    let index = self.instructions.push_constant(value);
                    let opcode = match index {
                        0 => Opcode::LoadConst0,
                        1 => Opcode::LoadConst1,
                        _ => Opcode::LoadConst(index),
                    };
                    self.instructions.push(Instruction::new(opcode, span));
                    return Ok(());
                }

                // Join the parts into one string (a lone part is one already,
                // or has been made one by `Str`).
                if part_count > 1 {
                    self.instructions
                        .push(Instruction::new(Opcode::BuildString(part_count), span));
                }
            }
            NodeKind::List(nodes) => {
                let cap = nodes.len();

                // Emit items in correct order (no need to reverse at runtime)
                for node in nodes {
                    self.emit(node)?;
                }

                self.instructions
                    .push(Instruction::new(Opcode::List(cap as u32), span));
            }
            NodeKind::Tuple(nodes) => {
                let cap = nodes.len();

                for node in nodes {
                    self.emit(node)?;
                }

                self.instructions
                    .push(Instruction::new(Opcode::Tuple(cap as u32), span));
            }
            NodeKind::Dict(nodes) => {
                let cap = nodes.len();

                for (key, value) in nodes {
                    self.emit(key)?;
                    self.emit(value)?;
                }

                self.instructions
                    .push(Instruction::new(Opcode::Dict(cap as u32), span));
            }
            NodeKind::Range(left, right) => {
                let end_span = *right.span();
                let start_span = left.as_ref().map_or(span, |left| *left.span());

                // Right is always present
                self.emit(*right)?;

                if let Some(left) = left {
                    self.emit(*left)?;
                } else {
                    self.instructions.push(Instruction::new(Opcode::Void, span));
                }

                self.instructions.push_with_operands(
                    Instruction::new(Opcode::Range, span),
                    start_span,
                    end_span,
                );
            }
            NodeKind::Void => {
                self.instructions.push(Instruction::new(Opcode::Void, span));
            }
            NodeKind::BinOp(left, op, right) => {
                // Try constant folding first
                if let Some(folded) = optimize::try_fold_binop(&left, op, &right) {
                    self.emit_constant(folded, span);
                    return Ok(());
                }

                // Short-circuit evaluation for And/Or
                match op {
                    Opcode::And => {
                        // Evaluate left
                        self.emit(*left)?;
                        // Duplicate for conditional check
                        self.instructions.push(Instruction::new(Opcode::Dup, span));
                        // If false, skip right and keep false
                        let jump = self.instructions.len();
                        self.instructions
                            .push(Instruction::new(Opcode::JumpIfFalse(0), span));
                        // Pop the duplicated left value (it was true)
                        self.instructions.push(Instruction::new(Opcode::Pop, span));
                        // Evaluate right
                        self.emit(*right)?;
                        // Set jump target to current position
                        self.instructions.set(
                            jump,
                            Instruction::new(
                                Opcode::JumpIfFalse(self.instructions.len() as u32),
                                span,
                            ),
                        );
                    }
                    Opcode::Or => {
                        // Evaluate left
                        self.emit(*left)?;
                        // Duplicate for conditional check
                        self.instructions.push(Instruction::new(Opcode::Dup, span));
                        // If true, skip right and keep true
                        let jump_if_false = self.instructions.len();
                        self.instructions
                            .push(Instruction::new(Opcode::JumpIfFalse(0), span));
                        // Left was true, skip right evaluation
                        let jump_end = self.instructions.len();
                        self.instructions
                            .push(Instruction::new(Opcode::Jump(0), span));
                        // Left was false, pop it and evaluate right
                        self.instructions.set(
                            jump_if_false,
                            Instruction::new(
                                Opcode::JumpIfFalse(self.instructions.len() as u32),
                                span,
                            ),
                        );
                        self.instructions.push(Instruction::new(Opcode::Pop, span));
                        self.emit(*right)?;
                        // Set end jump target
                        self.instructions.set(
                            jump_end,
                            Instruction::new(Opcode::Jump(self.instructions.len() as u32), span),
                        );
                    }
                    _ => {
                        // Normal binary operations
                        let (lhs, rhs) = (*left.span(), *right.span());
                        self.emit(*left)?;
                        self.emit(*right)?;
                        self.instructions
                            .push_with_operands(Instruction::new(op, span), lhs, rhs);
                    }
                }
            }
            NodeKind::UnaryOp(op, node) => {
                // Try constant folding first
                if let Some(folded) = optimize::try_fold_unary(op, &node) {
                    self.emit_constant(folded, span);
                    return Ok(());
                }

                let operand = *node.span();
                self.emit(*node)?;

                self.instructions
                    .push_with_operands(Instruction::new(op, span), operand, operand);
            }
            NodeKind::If(cond, then, otherwise) => {
                self.emit(*cond)?;

                let jump = self.instructions.len();

                self.instructions
                    .push(Instruction::new(Opcode::JumpIfFalse(0), span));

                self.emit(*then)?;

                let jump_else = self.instructions.len();

                self.instructions
                    .push(Instruction::new(Opcode::Jump(0), span));

                self.instructions.set(
                    jump,
                    Instruction::new(Opcode::JumpIfFalse(self.instructions.len() as u32), span),
                );

                if let Some(otherwise) = otherwise {
                    self.emit(*otherwise)?;
                }

                self.instructions.set(
                    jump_else,
                    // todo: check if span is right
                    Instruction::new(Opcode::Jump(self.instructions.len() as u32), span),
                );
            }
            NodeKind::Match(subject, arms, false) => {
                // An arm's expression runs as a statement.
                let arms = arms
                    .into_iter()
                    .map(|(patterns, body)| {
                        let body = match body.kind() {
                            NodeKind::Statements(_) => body,
                            kind if is_arm_statement(kind) => {
                                let span = *body.span();
                                Box::new(Node::new(NodeKind::Statements(vec![*body]), span))
                            }
                            _ => {
                                let span = *body.span();
                                let statement =
                                    Node::new(NodeKind::ExpressionStatement(body), span);
                                Box::new(Node::new(NodeKind::Statements(vec![statement]), span))
                            }
                        };
                        (patterns, body)
                    })
                    .collect();
                let subject_span = *subject.span();
                let name = self.emit_to_hidden_local("match", *subject)?;
                let chain = match_chain(&name, subject_span, arms, false);
                if let Some(chain) = chain {
                    self.emit(chain)?;
                }
            }
            NodeKind::Match(subject, arms, true) => {
                if let Some((_, statement)) =
                    arms.iter().find(|(_, body)| is_arm_statement(body.kind()))
                {
                    return Err(Box::new(WalrusError::StatementArmInMatchValue {
                        block: matches!(statement.kind(), NodeKind::Statements(_)),
                        context: self.source_ref.error_context(*statement.span()),
                    }));
                }
                let subject_span = *subject.span();
                let name = self.emit_to_hidden_local("match", *subject)?;
                // No arm matching gives `void`.
                let chain = match_chain(&name, subject_span, arms, true)
                    .unwrap_or_else(|| Node::new(NodeKind::Void, span));
                self.emit(chain)?;
            }
            NodeKind::Ternary(value, cond, otherwise) => {
                self.emit(*cond)?;
                let jump = self.instructions.len();
                self.instructions
                    .push(Instruction::new(Opcode::JumpIfFalse(0), span));
                self.emit(*value)?;
                let jump_end = self.instructions.len();
                self.instructions
                    .push(Instruction::new(Opcode::Jump(0), span));
                self.instructions.set(
                    jump,
                    Instruction::new(Opcode::JumpIfFalse(self.instructions.len() as u32), span),
                );
                self.emit(*otherwise)?;
                self.instructions.set(
                    jump_end,
                    Instruction::new(Opcode::Jump(self.instructions.len() as u32), span),
                );
            }
            NodeKind::While(cond, body) => {
                let start = self.instructions.len();

                self.loop_stack.push(LoopContext {
                    start,
                    breaks: Vec::new(),
                    has_stack_iterator: false,
                });

                self.emit(*cond)?;

                let jump = self.instructions.len();

                self.instructions
                    .push(Instruction::new(Opcode::JumpIfFalse(0), span));

                self.emit(*body)?;

                self.instructions
                    .push(Instruction::new(Opcode::Jump(start as u32), span));

                let exit_ip = self.instructions.len();
                self.instructions.set(
                    jump,
                    Instruction::new(Opcode::JumpIfFalse(exit_ip as u32), span),
                );

                // Pop loop context and patch break jumps
                if let Some(loop_ctx) = self.loop_stack.pop() {
                    let end = self.instructions.len();
                    for break_addr in loop_ctx.breaks {
                        self.instructions
                            .set(break_addr, Instruction::new(Opcode::Jump(end as u32), span));
                    }
                }
            }
            NodeKind::For(name, iter, body) => {
                // Check if this is a range-based for loop that we can optimize
                if let NodeKind::Range(start_opt, end_node) = iter.kind() {
                    // Optimized range loop - no heap allocation!
                    // Emit start (default to 0) and end
                    if let Some(start_node) = start_opt {
                        self.emit(*start_node.clone())?;
                    } else {
                        // Push the integer 0
                        let index = self.instructions.push_constant(Value::Int(0));
                        let opcode = match index {
                            0 => Opcode::LoadConst0,
                            1 => Opcode::LoadConst1,
                            _ => Opcode::LoadConst(index),
                        };
                        self.instructions.push(Instruction::new(opcode, span));
                    }
                    self.emit(*end_node.clone())?;

                    // Reserve two locals for range tracking (OUTSIDE of depth scope so they persist)
                    let range_idx = self.instructions.push_local(format!("__range_{}", name));
                    let _ = self
                        .instructions
                        .push_local(format!("__range_end_{}", name));

                    // Initialize the range locals
                    self.instructions
                        .push(Instruction::new(Opcode::ForRangeInit(range_idx), span));

                    // The loop variable slot (also outside depth scope for simplicity)
                    let var_idx = self.instructions.push_local(name.clone());

                    let jump = self.instructions.len();

                    // Placeholder for ForRangeNext - will be patched
                    self.instructions
                        .push(Instruction::new(Opcode::ForRangeNext(0, range_idx), span));

                    // Store the value into the loop variable
                    self.instructions
                        .push(Instruction::new(Opcode::StoreAt(var_idx), span));

                    // Now increase depth for the loop body
                    self.inc_depth();

                    // Push loop context - range loops don't have an iterator on the stack
                    self.loop_stack.push(LoopContext {
                        start: jump,
                        breaks: Vec::new(),
                        has_stack_iterator: false,
                    });

                    self.emit(*body)?;

                    let loop_ctx = self.loop_stack.pop();

                    // Only pop body locals, not range locals
                    self.dec_depth();

                    self.instructions
                        .push(Instruction::new(Opcode::Jump(jump as u32), span));

                    // Patch the ForRangeNext to jump past the loop.
                    let end_pos = self.instructions.len();
                    self.instructions.set(
                        jump,
                        Instruction::new(Opcode::ForRangeNext(end_pos as u32, range_idx), span),
                    );

                    // Patch break jumps
                    if let Some(loop_ctx) = loop_ctx {
                        let end = self.instructions.len();
                        for break_addr in loop_ctx.breaks {
                            self.instructions
                                .set(break_addr, Instruction::new(Opcode::Jump(end as u32), span));
                        }
                    }

                    // The range locals go out of scope. Their slots are left
                    // as they are, like every local slot (see `dec_depth`).
                    self.instructions.pop_locals(3);
                } else {
                    // Generic iterator protocol path. IterNext branches on the
                    // iterator's internal Option<Value>, so yielding `void` is
                    // distinct from exhaustion. A list or tuple stays on the
                    // stack as it is and is walked by an index in a local,
                    // which starts at 0. (The name cannot be written in code.)
                    let index_slot = self.instructions.push_local(format!("{name} index"));
                    let zero = self.instructions.push_constant(Value::Int(0));
                    let opcode = match zero {
                        0 => Opcode::LoadConst0,
                        1 => Opcode::LoadConst1,
                        _ => Opcode::LoadConst(zero),
                    };
                    self.instructions.push(Instruction::new(opcode, span));
                    // A fresh variable: the slot may hold a cell left by a
                    // captured variable before.
                    self.instructions
                        .push(Instruction::new(Opcode::Define(index_slot), span));

                    self.emit(*iter)?;

                    self.instructions
                        .push(Instruction::new(Opcode::GetIter, span));

                    let jump = self.instructions.len();
                    self.instructions
                        .push(Instruction::new(Opcode::IterNext(0, index_slot), span));

                    self.inc_depth();

                    // Each iteration gets a fresh loop variable.
                    let index = self.instructions.push_local(name);
                    self.instructions
                        .push(Instruction::new(Opcode::Define(index), span));

                    self.loop_stack.push(LoopContext {
                        start: jump,
                        breaks: Vec::new(),
                        has_stack_iterator: true,
                    });

                    self.emit(*body)?;

                    let loop_ctx = self.loop_stack.pop();
                    self.dec_depth();

                    self.instructions
                        .push(Instruction::new(Opcode::Jump(jump as u32), span));

                    let exit_ip = self.instructions.len();
                    self.instructions.set(
                        jump,
                        Instruction::new(Opcode::IterNext(exit_ip as u32, index_slot), span),
                    );

                    // Patch break jumps
                    if let Some(loop_ctx) = loop_ctx {
                        let end = self.instructions.len();
                        for break_addr in loop_ctx.breaks {
                            self.instructions
                                .set(break_addr, Instruction::new(Opcode::Jump(end as u32), span));
                        }
                    }

                    // The index goes out of scope (its slot is left as it is).
                    self.instructions.pop_locals(1);
                }
            }
            NodeKind::FunctionDefinition(name, args, body) => {
                self.emit_named_function_definition(name, args, *body, span, false)?;
            }
            NodeKind::AsyncFunctionDefinition(name, args, body) => {
                self.emit_named_function_definition(name, args, *body, span, true)?;
            }
            NodeKind::Await(value) => {
                self.emit(*value)?;
                self.instructions
                    .push(Instruction::new(Opcode::Await, span));
            }
            NodeKind::AnonFunctionDefinition(args, body) => {
                self.emit_anon_function_definition(args, *body, span, false)?;
            }
            NodeKind::AsyncAnonFunctionDefinition(args, body) => {
                self.emit_anon_function_definition(args, *body, span, true)?;
            }
            NodeKind::FunctionCall(func, args) => {
                self.emit_function_call(*func, args, span, false)?;
            }
            NodeKind::Index(node, index) => {
                let (object_span, index_span) = (*node.span(), *index.span());
                self.emit(*node)?;
                self.emit(*index)?;

                self.instructions.push_with_operands(
                    Instruction::new(Opcode::Index, span),
                    object_span,
                    index_span,
                );
            }
            NodeKind::Println(node) => {
                self.emit(*node)?;

                self.instructions
                    .push(Instruction::new(Opcode::Println, span));
            }
            NodeKind::Print(node) => {
                self.emit(*node)?;

                self.instructions
                    .push(Instruction::new(Opcode::Print, span));
            }
            NodeKind::ExpressionStatement(expr) => {
                self.emit(*expr)?;

                self.instructions.push(Instruction::new(Opcode::Pop, span));
            }
            NodeKind::Ident(name) => {
                // Check locals, lexical captures, then globals.
                if let Some(index) = self.instructions.resolve_local_index(&name) {
                    let opcode = match index {
                        0 => Opcode::LoadLocal0,
                        1 => Opcode::LoadLocal1,
                        2 => Opcode::LoadLocal2,
                        3 => Opcode::LoadLocal3,
                        _ => Opcode::Load(index as u32),
                    };
                    self.instructions.push(Instruction::new(opcode, span));
                } else if let Some(index) = self.ensure_upvalue(&name) {
                    self.instructions
                        .push(Instruction::new(Opcode::LoadUpvalue(index), span));
                } else if let Some(index) = self
                    .instructions
                    .resolve_global_index(&name)
                    .filter(|_| !self.undeclared_lets.contains(&name))
                {
                    let opcode = match index {
                        0 => Opcode::LoadGlobal0,
                        1 => Opcode::LoadGlobal1,
                        2 => Opcode::LoadGlobal2,
                        3 => Opcode::LoadGlobal3,
                        _ => Opcode::LoadGlobal(index as u32),
                    };
                    self.instructions.push(Instruction::new(opcode, span));
                } else if let Some(ref struct_name) = self.current_struct {
                    // In struct methods, bare identifiers may reference methods on the current
                    // struct. Only resolve names we know are methods; otherwise report the
                    // clearer undefined-variable error.
                    let is_known_method = self
                        .current_struct_methods
                        .as_ref()
                        .is_some_and(|methods| methods.contains(&name));

                    if !is_known_method {
                        return Err(Box::new(WalrusError::UndefinedVariable {
                            name,
                            context: self.source_ref.error_context(span),
                        }));
                    }

                    // Load the struct definition
                    if let Some(struct_index) = self.instructions.resolve_global_index(struct_name)
                    {
                        let opcode = match struct_index {
                            0 => Opcode::LoadGlobal0,
                            1 => Opcode::LoadGlobal1,
                            2 => Opcode::LoadGlobal2,
                            3 => Opcode::LoadGlobal3,
                            _ => Opcode::LoadGlobal(struct_index as u32),
                        };
                        self.instructions.push(Instruction::new(opcode, span));

                        // Push the method name as a string
                        let method_str = self.heap.push(HeapValue::String(&name));
                        let index = self.instructions.push_constant(method_str);
                        let opcode = match index {
                            0 => Opcode::LoadConst0,
                            1 => Opcode::LoadConst1,
                            _ => Opcode::LoadConst(index),
                        };
                        self.instructions.push(Instruction::new(opcode, span));

                        // Get the method from the struct
                        self.instructions
                            .push(Instruction::new(Opcode::GetMethod, span));
                    } else {
                        return Err(Box::new(WalrusError::UndefinedVariable {
                            name,
                            context: self.source_ref.error_context(span),
                        }));
                    }
                } else {
                    return Err(Box::new(WalrusError::UndefinedVariable {
                        name,
                        context: self.source_ref.error_context(span),
                    }));
                }
            }
            NodeKind::Assign(name, node) => {
                // A `let` in a block is local to the block, at the top
                // level as in a function.
                let is_global = self.depth == 0 && self.instructions.local_depth() == 0;

                if is_global {
                    if self.instructions.resolve_global_index(&name).is_some()
                        && !self.undeclared_lets.contains(&name)
                    {
                        return Err(self.redefined_variable(name, span));
                    }
                } else {
                    if let Some(depth) = self.instructions.resolve_depth(&name)
                        && depth >= self.instructions.local_depth()
                    {
                        return Err(self.redefined_variable(name, span));
                    }
                }

                self.emit(*node)?;

                if is_global {
                    self.define_global_variable(name, span)?;
                } else {
                    self.define_variable(name, span)?;
                }
            }
            NodeKind::Reassign(name, node, op)
                if matches!(op, Opcode::Power | Opcode::Or | Opcode::And) =>
            {
                // `x op= y` is `x = x op y`; reading `x` has no side effects,
                // and `and` and `or` still skip `y` when they can.
                let current = Node::new(NodeKind::Ident(name.value().to_string()), name.span());
                let updated = Node::new(NodeKind::BinOp(Box::new(current), op, node), span);
                self.emit(Node::new(
                    NodeKind::Reassign(name, Box::new(updated), Opcode::Equal),
                    span,
                ))?;
            }
            NodeKind::IndexUpdate(object, index, op, value) => {
                let (object_span, index_span) = (*object.span(), *index.span());
                let object = self.emit_to_hidden_local("object", *object)?;
                let index = self.emit_to_hidden_local("index", *index)?;
                let load =
                    |name: &str, span| Box::new(Node::new(NodeKind::Ident(name.to_string()), span));
                let current = Node::new(
                    NodeKind::Index(load(&object, object_span), load(&index, index_span)),
                    span,
                );
                let updated = Node::new(NodeKind::BinOp(Box::new(current), op, value), span);
                self.emit(Node::new(
                    NodeKind::IndexAssign(
                        load(&object, object_span),
                        load(&index, index_span),
                        Box::new(updated),
                    ),
                    span,
                ))?;
            }
            NodeKind::MemberUpdate(object, member, op, value) => {
                let object_span = *object.span();
                let object = self.emit_to_hidden_local("object", *object)?;
                let load = || Box::new(Node::new(NodeKind::Ident(object.clone()), object_span));
                let name = member.value().to_string();
                let current = Node::new(NodeKind::MemberAccess(load(), name.clone()), span);
                let updated = Node::new(NodeKind::BinOp(Box::new(current), op, value), span);
                let key = Node::new(NodeKind::String(name), member.span());
                self.emit(Node::new(
                    NodeKind::IndexAssign(load(), Box::new(key), Box::new(updated)),
                    span,
                ))?;
            }
            NodeKind::Reassign(name, node, op) => {
                enum Target {
                    Local(u32),
                    Upvalue(u32),
                    Global(u32),
                }

                let target =
                    if let Some(index) = self.instructions.resolve_local_index(name.value()) {
                        Target::Local(index as u32)
                    } else if let Some(index) = self.ensure_upvalue(name.value()) {
                        Target::Upvalue(index)
                    } else if let Some(index) = self
                        .instructions
                        .resolve_global_index(name.value())
                        .filter(|_| !self.undeclared_lets.contains(name.value()))
                    {
                        Target::Global(index as u32)
                    } else {
                        return Err(Box::new(WalrusError::UndefinedVariable {
                            name: name.value().to_string(),
                            context: self.source_ref.error_context(span),
                        }));
                    };

                // Optimization: use specialized increment/decrement opcodes for local variables
                if let Target::Local(index) = target {
                    match optimize::analyze_reassign_for_increment(name.value(), &node, op) {
                        optimize::ReassignOptimization::Increment => {
                            self.instructions
                                .push(Instruction::new(Opcode::IncrementLocal(index), span));
                            return Ok(());
                        }
                        optimize::ReassignOptimization::Decrement => {
                            self.instructions
                                .push(Instruction::new(Opcode::DecrementLocal(index), span));
                            return Ok(());
                        }
                        optimize::ReassignOptimization::None => {}
                    }
                }

                // For compound assignments (+=, -=, etc.), we need to load the current value first
                match op {
                    Opcode::Add
                    | Opcode::Subtract
                    | Opcode::Multiply
                    | Opcode::Divide
                    | Opcode::Modulo
                    | Opcode::BitAnd
                    | Opcode::BitOr
                    | Opcode::BitXor
                    | Opcode::ShiftLeft
                    | Opcode::ShiftRight => {
                        // Load current value
                        let opcode = match target {
                            Target::Local(index) => Opcode::Load(index),
                            Target::Upvalue(index) => Opcode::LoadUpvalue(index),
                            Target::Global(index) => Opcode::LoadGlobal(index),
                        };
                        self.instructions.push(Instruction::new(opcode, span));
                        // Emit the right-hand side
                        let rhs = *node.span();
                        self.emit(*node)?;
                        // Perform the operation
                        self.instructions.push_with_operands(
                            Instruction::new(op, span),
                            name.span(),
                            rhs,
                        );
                    }
                    _ => {
                        // Simple assignment (=), just emit the new value
                        self.emit(*node)?;
                    }
                }

                // Store the result back
                let opcode = match target {
                    Target::Local(index) => Opcode::Reassign(index),
                    Target::Upvalue(index) => Opcode::StoreUpvalue(index),
                    Target::Global(index) => Opcode::ReassignGlobal(index),
                };
                self.instructions.push(Instruction::new(opcode, span));
            }
            NodeKind::Statements(nodes) => {
                // Two-pass compilation for forward declarations at global scope:
                if self.depth == 0 && !self.in_top_level {
                    // Pass 1: Pre-register all top-level function and struct names
                    for node in &nodes {
                        self.pre_register_declarations(node)?;
                    }

                    // Pass 2a: Compile function and struct definitions first (hoisting)
                    for node in &nodes {
                        match node.kind() {
                            NodeKind::FunctionDefinition(_, _, _)
                            | NodeKind::AsyncFunctionDefinition(_, _, _)
                            | NodeKind::StructDefinition(_, _, _) => {
                                self.emit(node.clone())?;
                            }
                            _ => {}
                        }
                    }

                    // Pass 2b: Compile everything else
                    for node in nodes {
                        match node.kind() {
                            NodeKind::FunctionDefinition(_, _, _)
                            | NodeKind::AsyncFunctionDefinition(_, _, _)
                            | NodeKind::StructDefinition(_, _, _) => {
                                // Already compiled above
                            }
                            _ => {
                                self.emit(node)?;
                            }
                        }
                    }
                } else {
                    // Non-global scope: just compile in order
                    self.inc_depth();
                    for node in nodes {
                        self.emit(node)?;
                    }
                    self.dec_depth();
                }
            }
            NodeKind::UnscopedStatements(nodes) => {
                for node in nodes {
                    self.emit(node)?;
                }
            }
            NodeKind::Return(node) => {
                // Check if this is a tail call (returning a function call directly)
                if let NodeKind::FunctionCall(func, args) = node.kind().clone()
                    && self.try_depth == 0
                {
                    // This is a tail call - emit TailCall instead of Call + Return
                    self.emit_function_call(*func, args, *node.span(), true)?;
                    return Ok(());
                }

                // Regular return: emit expression then Return opcode
                self.emit(*node)?;

                self.instructions
                    .push(Instruction::new(Opcode::Return, span));
            }
            NodeKind::Break => {
                if let Some(loop_ctx) = self.loop_stack.last_mut() {
                    // For iterator-based for-loops, pop the iterator from the stack before breaking
                    // Range-based for-loops don't have an iterator on the stack (they use locals)
                    if loop_ctx.has_stack_iterator {
                        self.instructions.push(Instruction::new(Opcode::Pop, span));
                    }
                    // Add a placeholder jump that will be patched later
                    let jump_addr = self.instructions.len();
                    self.instructions
                        .push(Instruction::new(Opcode::Jump(0), span));
                    loop_ctx.breaks.push(jump_addr);
                } else {
                    return Err(Box::new(WalrusError::BreakOutsideLoop {
                        context: self.source_ref.error_context(span),
                    }));
                }
            }
            NodeKind::Continue => {
                if let Some(loop_ctx) = self.loop_stack.last() {
                    // Jump back to the loop start
                    self.instructions
                        .push(Instruction::new(Opcode::Jump(loop_ctx.start as u32), span));
                } else {
                    return Err(Box::new(WalrusError::ContinueOutsideLoop {
                        context: self.source_ref.error_context(span),
                    }));
                }
            }
            NodeKind::StructDefinition(name, fields, members) => {
                let declared_fields = fields.len();
                let user_init = members.iter().any(|member| {
                    matches!(member.kind(), NodeKind::StructFunctionDefinition(method, _, _) if method == "init")
                });
                let field_init: Option<Rc<[StringKey]>> = (!fields.is_empty() && !user_init)
                    .then(|| fields.iter().map(|field| self.heap.intern(field)).collect());
                let members = self.with_field_init(&name, fields, members, span)?;
                let is_global = self.depth == 0;

                // Get the struct index - use pre-registered index if it exists (forward declaration),
                // otherwise register it now
                let struct_global_index = if is_global {
                    Some(
                        if let Some(index) = self.instructions.resolve_global_index(&name) {
                            // Already pre-registered in Pass 1
                            index as u32
                        } else {
                            // Not pre-registered (shouldn't happen for top-level, but handle it)
                            self.instructions.push_global(name.clone())
                        },
                    )
                } else {
                    None
                };

                // Create a new struct definition
                let mut struct_def = crate::structs::StructDefinition::new(name.clone());
                struct_def.note_field_count(declared_fields);
                if let Some(names) = field_init {
                    struct_def.set_field_init(names);
                }
                let method_names: FxHashSet<String> = members
                    .iter()
                    .filter_map(|member| match member.kind() {
                        NodeKind::StructFunctionDefinition(method_name, _, _) => {
                            Some(method_name.clone())
                        }
                        _ => None,
                    })
                    .collect();

                // Process struct members (methods)
                for member in members {
                    match member.into_kind() {
                        NodeKind::StructFunctionDefinition(method_name, args, body) => {
                            // Create a child emitter for the method with struct context
                            let mut emitter = self.new_child(false);
                            emitter.current_struct = Some(name.clone());
                            emitter.current_struct_methods = Some(method_names.clone());
                            let arg_len = args.len();

                            // Define method parameters as locals
                            for arg in args {
                                emitter.define_parameter(arg);
                            }

                            emitter.emit(*body)?;

                            // Add implicit void return if the method doesn't end with an explicit return
                            emitter.emit_void(span);
                            emitter.emit_return(span);

                            // Create the method function
                            let func = crate::function::WalrusFunction::Vm(Rc::new(
                                crate::function::VmFunction::new(
                                    format!("{}::{}", name, method_name),
                                    arg_len,
                                    emitter.instruction_set(),
                                ),
                            ));

                            let method_key = self.heap.intern(&method_name);
                            if method_name == "init" {
                                struct_def.set_init(method_key);
                            }
                            struct_def.add_method(method_key, func);
                        }
                        other => {
                            return Err(Box::new(WalrusError::GenericError {
                                message: format!("Unexpected struct member type: {other}"),
                            }));
                        }
                    }
                }

                // Push the struct definition to the heap
                let struct_value = self.heap.push(HeapValue::StructDef(struct_def));

                // Load the struct definition constant
                let index = self.instructions.push_constant(struct_value);
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));

                // Store the struct definition in the appropriate scope
                match struct_global_index {
                    Some(struct_index) => self
                        .instructions
                        .push(Instruction::new(Opcode::StoreGlobal(struct_index), span)),
                    None => self.define_variable(name, span)?,
                }
            }
            NodeKind::StructFunctionDefinition(name, _, _) => {
                return Err(Box::new(WalrusError::GenericError {
                    message: format!(
                        "Struct function '{}' should only appear inside struct definitions",
                        name
                    ),
                }));
            }
            NodeKind::MemberAccess(object, member) => {
                // Emit the object (should be a struct definition or instance)
                self.emit(*object)?;

                // Push the member name as a string constant
                let member_str = self.heap.push(HeapValue::String(&member));
                let index = self.instructions.push_constant(member_str);
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));

                // Emit GetMethod opcode to retrieve the method from the struct
                self.instructions
                    .push(Instruction::new(Opcode::GetMethod, span));
            }
            NodeKind::IndexAssign(object, index, value) => {
                let (object_span, index_span) = (*object.span(), *index.span());
                // Emit the object to index into
                self.emit(*object)?;
                // Emit the index
                self.emit(*index)?;
                // Emit the value to store
                self.emit(*value)?;
                // Emit the StoreIndex opcode (pops value, index, object; performs assignment)
                self.instructions.push_with_operands(
                    Instruction::new(Opcode::StoreIndex, span),
                    object_span,
                    index_span,
                );
            }
            NodeKind::Throw(value) => {
                self.emit(*value)?;
                self.instructions
                    .push(Instruction::new(Opcode::Throw, span));
            }
            NodeKind::Try(try_block, catch_var, catch_block) => {
                // Install an exception handler for the lexical try range.
                // The catch target is patched once the try block has been emitted.
                let handler_addr = self.instructions.len();
                self.instructions
                    .push(Instruction::new(Opcode::PushExceptionHandler(0), span));

                // Emit try body.
                self.try_depth += 1;
                let body = self.emit(*try_block);
                self.try_depth -= 1;
                body?;

                // Normal path: remove handler and skip catch block.
                self.instructions
                    .push(Instruction::new(Opcode::PopExceptionHandler, span));
                let jump_over_catch = self.instructions.len();
                self.instructions
                    .push(Instruction::new(Opcode::Jump(0), span));

                // Exception path starts here.
                let catch_ip = self.instructions.len();
                self.instructions.set(
                    handler_addr,
                    Instruction::new(Opcode::PushExceptionHandler(catch_ip as u32), span),
                );

                // Catch variable is scoped to the catch body.
                self.inc_depth();
                self.define_variable(catch_var, span)?;
                self.emit(*catch_block)?;
                self.dec_depth();

                let end_ip = self.instructions.len();
                self.instructions.set(
                    jump_over_catch,
                    Instruction::new(Opcode::Jump(end_ip as u32), span),
                );
            }
            NodeKind::ModuleImport(module_name, alias) => {
                // Push the module name as a string constant
                let name_val = self.heap.push(HeapValue::String(&module_name));
                let index = self.instructions.push_constant(name_val);
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));

                // Emit the Import opcode
                self.instructions
                    .push(Instruction::new(Opcode::Import, span));

                // Store the module dict in a variable
                let var_name = alias.unwrap_or_else(|| default_import_alias(&module_name));

                if self.depth == 0 {
                    self.define_global_variable(var_name, span)?;
                } else {
                    self.define_variable(var_name, span)?;
                }
            }
            NodeKind::PackageImport(package_name, alias) => {
                // Lower package imports to "@package" module spec strings.
                let module_spec = format!("@{package_name}");
                let name_val = self.heap.push(HeapValue::String(&module_spec));
                let index = self.instructions.push_constant(name_val);
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));
                self.instructions
                    .push(Instruction::new(Opcode::Import, span));

                let var_name = alias.unwrap_or(package_name);
                if self.depth == 0 {
                    self.define_global_variable(var_name, span)?;
                } else {
                    self.define_variable(var_name, span)?;
                }
            }
            other => {
                return Err(Box::new(WalrusError::GenericError {
                    message: format!("Cannot compile '{other}' in this position"),
                }));
            }
        }

        Ok(())
    }

    /// Pre-register top-level declarations (functions, structs and `let`s)
    /// for forward references.
    /// This is called in Pass 1 before the main compilation Pass 2.
    fn pre_register_declarations(&mut self, node: &Node) -> WalrusResult<()> {
        match node.kind() {
            NodeKind::FunctionDefinition(name, _, _)
            | NodeKind::AsyncFunctionDefinition(name, _, _)
            | NodeKind::StructDefinition(name, _, _)
                if self.depth == 0 =>
            {
                if self.instructions.resolve_global_index(name).is_some() {
                    return Err(self.redefined_variable(name.clone(), *node.span()));
                }
                // Functions and structs are global declarations. Async functions
                // reserve their names before async code generation lands.
                self.instructions.push_global(name.clone());
            }
            NodeKind::Assign(name, _)
                if self.depth == 0 && self.instructions.local_depth() == 0 =>
            {
                if self.instructions.resolve_global_index(name).is_some() {
                    return Err(self.redefined_variable(name.clone(), *node.span()));
                }
                self.instructions.push_global(name.clone());
                self.undeclared_lets.insert(name.clone());
            }
            _ => {
                // Other node types don't need pre-registration
            }
        }

        Ok(())
    }

    fn inc_depth(&mut self) {
        self.instructions.inc_depth();
    }

    /// Leave a block scope. Its variables go out of scope, but their slots
    /// keep their values until a later variable reuses them or the call
    /// returns: a frame's slots are allocated once (see
    /// `InstructionSet::frame_size`), so leaving a scope costs nothing.
    fn dec_depth(&mut self) {
        self.instructions.dec_depth();
    }

    fn define_variable(&mut self, name: String, span: Span) -> WalrusResult<()> {
        if let Some(depth) = self.instructions.resolve_depth(&name)
            && depth >= self.instructions.local_depth()
        {
            return Err(self.redefined_variable(name, span));
        }

        let index = self.instructions.push_local(name);
        self.instructions
            .push(Instruction::new(Opcode::Define(index), span));
        Ok(())
    }

    fn define_global_variable(&mut self, name: String, span: Span) -> WalrusResult<()> {
        let index = if self.undeclared_lets.remove(&name) {
            self.instructions
                .resolve_global_index(&name)
                .expect("reserved by pre_register_declarations") as u32
        } else if self.instructions.resolve_global_index(&name).is_some() {
            return Err(self.redefined_variable(name, span));
        } else {
            self.instructions.push_global(name)
        };

        self.instructions
            .push(Instruction::new(Opcode::StoreGlobal(index), span));
        Ok(())
    }

    /// The members of a struct with declared fields, with an `init` that
    /// sets each field from its argument and then runs the struct's own
    /// `init : self`, if it has one. The fields are also in scope as
    /// variables in that `init`.
    fn with_field_init(
        &self,
        name: &str,
        fields: Vec<String>,
        mut members: Vec<Node>,
        span: Span,
    ) -> WalrusResult<Vec<Node>> {
        if fields.is_empty() {
            return Ok(members);
        }
        let invalid = |message: String| {
            Box::new(WalrusError::InvalidStruct {
                message,
                context: self.source_ref.error_context(span),
            })
        };
        for (index, field) in fields.iter().enumerate() {
            if field == "self" {
                return Err(invalid(format!(
                    "Struct '{name}' cannot have a field named 'self'"
                )));
            }
            if fields[..index].contains(field) {
                return Err(invalid(format!(
                    "Struct '{name}' declares the field '{field}' twice"
                )));
            }
        }

        let init = members.iter().position(|member| {
            matches!(member.kind(), NodeKind::StructFunctionDefinition(method, _, _) if method == "init")
        });
        let (init_span, body) = match init.map(|index| members.remove(index)) {
            Some(member) => {
                let init_span = *member.span();
                let NodeKind::StructFunctionDefinition(_, args, body) = member.into_kind() else {
                    unreachable!("found as a method above");
                };
                if args != ["self"] {
                    return Err(invalid(format!(
                        "'init' of struct '{name}' must take only 'self': its fields ({}) are \
                         set from the arguments of '{name}(...)' before it runs",
                        fields.join(", ")
                    )));
                }
                (init_span, Some(*body))
            }
            None => (span, None),
        };

        let node = |kind| Node::new(kind, init_span);
        let mut statements: Vec<Node> = fields
            .iter()
            .map(|field| {
                node(NodeKind::IndexAssign(
                    Box::new(node(NodeKind::Ident("self".to_string()))),
                    Box::new(node(NodeKind::String(field.clone()))),
                    Box::new(node(NodeKind::Ident(field.clone()))),
                ))
            })
            .collect();
        statements.extend(body);
        let args = std::iter::once("self".to_string()).chain(fields).collect();
        members.push(node(NodeKind::StructFunctionDefinition(
            "init".to_string(),
            args,
            Box::new(node(NodeKind::Statements(statements))),
        )));
        Ok(members)
    }

    fn redefined_variable(&self, name: String, span: Span) -> Box<WalrusError> {
        Box::new(WalrusError::RedefinedVariable {
            name,
            context: self.source_ref.error_context(span),
        })
    }

    fn define_parameter(&mut self, name: String) {
        // Define parameter in locals without emitting Store opcode
        // The value will already be in locals when the function is called
        self.instructions.push_local(name);
    }

    fn emit_named_function_definition(
        &mut self,
        name: String,
        args: Vec<String>,
        body: Node,
        span: Span,
        is_async: bool,
    ) -> WalrusResult<()> {
        let is_global = self.depth == 0;

        // Get the function index - use pre-registered index if it exists (forward declaration),
        // otherwise register it now.
        let func_index = if is_global {
            if let Some(index) = self.instructions.resolve_global_index(&name) {
                index as u32
            } else {
                self.instructions.push_global(name.clone())
            }
        } else {
            if let Some(depth) = self.instructions.resolve_depth(&name)
                && depth >= self.instructions.local_depth()
            {
                return Err(self.redefined_variable(name, span));
            }
            self.instructions.push_local(name.clone())
        };

        let mut emitter = self.new_child(true);
        let arg_len = args.len();

        for arg in args {
            emitter.define_parameter(arg);
        }

        emitter.emit(body)?;
        emitter.emit_void(span);
        emitter.emit_return(span);

        let captures = emitter.captures.clone();
        let func_instructions = emitter.instruction_set();
        self.note_captures(&captures);
        // A function that calls itself captures its own slot, so the slot
        // must hold a fresh cell, not one left by an earlier variable.
        let captures_itself = captures.contains(&CaptureSource::Local(func_index));

        let vm_function = if is_async {
            VmFunction::new_async(name.clone(), arg_len, func_instructions).with_captures(captures)
        } else {
            VmFunction::new(name.clone(), arg_len, func_instructions).with_captures(captures)
        };
        let func = self
            .heap
            .push(HeapValue::Function(WalrusFunction::Vm(Rc::new(
                vm_function,
            ))));

        let index = self.instructions.push_constant(func);
        if is_global {
            self.instructions
                .push(Instruction::new(Opcode::Closure(index), span));
            self.instructions
                .push(Instruction::new(Opcode::StoreGlobal(func_index), span));
        } else if captures_itself {
            // Start the variable before the closure captures it, then store
            // the closure through the captured cell.
            self.emit_void(span);
            self.instructions
                .push(Instruction::new(Opcode::Define(func_index), span));
            self.instructions
                .push(Instruction::new(Opcode::Closure(index), span));
            self.instructions
                .push(Instruction::new(Opcode::StoreAt(func_index), span));
        } else {
            self.instructions
                .push(Instruction::new(Opcode::Closure(index), span));
            self.instructions
                .push(Instruction::new(Opcode::Define(func_index), span));
        }

        Ok(())
    }

    fn emit_anon_function_definition(
        &mut self,
        args: Vec<String>,
        body: Node,
        span: Span,
        is_async: bool,
    ) -> WalrusResult<()> {
        let mut emitter = self.new_child(true);
        let arg_len = args.len();

        for arg in args {
            emitter.define_parameter(arg);
        }

        emitter.emit(body)?;
        emitter.emit_void(span);
        emitter.emit_return(span);

        let name = "<anonymous>";
        let captures = emitter.captures.clone();
        let func_instructions = emitter.instruction_set();
        self.note_captures(&captures);
        let vm_function = if is_async {
            VmFunction::new_async(name, arg_len, func_instructions).with_captures(captures)
        } else {
            VmFunction::new(name, arg_len, func_instructions).with_captures(captures)
        };
        let func = self
            .heap
            .push(HeapValue::Function(WalrusFunction::Vm(Rc::new(
                vm_function,
            ))));

        let index = self.instructions.push_constant(func);
        self.instructions
            .push(Instruction::new(Opcode::Closure(index), span));

        Ok(())
    }

    /// Emit bytecode for a function call.
    /// If `is_tail_call` is true, emits TailCall opcode (for tail call optimization).
    /// Otherwise emits regular Call opcode.
    fn emit_function_call(
        &mut self,
        func: Node,
        args: Vec<Node>,
        span: Span,
        is_tail_call: bool,
    ) -> WalrusResult<()> {
        // Check if this is a method call (e.g., arr.push(x) or Calculator.add(a, b))
        if let NodeKind::MemberAccess(object, method_name) = func.kind() {
            let arg_len = args.len();

            // Emit the object first
            self.emit(*object.clone())?;

            // Emit all arguments
            for arg in args {
                self.emit(arg)?;
            }

            let method_str = self.heap.push(HeapValue::String(method_name));
            let name = self.instructions.push_constant(method_str);
            self.instructions.push(Instruction::new(
                Opcode::CallMethod(name, arg_len as u32),
                span,
            ));

            // Method calls can't be tail-optimized (for now)
            if is_tail_call {
                self.instructions
                    .push(Instruction::new(Opcode::Return, span));
            }
            return Ok(());
        }

        // Regular or tail function call
        let arg_len = args.len();

        for arg in args {
            self.emit(arg)?;
        }

        self.emit(func)?;

        if is_tail_call {
            self.instructions
                .push(Instruction::new(Opcode::TailCall(arg_len as u32), span));
            // The interpreter never gets here, but native code makes a tail
            // call as a call: if the callee then continues in the
            // interpreter, the caller resumes here and returns the result.
            self.instructions
                .push(Instruction::new(Opcode::Return, span));
        } else {
            self.instructions
                .push(Instruction::new(Opcode::Call(arg_len as u32), span));
        }

        Ok(())
    }

    /// Finish compiling: fuse instruction sequences and, if requested, build
    /// the debugger's line table for the final instruction stream.
    pub fn instruction_set(mut self) -> InstructionSet {
        self.instructions.lower_definitions(&self.captured_slots);
        peephole::fuse(&mut self.instructions);
        if self.debug_info {
            self.build_debug_info();
        }
        self.instructions.log_disassembly();
        self.instructions
    }

    /// Record debug information (a line table and variable names) when the
    /// instruction set is finished.
    pub fn enable_debug_info(&mut self) {
        self.debug_info = true;
    }

    pub fn emit_void(&mut self, span: Span) {
        self.instructions.push(Instruction::new(Opcode::Void, span));
    }

    pub fn emit_return(&mut self, span: Span) {
        self.instructions
            .push(Instruction::new(Opcode::Return, span));
    }

    /// Emit a constant value (used by constant folding).
    /// Emit `node` and store its value in a new local that no program can
    /// name, for code that must evaluate an expression once and use it
    /// twice. Returns the local's name.
    fn emit_to_hidden_local(&mut self, purpose: &str, node: Node) -> WalrusResult<String> {
        let span = *node.span();
        let name = format!("%{purpose}{}", self.instructions.len());
        self.emit(node)?;
        let slot = self.instructions.push_local(name.clone());
        self.instructions
            .push(Instruction::new(Opcode::StoreAt(slot), span));
        Ok(name)
    }

    fn emit_constant(&mut self, value: Value, span: Span) {
        match value {
            Value::Bool(Bool::True) => {
                self.instructions.push(Instruction::new(Opcode::True, span));
            }
            Value::Bool(Bool::False) => {
                self.instructions
                    .push(Instruction::new(Opcode::False, span));
            }
            _ => {
                let index = self.instructions.push_constant(value);
                let opcode = match index {
                    0 => Opcode::LoadConst0,
                    1 => Opcode::LoadConst1,
                    _ => Opcode::LoadConst(index),
                };
                self.instructions.push(Instruction::new(opcode, span));
            }
        }
    }

    /// Build debug information for the instruction set.
    /// This maps instruction pointers to source line numbers and stores variable names.
    fn build_debug_info(&mut self) {
        use crate::vm::instruction_set::{DebugInfo, LineTable};

        let source = self.source_ref.source();

        // Precompute line offsets (byte offset where each line starts)
        let line_offsets: Vec<usize> = std::iter::once(0)
            .chain(source.match_indices('\n').map(|(i, _)| i + 1))
            .collect();

        // Helper to convert byte offset to line number (1-indexed)
        let byte_to_line = |byte_offset: usize| -> usize {
            match line_offsets.binary_search(&byte_offset) {
                Ok(i) => i + 1, // Exact match at start of line
                Err(i) => i,    // Between lines, return the line we're in
            }
        };

        // Build line table by walking instructions
        let mut line_table = LineTable::new();
        let mut current_line: Option<usize> = None;
        let mut line_start_ip: usize = 0;

        for ip in 0..self.instructions.len() {
            let line = byte_to_line(self.instructions.span(ip).0);

            match current_line {
                None => {
                    current_line = Some(line);
                    line_start_ip = ip;
                }
                Some(prev_line) if prev_line != line => {
                    // New line, close the previous entry
                    line_table.add_entry(prev_line, line_start_ip, ip);
                    current_line = Some(line);
                    line_start_ip = ip;
                }
                _ => {} // Same line, continue
            }
        }

        // Close final line entry
        if let Some(line) = current_line {
            line_table.add_entry(line, line_start_ip, self.instructions.len());
        }

        // Copy variable names from symbol tables
        let local_names = self.instructions.locals.get_all_names();
        let global_names = self.instructions.globals.get_all_names();

        self.instructions.debug_info = Some(DebugInfo {
            local_names,
            global_names,
            line_table,
            source: source.to_string(),
        });
    }
}

fn default_import_alias(module_name: &str) -> String {
    let tail = module_name.rsplit('/').next().unwrap_or(module_name);
    tail.strip_suffix(".walrus").unwrap_or(tail).to_string()
}

/// A `match` as `if`-`else` chain on the hidden local `name` holding the
/// subject, or `None` if there are no arms.
/// Whether a match arm's body is a block or a statement, which have no
/// value, rather than an expression.
fn is_arm_statement(kind: &NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::Statements(_)
            | NodeKind::Assign(..)
            | NodeKind::Reassign(..)
            | NodeKind::IndexAssign(..)
            | NodeKind::MemberUpdate(..)
            | NodeKind::IndexUpdate(..)
            | NodeKind::Return(_)
            | NodeKind::Break
            | NodeKind::Continue
            | NodeKind::Throw(_)
            | NodeKind::Print(_)
            | NodeKind::Println(_)
    )
}

/// The `if`-`else` chain a `match` on the value in local `name` runs: `if`
/// statements, or for a match used as a `value`, `if`-`else` expressions
/// that give `void` when no arm matches.
fn match_chain(
    name: &str,
    subject_span: Span,
    arms: Vec<(Vec<Node>, Box<Node>)>,
    value: bool,
) -> Option<Node> {
    let subject = || Box::new(Node::new(NodeKind::Ident(name.to_string()), subject_span));
    let mut chain: Option<Box<Node>> = None;
    for (patterns, body) in arms.into_iter().rev() {
        let mut condition: Option<Box<Node>> = None;
        let mut always = false;
        for pattern in patterns.into_iter().rev() {
            let span = *pattern.span();
            let test = match pattern.into_kind() {
                NodeKind::Ident(ident) if ident == "_" => {
                    always = true;
                    continue;
                }
                NodeKind::Range(start, end) => {
                    let below = Box::new(Node::new(
                        NodeKind::BinOp(subject(), Opcode::Less, end),
                        span,
                    ));
                    match start {
                        Some(start) => {
                            let above = Box::new(Node::new(
                                NodeKind::BinOp(subject(), Opcode::GreaterEqual, start),
                                span,
                            ));
                            Box::new(Node::new(NodeKind::BinOp(above, Opcode::And, below), span))
                        }
                        None => below,
                    }
                }
                kind => Box::new(Node::new(
                    NodeKind::BinOp(subject(), Opcode::Equal, Box::new(Node::new(kind, span))),
                    span,
                )),
            };
            condition = Some(match condition {
                Some(rest) => {
                    let span = Span::new(test.span().file_id(), test.span().0, rest.span().1);
                    Box::new(Node::new(NodeKind::BinOp(test, Opcode::Or, rest), span))
                }
                None => test,
            });
        }
        let span = *body.span();
        chain = Some(match condition {
            Some(condition) if !always => {
                if value {
                    let otherwise =
                        chain.unwrap_or_else(|| Box::new(Node::new(NodeKind::Void, span)));
                    Box::new(Node::new(
                        NodeKind::Ternary(body, condition, otherwise),
                        span,
                    ))
                } else {
                    Box::new(Node::new(NodeKind::If(condition, body, chain), span))
                }
            }
            // `_` among the patterns: the arm always runs, and later arms never.
            _ => body,
        });
    }
    chain.map(|chain| *chain)
}
