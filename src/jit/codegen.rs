//! Translation of analyzed bytecode to native code with Cranelift.
//!
//! Each local slot and each operand stack position is a pair of Cranelift
//! variables, the value's tag and payload, so values live in registers. Where
//! the analysis knows a value's type the code skips checking its tag, and
//! integer and float arithmetic and comparisons run inline; integer overflow
//! and every other error exit to the interpreter, which raises it.
//!
//! The function starts with a jump table over its entries: the direct call
//! entry and the resume points. Each loads the locals and operands from the VM
//! stack and checks their tags against the types the analysis assumed there
//! before running. Every exit writes them back. Frames are addressed by stack
//! index from the context's stack pointer, which is reloaded after anything
//! that may move the stack.
//!
//! Calls to compiled functions go straight to their native code through a
//! cache at each call site (see [`super::native`]).

use cranelift_codegen::Context;
use cranelift_codegen::entity::EntityRef;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F64, I8, I32, I64};
use cranelift_codegen::ir::{
    self, AbiParam, Block, InstBuilder, JumpTableData, MemFlags, SigRef, StackSlotData,
    StackSlotKind, Value as IrValue,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::Module;

use super::analysis::{Analysis, Successors, Ty, binary_result, exits_to_interpreter, successors};
use super::native::{
    CallCache, CallKind, Helper, HelperFn, NativeFn, Status, binary_op_code, offset,
};
use crate::gc::policy_offset;
use crate::value::Value;
use crate::vm::instruction_set::InstructionSet;
use crate::vm::opcode::{BinaryOp, Opcode};

/// Functions larger than this stay interpreted.
const MAX_CODE_LEN: usize = 20_000;
/// Code with more locals and operands than this stays interpreted.
const MAX_SLOTS: usize = 2_000;

/// Owns the executable memory of compiled code. Code is never freed: a
/// compiled function stays valid for the life of the thread.
pub struct Compiler {
    module: JITModule,
    ctx: Context,
    builder_ctx: FunctionBuilderContext,
}

impl Compiler {
    pub fn new() -> Result<Self, String> {
        let mut flags = settings::builder();
        flags
            .set("opt_level", "speed")
            .map_err(|e| format!("opt_level: {e}"))?;
        // The generated code is checked by tests; skip verifying it at runtime.
        flags
            .set(
                "enable_verifier",
                if cfg!(debug_assertions) {
                    "true"
                } else {
                    "false"
                },
            )
            .map_err(|e| format!("enable_verifier: {e}"))?;
        let isa = cranelift_native::builder()
            .map_err(|e| format!("host ISA: {e}"))?
            .finish(settings::Flags::new(flags))
            .map_err(|e| format!("host ISA: {e}"))?;
        let module = JITModule::new(JITBuilder::with_isa(
            isa,
            cranelift_module::default_libcall_names(),
        ));
        Ok(Self {
            ctx: module.make_context(),
            module,
            builder_ctx: FunctionBuilderContext::new(),
        })
    }

    /// Compile `code`, analyzed as `analysis`, calling the runtime through
    /// `helpers`. `arity` is the number of arguments its function takes, and
    /// `caches` the address of its [`call_sites`] call caches.
    pub fn compile(
        &mut self,
        code: &CodeImage,
        analysis: &Analysis,
        helpers: fn(Helper) -> HelperFn,
        arity: usize,
        caches: usize,
    ) -> Result<Compiled, String> {
        let frame_size = code.frame_size();
        if code.len() > MAX_CODE_LEN || frame_size + analysis.max_depth > MAX_SLOTS {
            return Err("code too large".into());
        }
        if arity > frame_size {
            return Err("more parameters than locals".into());
        }

        self.module.clear_context(&mut self.ctx);
        self.ctx.func.signature = native_signature(self.ctx.func.signature.call_conv);

        let resume_points = {
            let builder = FunctionBuilder::new(&mut self.ctx.func, &mut self.builder_ctx);
            Gen::new(builder, code, analysis, helpers, arity, caches as i64).run()
        };

        let id = self
            .module
            .declare_anonymous_function(&self.ctx.func.signature)
            .map_err(|e| e.to_string())?;
        let defined = self.module.define_function(id, &mut self.ctx);
        self.module.clear_context(&mut self.ctx);
        defined.map_err(|e| format!("{e:?}"))?;
        self.module
            .finalize_definitions()
            .map_err(|e| e.to_string())?;

        let pointer = self.module.get_finalized_function(id);
        // SAFETY: the function was generated with exactly `NativeFn`'s
        // signature, and the module never frees its code.
        let entry = unsafe { std::mem::transmute::<*const u8, NativeFn>(pointer) };
        Ok(Compiled {
            entry,
            resume_points,
            needs_frame: needs_frame(code.opcodes(), analysis),
        })
    }
}

/// What compiling a code unit produced.
pub struct Compiled {
    pub entry: NativeFn,
    /// Each resume point, with its operand stack depth.
    pub resume_points: Vec<(usize, usize)>,
    /// See [`CompiledCode::needs_frame`](super::native::CompiledCode).
    pub needs_frame: bool,
}

/// The parts of a code unit the compiler reads, copied so that it can
/// compile on its own thread.
pub struct CodeImage {
    opcodes: Box<[Opcode]>,
    constants: Box<[Value]>,
    frame_size: usize,
    /// The address of the `InstructionSet`, which native code compares
    /// against to recognize calls of itself.
    identity: usize,
}

impl CodeImage {
    pub fn new(code: &InstructionSet) -> Self {
        Self {
            opcodes: code.opcodes().into(),
            constants: code.constants.as_slice().into(),
            frame_size: code.frame_size(),
            identity: std::ptr::from_ref(code) as usize,
        }
    }

    fn opcodes(&self) -> &[Opcode] {
        &self.opcodes
    }

    fn get_constant(&self, index: u32) -> Value {
        self.constants[index as usize]
    }

    fn frame_size(&self) -> usize {
        self.frame_size
    }

    fn len(&self) -> usize {
        self.opcodes.len()
    }
}

/// How many call caches code with `opcodes` uses: one per call site.
pub fn call_sites(opcodes: &[Opcode]) -> usize {
    opcodes.iter().filter(|&&op| is_call_site(op)).count()
}

fn is_call_site(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call(_) | Opcode::CallGlobal(..) | Opcode::TailCall(_) | Opcode::CallMethod(..)
    )
}

/// Whether code needs a `CallFrame` while it runs: it creates closures or
/// uses captured variables.
fn needs_frame(opcodes: &[Opcode], analysis: &Analysis) -> bool {
    analysis.cells.iter().any(|&cell| cell)
        || opcodes.iter().any(|op| {
            matches!(
                op,
                Opcode::LoadUpvalue(_) | Opcode::StoreUpvalue(_) | Opcode::Closure(_)
            )
        })
}

/// The signature of [`NativeFn`].
fn native_signature(call_conv: cranelift_codegen::isa::CallConv) -> ir::Signature {
    let mut signature = ir::Signature::new(call_conv);
    signature.params.extend([
        AbiParam::new(I64),
        AbiParam::new(I64),
        AbiParam::new(I64),
        AbiParam::new(I32),
        AbiParam::new(I32),
    ]);
    signature.returns.push(AbiParam::new(I32));
    signature
}

/// A value in native code: its tag and payload, and what the analysis knows
/// about its type.
#[derive(Clone, Copy)]
struct V {
    tag: IrValue,
    payload: IrValue,
    ty: Ty,
}

const TRUSTED: MemFlags = MemFlags::trusted();
const VALUE_SIZE: i32 = std::mem::size_of::<Value>() as i32;

/// Generates one function.
struct Gen<'a> {
    b: FunctionBuilder<'a>,
    code: &'a CodeImage,
    an: &'a Analysis,
    helpers: fn(Helper) -> HelperFn,
    helper_sig: SigRef,
    native_sig: SigRef,
    frame_size: usize,
    arity: usize,
    /// The address of the call cache of each call site, by instruction.
    caches: Vec<i64>,

    /// The function's parameters: the context, the stack indices of the
    /// frame's locals and operands, and whether its globals are module
    /// bindings.
    ctx: IrValue,
    fp: IrValue,
    base: IrValue,
    module_bound: IrValue,
    /// Scratch memory for passing values to helpers.
    scratch: [ir::StackSlot; 3],

    /// The block starting at each instruction that starts one.
    blocks: Vec<Option<Block>>,
    /// Blocks that exit to the interpreter before an instruction.
    exits: Vec<Option<Block>>,
    /// Blocks that close a loop, by loop header: they poll for garbage
    /// collection when the code calls into the runtime.
    back_edges: Vec<Option<Block>>,
    calls_runtime: bool,
    /// Whether the code calls helpers that allocate.
    allocates: bool,
    /// Where the direct call entry continues: it polls for garbage
    /// collection when the code allocates.
    entry_poll: Option<Block>,
    /// The operand stack depth while generating an instruction.
    depth: usize,
}

impl<'a> Gen<'a> {
    fn new(
        mut b: FunctionBuilder<'a>,
        code: &'a CodeImage,
        an: &'a Analysis,
        helpers: fn(Helper) -> HelperFn,
        arity: usize,
        caches: i64,
    ) -> Self {
        let frame_size = code.frame_size();
        // A tag and a payload per slot, then the frame's two addresses.
        for index in 0..2 * (frame_size + an.max_depth) + 2 {
            b.declare_var(Variable::new(index), I64);
        }

        let mut helper_sig = ir::Signature::new(b.func.signature.call_conv);
        helper_sig.params.push(AbiParam::new(I64));
        helper_sig.params.push(AbiParam::new(I32));
        helper_sig.params.push(AbiParam::new(I32));
        helper_sig.params.extend([AbiParam::new(I64); 3]);
        helper_sig.returns.push(AbiParam::new(I32));
        let helper_sig = b.import_signature(helper_sig);
        let native_sig = b.import_signature(native_signature(b.func.signature.call_conv));

        let scratch = [(); 3].map(|_| {
            b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                VALUE_SIZE as u32,
                3,
            ))
        });

        let len = code.len();
        // Placeholders until the entry block defines them.
        let placeholder = IrValue::new(0);
        Self {
            b,
            code,
            an,
            helpers,
            helper_sig,
            native_sig,
            frame_size,
            arity,
            caches: cache_addresses(code, caches),
            ctx: placeholder,
            fp: placeholder,
            base: placeholder,
            module_bound: placeholder,
            scratch,
            blocks: vec![None; len],
            exits: vec![None; len],
            back_edges: vec![None; len],
            calls_runtime: false,
            allocates: false,
            entry_poll: None,
            depth: 0,
        }
    }

    /// Generate the function. Returns the resume points, with their operand
    /// stack depths, in resume index order.
    fn run(mut self) -> Vec<(usize, usize)> {
        let ops = self.code.opcodes();
        let len = ops.len();

        // Instructions native code reaches from a resume point.
        let mut reachable = vec![false; len];
        let mut worklist = self.an.resume_points.clone();
        while let Some(ip) = worklist.pop() {
            if std::mem::replace(&mut reachable[ip], true) {
                continue;
            }
            if exits_to_interpreter(ops[ip]) {
                continue;
            }
            worklist.extend(
                successors(ops[ip], ip)
                    .iter()
                    .filter(|&next| !reachable[next]),
            );
        }

        // Blocks start at resume points, jump targets and after branches.
        let mut leader = vec![false; len];
        for &ip in &self.an.resume_points {
            leader[ip] = true;
        }
        for (ip, &op) in ops.iter().enumerate() {
            if !reachable[ip] || exits_to_interpreter(op) {
                continue;
            }
            let falls_through = matches!(successors(op, ip), Successors::One(next) if next == ip + 1)
                && !matches!(op, Opcode::Jump(_));
            if !falls_through {
                for target in successors(op, ip).iter() {
                    leader[target] = true;
                }
            }
        }
        for ip in 0..len {
            if leader[ip] && reachable[ip] {
                self.blocks[ip] = Some(self.b.create_block());
            }
        }

        // Entry: dispatch on the resume index.
        let entry = self.b.create_block();
        self.b.append_block_params_for_function_params(entry);
        self.b.switch_to_block(entry);
        let params = self.b.block_params(entry).to_vec();
        let resume = params[3];
        (self.ctx, self.fp, self.base, self.module_bound) =
            (params[0], params[1], params[2], params[4]);
        self.reload_addresses();

        let guard_failed = self.b.create_block();
        // The direct call entry, then the resume points.
        let resume_blocks: Vec<Block> = (0..=self.an.resume_points.len())
            .map(|_| self.b.create_block())
            .collect();
        let calls: Vec<_> = resume_blocks
            .iter()
            .map(|&block| self.b.func.dfg.block_call(block, &[]))
            .collect();
        let default = self.b.func.dfg.block_call(guard_failed, &[]);
        let table = self
            .b
            .create_jump_table(JumpTableData::new(default, &calls));
        self.b.ins().br_table(resume, table);

        self.b.switch_to_block(guard_failed);
        let status = self.b.ins().iconst(I32, Status::GuardFailed as i64);
        self.b.ins().return_(&[status]);

        self.b.switch_to_block(resume_blocks[0]);
        self.direct_entry(guard_failed);
        let mut resume_points = Vec::new();
        for (index, &ip) in self.an.resume_points.clone().iter().enumerate() {
            self.b.switch_to_block(resume_blocks[index + 1]);
            self.resume(ip, guard_failed);
            resume_points.push((ip, self.an.state(ip).stack.len()));
        }

        // The instructions.
        let mut open = false;
        for ip in 0..len {
            if !reachable[ip] {
                debug_assert!(!open, "native code falls through into unreachable code");
                continue;
            }
            if let Some(block) = self.blocks[ip] {
                if open {
                    self.b.ins().jump(block, &[]);
                }
                self.b.switch_to_block(block);
            } else if !open {
                // Only reachable past an instruction that always exits
                // here (for example `x += 1` on a string): dead code.
                let block = self.b.create_block();
                self.b.switch_to_block(block);
            }
            open = self.instruction(ip, ops[ip]);
        }

        self.finish_back_edges();
        self.finish_entry_poll();
        self.finish_exits();
        self.b.seal_all_blocks();
        self.b.finalize();
        resume_points
    }

    // ------------------------------------------------------------------
    // Variables
    // ------------------------------------------------------------------

    fn local_vars(&self, slot: usize) -> (Variable, Variable) {
        (Variable::new(2 * slot), Variable::new(2 * slot + 1))
    }

    fn operand_vars(&self, index: usize) -> (Variable, Variable) {
        let base = 2 * (self.frame_size + index);
        (Variable::new(base), Variable::new(base + 1))
    }

    fn read_vars(&mut self, (tag, payload): (Variable, Variable), ty: Ty) -> V {
        let tag = match ty.tag() {
            Some(known) => self.b.ins().iconst(I64, known as i64),
            None => self.b.use_var(tag),
        };
        V {
            tag,
            payload: self.b.use_var(payload),
            ty,
        }
    }

    fn write_vars(&mut self, (tag, payload): (Variable, Variable), value: V) {
        self.b.def_var(tag, value.tag);
        self.b.def_var(payload, value.payload);
    }

    fn is_cell(&self, slot: u32) -> bool {
        self.an.cells[slot as usize]
    }

    /// Read a local before instruction `ip`.
    fn read_local(&mut self, ip: usize, slot: u32) -> V {
        if self.is_cell(slot) {
            let out = self.call_helper_out(Helper::ReadLocal, ip, slot, &[]);
            return out;
        }
        let ty = self.an.local(ip, slot);
        self.read_vars(self.local_vars(slot as usize), ty)
    }

    /// Write a local as instruction `ip` does (through its cell if captured).
    fn write_local(&mut self, ip: usize, slot: u32, value: V) {
        if self.is_cell(slot) {
            self.call_helper_checked(Helper::WriteLocal, ip, slot, &[value]);
        } else {
            self.write_vars(self.local_vars(slot as usize), value);
        }
    }

    /// Start a new variable in a slot: replaces a captured slot's cell.
    fn define_local(&mut self, slot: u32, value: V) {
        if self.is_cell(slot) {
            let locals = self.locals();
            self.store_value(locals, slot as usize, value);
        } else {
            self.write_vars(self.local_vars(slot as usize), value);
        }
    }

    /// The operand `from_top` places below the top before instruction `ip`.
    fn operand(&mut self, ip: usize, from_top: usize) -> V {
        let stack = &self.an.state(ip).stack;
        let index = stack.len() - 1 - from_top;
        let ty = stack[index];
        self.read_vars(self.operand_vars(index), ty)
    }

    fn push(&mut self, value: V) {
        let vars = self.operand_vars(self.depth);
        self.write_vars(vars, value);
        self.depth += 1;
    }

    fn constant(&mut self, value: Value) -> V {
        V {
            tag: self.b.ins().iconst(I64, value.tag() as i64),
            payload: self.b.ins().iconst(I64, value.payload_bits() as i64),
            ty: Ty::of(&value),
        }
    }

    fn int(&mut self, payload: IrValue) -> V {
        V {
            tag: self.b.ins().iconst(I64, Value::TAG_INT as i64),
            payload,
            ty: Ty::Int,
        }
    }

    fn float(&mut self, value: IrValue) -> V {
        V {
            tag: self.b.ins().iconst(I64, Value::TAG_FLOAT as i64),
            payload: self.b.ins().bitcast(I64, MemFlags::new(), value),
            ty: Ty::Float,
        }
    }

    /// A boolean from an `i8` condition.
    fn boolean(&mut self, condition: IrValue) -> V {
        V {
            tag: self.b.ins().iconst(I64, Value::TAG_BOOL as i64),
            payload: self.b.ins().uextend(I64, condition),
            ty: Ty::Bool,
        }
    }

    // ------------------------------------------------------------------
    // Entering and leaving native code
    // ------------------------------------------------------------------

    /// The address of stack slot `index`.
    /// The variables holding the addresses of the frame's first local and
    /// first operand.
    fn address_vars(&self) -> (Variable, Variable) {
        let first = 2 * (self.frame_size + self.an.max_depth);
        (Variable::new(first), Variable::new(first + 1))
    }

    /// Compute the frame's addresses. The stack can move whenever the
    /// runtime runs, so this follows every call out of native code.
    fn reload_addresses(&mut self) {
        let stack = self.b.ins().load(I64, TRUSTED, self.ctx, offset::STACK);
        let fp_bytes = self.b.ins().imul_imm(self.fp, i64::from(VALUE_SIZE));
        let base_bytes = self.b.ins().imul_imm(self.base, i64::from(VALUE_SIZE));
        let locals = self.b.ins().iadd(stack, fp_bytes);
        let operands = self.b.ins().iadd(stack, base_bytes);
        let (locals_var, operands_var) = self.address_vars();
        self.b.def_var(locals_var, locals);
        self.b.def_var(operands_var, operands);
    }

    /// The address of the frame's first local.
    fn locals(&mut self) -> IrValue {
        self.b.use_var(self.address_vars().0)
    }

    /// The address of the frame's first operand.
    fn operands(&mut self) -> IrValue {
        self.b.use_var(self.address_vars().1)
    }

    /// The direct call entry: the arguments are on the stack, the other
    /// locals are void.
    fn direct_entry(&mut self, guard_failed: Block) {
        let state = self.an.state(0).clone();
        let locals = self.locals();
        let mut ok: Option<IrValue> = None;
        for slot in 0..self.frame_size {
            if self.an.cells[slot] {
                continue;
            }
            let vars = self.local_vars(slot);
            if slot >= self.arity {
                let void = self.constant(Value::Void);
                self.write_vars(vars, void);
                if !matches!(state.locals[slot], Ty::Void | Ty::Any | Ty::Bottom) {
                    let no = self.b.ins().iconst(I8, 0);
                    ok = Some(no);
                }
                continue;
            }
            let offset = slot as i32 * VALUE_SIZE;
            let tag = self.b.ins().load(I64, TRUSTED, locals, offset);
            let payload = self.b.ins().load(I64, TRUSTED, locals, offset + 8);
            self.b.def_var(vars.0, tag);
            self.b.def_var(vars.1, payload);
            if let Some(expected) = state.locals[slot].tag() {
                let matches = self.b.ins().icmp_imm(IntCC::Equal, tag, expected as i64);
                ok = Some(match ok {
                    Some(previous) => self.b.ins().band(previous, matches),
                    None => matches,
                });
            }
        }
        let body = self.b.create_block();
        self.entry_poll = Some(body);
        match ok {
            Some(ok) => {
                self.b.ins().brif(ok, body, &[], guard_failed, &[]);
            }
            None => {
                self.b.ins().jump(body, &[]);
            }
        }
    }

    /// Fill the block after the direct entry's checks. A direct call skips
    /// the interpreter's safepoint on function entry, so code that allocates
    /// polls for garbage collection there itself.
    fn finish_entry_poll(&mut self) {
        let Some(block) = self.entry_poll else {
            return;
        };
        let body = self.blocks[0].expect("the start is a resume point");
        self.b.switch_to_block(block);
        if self.allocates {
            self.poll_gc(0, body);
        } else {
            self.b.ins().jump(body, &[]);
        }
    }

    /// Collect garbage if due, with the state at `ip`, then go to `next`.
    fn poll_gc(&mut self, ip: usize, next: Block) {
        // `GcPolicy::should_collect`, inline.
        let policy = self.b.ins().load(I64, TRUSTED, self.ctx, offset::GC);
        let field = |this: &mut Self, offset: i32| this.b.ins().load(I64, TRUSTED, policy, offset);
        let allocations = field(self, policy_offset::ALLOCATIONS);
        let next_allocations = field(self, policy_offset::NEXT_ALLOCATIONS);
        let bytes = field(self, policy_offset::BYTES);
        let next_bytes = field(self, policy_offset::NEXT_BYTES);
        let by_count = self.b.ins().icmp(
            IntCC::UnsignedGreaterThanOrEqual,
            allocations,
            next_allocations,
        );
        let by_bytes = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, bytes, next_bytes);
        let due = self.b.ins().bor(by_count, by_bytes);
        let collect = self.b.create_block();
        self.b.ins().brif(due, collect, &[], next, &[]);
        self.b.set_cold_block(collect);
        self.b.switch_to_block(collect);
        let depth = self.an.state(ip).stack.len();
        self.flush(ip, depth);
        self.b
            .ins()
            .store(TRUSTED, self.base, self.ctx, offset::EXIT_BASE);
        self.call_helper(Helper::Collect, ip, depth as u32, &[]);
        self.b.ins().jump(next, &[]);
    }

    /// Load the state at resume point `ip` and check its types.
    fn resume(&mut self, ip: usize, guard_failed: Block) {
        let state = self.an.state(ip).clone();
        let mut ok: Option<IrValue> = None;
        let locals = self.locals();
        let operands = self.operands();
        let slots = (0..self.frame_size)
            .filter(|&slot| !self.an.cells[slot])
            .map(|slot| (locals, slot, self.local_vars(slot), state.locals[slot]))
            .chain((0..state.stack.len()).map(|index| {
                (
                    operands,
                    index,
                    self.operand_vars(index),
                    state.stack[index],
                )
            }))
            .collect::<Vec<_>>();
        for (base, index, (tag_var, payload_var), ty) in slots {
            let offset = index as i32 * VALUE_SIZE;
            let tag = self.b.ins().load(I64, TRUSTED, base, offset);
            let payload = self.b.ins().load(I64, TRUSTED, base, offset + 8);
            self.b.def_var(tag_var, tag);
            self.b.def_var(payload_var, payload);
            if let Some(expected) = ty.tag() {
                let matches = self.b.ins().icmp_imm(IntCC::Equal, tag, expected as i64);
                ok = Some(match ok {
                    Some(previous) => self.b.ins().band(previous, matches),
                    None => matches,
                });
            }
        }
        let body = self.blocks[ip].expect("resume points start blocks");
        match ok {
            Some(ok) => {
                self.b.ins().brif(ok, body, &[], guard_failed, &[]);
            }
            None => {
                self.b.ins().jump(body, &[]);
            }
        }
    }

    /// Write the locals and the operands below `depth` back to the stack,
    /// with the types the analysis gives them at `ip`.
    fn flush(&mut self, ip: usize, depth: usize) {
        let state = self.an.state(ip).clone();
        let locals = self.locals();
        for slot in 0..self.frame_size {
            if self.an.cells[slot] {
                continue;
            }
            let value = self.read_vars(self.local_vars(slot), state.locals[slot]);
            self.store_value(locals, slot, value);
        }
        if depth > 0 {
            let operands = self.operands();
            for index in 0..depth {
                let value = self.read_vars(self.operand_vars(index), state.stack[index]);
                self.store_value(operands, index, value);
            }
        }
    }

    fn store_value(&mut self, base: IrValue, index: usize, value: V) {
        let offset = index as i32 * VALUE_SIZE;
        self.b.ins().store(TRUSTED, value.tag, base, offset);
        self.b.ins().store(TRUSTED, value.payload, base, offset + 8);
    }

    /// The block that hands instruction `ip` to the interpreter.
    fn exit(&mut self, ip: usize) -> Block {
        match self.exits[ip] {
            Some(block) => block,
            None => {
                let block = self.b.create_block();
                self.exits[ip] = Some(block);
                block
            }
        }
    }

    fn finish_exits(&mut self) {
        for ip in 0..self.exits.len() {
            let Some(block) = self.exits[ip] else {
                continue;
            };
            self.b.switch_to_block(block);
            let depth = self.an.state(ip).stack.len();
            self.flush(ip, depth);
            let ip_value = self.b.ins().iconst(I64, ip as i64);
            self.b
                .ins()
                .store(TRUSTED, ip_value, self.ctx, offset::EXIT_IP);
            self.b
                .ins()
                .store(TRUSTED, self.base, self.ctx, offset::EXIT_BASE);
            let depth_value = self.b.ins().iconst(I64, depth as i64);
            self.b
                .ins()
                .store(TRUSTED, depth_value, self.ctx, offset::EXIT_DEPTH);
            let status = self.b.ins().iconst(I32, Status::Exit as i64);
            self.b.ins().return_(&[status]);
        }
    }

    /// Continue at `target` from instruction `ip`: through the loop's back
    /// edge block for a backward jump.
    fn target(&mut self, ip: usize, target: usize) -> Block {
        if target > ip {
            return self.blocks[target].expect("jump targets start blocks");
        }
        match self.back_edges[target] {
            Some(block) => block,
            None => {
                let block = self.b.create_block();
                self.back_edges[target] = Some(block);
                block
            }
        }
    }

    fn finish_back_edges(&mut self) {
        for header in 0..self.back_edges.len() {
            let Some(block) = self.back_edges[header] else {
                continue;
            };
            let body = self.blocks[header].expect("loop headers start blocks");
            self.b.switch_to_block(block);
            if self.calls_runtime {
                self.poll_gc(header, body);
            } else {
                // Nothing in the loop can allocate.
                self.b.ins().jump(body, &[]);
            }
        }
    }

    // ------------------------------------------------------------------
    // Runtime helpers
    // ------------------------------------------------------------------

    /// Call a helper with `inputs` in the first scratch slots and the third
    /// slot for its output. Returns its status.
    fn call_helper(&mut self, helper: Helper, ip: usize, immediate: u32, inputs: &[V]) -> IrValue {
        let mut pointers = [IrValue::new(0); 3];
        for (index, slot) in self.scratch.into_iter().enumerate() {
            pointers[index] = self.b.ins().stack_addr(I64, slot, 0);
        }
        for (index, value) in inputs.iter().enumerate() {
            self.b.ins().store(TRUSTED, value.tag, pointers[index], 0);
            self.b
                .ins()
                .store(TRUSTED, value.payload, pointers[index], 8);
        }
        self.call_helper_with(helper, ip, immediate, pointers)
    }

    /// Call a helper with the given pointer arguments.
    fn call_helper_with(
        &mut self,
        helper: Helper,
        ip: usize,
        immediate: u32,
        pointers: [IrValue; 3],
    ) -> IrValue {
        match helper {
            Helper::Collect | Helper::PopFrame | Helper::TailSelf | Helper::StructDefOf => {}
            Helper::Call | Helper::CallMethod => self.calls_runtime = true,
            _ => {
                self.calls_runtime = true;
                self.allocates = true;
            }
        }
        let address = (self.helpers)(helper) as usize as i64;
        let callee = self.b.ins().iconst(I64, address);
        let ip_value = self.b.ins().iconst(I32, ip as i64);
        let immediate = self.b.ins().iconst(I32, i64::from(immediate));
        let call = self.b.ins().call_indirect(
            self.helper_sig,
            callee,
            &[
                self.ctx,
                ip_value,
                immediate,
                pointers[0],
                pointers[1],
                pointers[2],
            ],
        );
        let status = self.b.inst_results(call)[0];
        self.reload_addresses();
        status
    }

    /// Call a helper that produces no value, exiting on failure.
    fn call_helper_checked(&mut self, helper: Helper, ip: usize, immediate: u32, inputs: &[V]) {
        let status = self.call_helper(helper, ip, immediate, inputs);
        self.exit_unless_zero(ip, status);
    }

    /// Call a helper that writes a value of unknown type, exiting on failure.
    fn call_helper_out(&mut self, helper: Helper, ip: usize, immediate: u32, inputs: &[V]) -> V {
        self.call_helper_checked(helper, ip, immediate, inputs);
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
        V {
            tag: self.b.ins().load(I64, TRUSTED, out, 0),
            payload: self.b.ins().load(I64, TRUSTED, out, 8),
            ty: Ty::Any,
        }
    }

    fn exit_unless_zero(&mut self, ip: usize, status: IrValue) {
        let exit = self.exit(ip);
        let next = self.b.create_block();
        self.b.ins().brif(status, exit, &[], next, &[]);
        self.b.switch_to_block(next);
    }

    /// Exit to the interpreter unless `condition` holds.
    fn exit_unless(&mut self, ip: usize, condition: IrValue) {
        let exit = self.exit(ip);
        let next = self.b.create_block();
        self.b.ins().brif(condition, next, &[], exit, &[]);
        self.b.switch_to_block(next);
    }

    /// Exit to the interpreter unless `value` is an integer.
    fn expect_int(&mut self, ip: usize, value: V) -> V {
        if value.ty != Ty::Int {
            let is_int = self
                .b
                .ins()
                .icmp_imm(IntCC::Equal, value.tag, Value::TAG_INT as i64);
            self.exit_unless(ip, is_int);
        }
        V {
            ty: Ty::Int,
            ..value
        }
    }

    // ------------------------------------------------------------------
    // Operators
    // ------------------------------------------------------------------

    /// `a op b` on integers, or `None` for operators done out of line.
    /// Failures (overflow, division by zero) go to `fail`.
    fn int_binary(&mut self, op: BinaryOp, a: IrValue, b: IrValue, fail: Block) -> Option<V> {
        let checked = |this: &mut Self, (result, overflow): (IrValue, IrValue)| {
            let next = this.b.create_block();
            this.b.ins().brif(overflow, fail, &[], next, &[]);
            this.b.switch_to_block(next);
            this.int(result)
        };
        Some(match op {
            BinaryOp::Add => {
                let r = self.b.ins().sadd_overflow(a, b);
                checked(self, r)
            }
            BinaryOp::Subtract => {
                let r = self.b.ins().ssub_overflow(a, b);
                checked(self, r)
            }
            BinaryOp::Multiply => {
                let r = self.b.ins().smul_overflow(a, b);
                checked(self, r)
            }
            BinaryOp::Divide => {
                // Division by zero and `i64::MIN / -1` fail.
                let zero = self.b.ins().icmp_imm(IntCC::Equal, b, 0);
                let min = self.b.ins().icmp_imm(IntCC::Equal, a, i64::MIN);
                let minus_one = self.b.ins().icmp_imm(IntCC::Equal, b, -1);
                let overflow = self.b.ins().band(min, minus_one);
                let bad = self.b.ins().bor(zero, overflow);
                let next = self.b.create_block();
                self.b.ins().brif(bad, fail, &[], next, &[]);
                self.b.switch_to_block(next);
                let quotient = self.b.ins().sdiv(a, b);
                self.int(quotient)
            }
            BinaryOp::Modulo => {
                let zero = self.b.ins().icmp_imm(IntCC::Equal, b, 0);
                let next = self.b.create_block();
                self.b.ins().brif(zero, fail, &[], next, &[]);
                self.b.switch_to_block(next);
                // `x % -1` is 0, which `x % 1` gives without overflowing.
                let minus_one = self.b.ins().icmp_imm(IntCC::Equal, b, -1);
                let one = self.b.ins().iconst(I64, 1);
                let divisor = self.b.ins().select(minus_one, one, b);
                let remainder = self.b.ins().srem(a, divisor);
                self.int(remainder)
            }
            BinaryOp::Less
            | BinaryOp::LessEqual
            | BinaryOp::Greater
            | BinaryOp::GreaterEqual
            | BinaryOp::Equal
            | BinaryOp::NotEqual => {
                let condition = self.b.ins().icmp(int_cc(op), a, b);
                self.boolean(condition)
            }
            BinaryOp::Power | BinaryOp::Index => return None,
        })
    }

    fn as_f64(&mut self, value: V) -> IrValue {
        match value.ty {
            Ty::Int => self.b.ins().fcvt_from_sint(F64, value.payload),
            _ => self.b.ins().bitcast(F64, MemFlags::new(), value.payload),
        }
    }

    /// `a op b` on numbers of which at least one is a float, or `None` for
    /// operators done out of line.
    fn float_binary(&mut self, op: BinaryOp, a: V, b: V) -> Option<V> {
        let compare = float_cc(op);
        if !matches!(
            op,
            BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide
        ) && compare.is_none()
        {
            return None;
        }
        let x = self.as_f64(a);
        let y = self.as_f64(b);
        if let Some(cc) = compare {
            let condition = self.b.ins().fcmp(cc, x, y);
            return Some(self.boolean(condition));
        }
        let result = match op {
            BinaryOp::Add => self.b.ins().fadd(x, y),
            BinaryOp::Subtract => self.b.ins().fsub(x, y),
            BinaryOp::Multiply => self.b.ins().fmul(x, y),
            _ => self.b.ins().fdiv(x, y),
        };
        Some(self.float(result))
    }

    /// `a op b` for instruction `ip`.
    fn binary(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> V {
        let result_ty = binary_result(op, a.ty, b.ty);
        if op == BinaryOp::Index {
            let mut result = self.call_helper_out(Helper::Index, ip, 0, &[a, b]);
            result.ty = result_ty;
            return result;
        }
        match (a.ty, b.ty) {
            (Ty::Int, Ty::Int) if !matches!(op, BinaryOp::Power | BinaryOp::Index) => {
                let exit = self.exit(ip);
                return self
                    .int_binary(op, a.payload, b.payload, exit)
                    .expect("inline integer operator");
            }
            (x, y) if x.is_number() && y.is_number() => {
                if let Some(result) = self.float_binary(op, a, b) {
                    return result;
                }
            }
            (Ty::Bool, Ty::Bool) if matches!(op, BinaryOp::Equal | BinaryOp::NotEqual) => {
                let condition = self.b.ins().icmp(int_cc(op), a.payload, b.payload);
                return self.boolean(condition);
            }
            _ => {}
        }

        let dynamic = matches!(a.ty, Ty::Int | Ty::Any | Ty::Bottom)
            && matches!(b.ty, Ty::Int | Ty::Any | Ty::Bottom)
            && !matches!(op, BinaryOp::Power | BinaryOp::Index);
        if !dynamic {
            let mut result = self.call_helper_out(Helper::Binary, ip, binary_op_code(op), &[a, b]);
            result.ty = result_ty;
            return result;
        }

        // Check for integers at runtime.
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        self.b.append_block_param(merge, I64);
        let both_int = self.both_int(a, b);
        self.b.ins().brif(both_int, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let result = self
            .int_binary(op, a.payload, b.payload, slow)
            .expect("checked above");
        self.b.ins().jump(merge, &[result.tag, result.payload]);

        self.b.switch_to_block(slow);
        let result = self.call_helper_out(Helper::Binary, ip, binary_op_code(op), &[a, b]);
        self.b.ins().jump(merge, &[result.tag, result.payload]);

        self.b.switch_to_block(merge);
        V {
            tag: self.b.block_params(merge)[0],
            payload: self.b.block_params(merge)[1],
            ty: result_ty,
        }
    }

    /// An `i8` that is 1 when both values are integers.
    fn both_int(&mut self, a: V, b: V) -> IrValue {
        let is_int = |this: &mut Self, value: V| {
            (value.ty != Ty::Int).then(|| {
                this.b
                    .ins()
                    .icmp_imm(IntCC::Equal, value.tag, Value::TAG_INT as i64)
            })
        };
        match (is_int(self, a), is_int(self, b)) {
            (Some(x), Some(y)) => self.b.ins().band(x, y),
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => self.b.ins().iconst(I8, 1),
        }
    }

    /// Whether `a op b` holds, as a branch condition (`i8`).
    fn condition(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> IrValue {
        let static_fast = match (a.ty, b.ty) {
            (Ty::Int, Ty::Int) if op.is_comparison() => true,
            (Ty::Bool, Ty::Bool) => matches!(op, BinaryOp::Equal | BinaryOp::NotEqual),
            (x, y) => x.is_number() && y.is_number() && float_cc(op).is_some(),
        };
        if static_fast {
            let value = self.binary(ip, op, a, b);
            return self.b.ins().ireduce(I8, value.payload);
        }

        let dynamic = op.is_comparison()
            && matches!(a.ty, Ty::Int | Ty::Any | Ty::Bottom)
            && matches!(b.ty, Ty::Int | Ty::Any | Ty::Bottom);
        if !dynamic {
            return self.compare_helper(ip, op, a, b);
        }

        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I8);
        let both_int = self.both_int(a, b);
        self.b.ins().brif(both_int, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let holds = self.b.ins().icmp(int_cc(op), a.payload, b.payload);
        self.b.ins().jump(merge, &[holds]);

        self.b.switch_to_block(slow);
        let holds = self.compare_helper(ip, op, a, b);
        self.b.ins().jump(merge, &[holds]);

        self.b.switch_to_block(merge);
        self.b.block_params(merge)[0]
    }

    fn compare_helper(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> IrValue {
        let status = self.call_helper(Helper::Compare, ip, binary_op_code(op), &[a, b]);
        self.decided(ip, status)
    }

    /// The `i8` answer of a helper returning 0, 1, or 2 on failure.
    fn decided(&mut self, ip: usize, status: IrValue) -> IrValue {
        let failed = self.b.ins().icmp_imm(IntCC::UnsignedGreaterThan, status, 1);
        let exit = self.exit(ip);
        let next = self.b.create_block();
        self.b.ins().brif(failed, exit, &[], next, &[]);
        self.b.switch_to_block(next);
        self.b.ins().ireduce(I8, status)
    }

    /// Whether `value` is truthy (`i8`).
    fn truthy(&mut self, ip: usize, value: V) -> IrValue {
        match value.ty {
            Ty::Bool => self.b.ins().icmp_imm(IntCC::NotEqual, value.payload, 0),
            Ty::Any | Ty::Bottom => {
                let fast = self.b.create_block();
                let slow = self.b.create_block();
                let merge = self.b.create_block();
                self.b.append_block_param(merge, I8);
                let is_bool =
                    self.b
                        .ins()
                        .icmp_imm(IntCC::Equal, value.tag, Value::TAG_BOOL as i64);
                self.b.ins().brif(is_bool, fast, &[], slow, &[]);

                self.b.switch_to_block(fast);
                let truthy = self.b.ins().icmp_imm(IntCC::NotEqual, value.payload, 0);
                self.b.ins().jump(merge, &[truthy]);

                self.b.switch_to_block(slow);
                let status = self.call_helper(Helper::Truthy, ip, 0, &[value]);
                let truthy = self.decided(ip, status);
                self.b.ins().jump(merge, &[truthy]);

                self.b.switch_to_block(merge);
                self.b.block_params(merge)[0]
            }
            _ => {
                let status = self.call_helper(Helper::Truthy, ip, 0, &[value]);
                self.decided(ip, status)
            }
        }
    }

    /// Branch on `condition` to `then` or `otherwise` (instruction targets).
    fn branch(&mut self, ip: usize, condition: IrValue, then: usize, otherwise: usize) {
        let then = self.target(ip, then);
        let otherwise = self.target(ip, otherwise);
        self.b.ins().brif(condition, then, &[], otherwise, &[]);
    }

    /// Step a range loop whose counter is `counter`: on to `body_target`
    /// with the index stored in `var` (or pushed when `var` is `None`), or
    /// to `done_target` when the range is finished.
    fn range_step(
        &mut self,
        ip: usize,
        counter: u32,
        var: Option<u32>,
        body_target: usize,
        done_target: usize,
    ) -> bool {
        if self.is_cell(counter) || self.is_cell(counter + 1) {
            let exit = self.exit(ip);
            self.b.ins().jump(exit, &[]);
            return false;
        }
        let current = self.read_local(ip, counter);
        let current = self.expect_int(ip, current);
        let end = self.read_local(ip, counter + 1);
        let end = self.expect_int(ip, end);

        let more = self
            .b
            .ins()
            .icmp(IntCC::SignedLessThan, current.payload, end.payload);
        let step = self.b.create_block();
        let done = self.target(ip, done_target);
        self.b.ins().brif(more, step, &[], done, &[]);

        self.b.switch_to_block(step);
        let index = current;
        match var {
            Some(var) => self.write_local(ip, var, index),
            None => self.push(index),
        }
        // `current < end <= i64::MAX`: this cannot overflow.
        let next = self.b.ins().iadd_imm(current.payload, 1);
        let next = self.int(next);
        self.write_vars(self.local_vars(counter as usize), next);
        let body = self.target(ip, body_target);
        self.b.ins().jump(body, &[]);
        false
    }

    // ------------------------------------------------------------------
    // Instructions
    // ------------------------------------------------------------------

    /// Generate instruction `ip`. Returns whether control falls through to
    /// the next instruction in the current block.
    fn instruction(&mut self, ip: usize, op: Opcode) -> bool {
        self.depth = self.an.state(ip).stack.len();
        let next = ip + 1;

        if exits_to_interpreter(op) {
            let exit = self.exit(ip);
            self.b.ins().jump(exit, &[]);
            return false;
        }

        match op {
            Opcode::LoadConst(k) => {
                let value = self.constant(self.code.get_constant(k));
                self.push(value);
            }
            Opcode::LoadConst0 => {
                let value = self.constant(self.code.get_constant(0));
                self.push(value);
            }
            Opcode::LoadConst1 => {
                let value = self.constant(self.code.get_constant(1));
                self.push(value);
            }
            Opcode::True => {
                let value = self.constant(Value::bool(true));
                self.push(value);
            }
            Opcode::False => {
                let value = self.constant(Value::bool(false));
                self.push(value);
            }
            Opcode::Void => {
                let value = self.constant(Value::Void);
                self.push(value);
            }
            Opcode::Load(slot) => {
                let value = self.read_local(ip, slot);
                self.push(value);
            }
            Opcode::LoadLocal0 | Opcode::LoadLocal1 | Opcode::LoadLocal2 | Opcode::LoadLocal3 => {
                let slot = match op {
                    Opcode::LoadLocal0 => 0,
                    Opcode::LoadLocal1 => 1,
                    Opcode::LoadLocal2 => 2,
                    _ => 3,
                };
                let value = self.read_local(ip, slot);
                self.push(value);
            }
            Opcode::StoreAt(slot) | Opcode::Reassign(slot) => {
                let value = self.operand(ip, 0);
                self.write_local(ip, slot, value);
                self.depth -= 1;
            }
            Opcode::Define(slot) => {
                let value = self.operand(ip, 0);
                self.define_local(slot, value);
                self.depth -= 1;
            }
            Opcode::IncrementLocal(slot) | Opcode::DecrementLocal(slot) => {
                let value = self.read_local(ip, slot);
                if !matches!(value.ty, Ty::Int | Ty::Any | Ty::Bottom) {
                    // The interpreter raises the type error.
                    let exit = self.exit(ip);
                    self.b.ins().jump(exit, &[]);
                    return false;
                }
                let value = self.expect_int(ip, value);
                let delta = self.b.ins().iconst(I64, 1);
                let (result, overflow) = if matches!(op, Opcode::IncrementLocal(_)) {
                    self.b.ins().sadd_overflow(value.payload, delta)
                } else {
                    self.b.ins().ssub_overflow(value.payload, delta)
                };
                let exit = self.exit(ip);
                let ok = self.b.create_block();
                self.b.ins().brif(overflow, exit, &[], ok, &[]);
                self.b.switch_to_block(ok);
                let result = self.int(result);
                self.write_local(ip, slot, result);
            }
            Opcode::LoadUpvalue(index) => {
                let value = self.call_helper_out(Helper::LoadUpvalue, ip, index, &[]);
                self.push(value);
            }
            Opcode::StoreUpvalue(index) => {
                let value = self.operand(ip, 0);
                self.call_helper_checked(Helper::StoreUpvalue, ip, index, &[value]);
                self.depth -= 1;
            }
            Opcode::Closure(k) => {
                let value = self.call_helper_out(Helper::Closure, ip, k, &[]);
                self.push(value);
            }
            Opcode::LoadGlobal(index) => self.load_global(ip, index),
            Opcode::LoadGlobal0 => self.load_global(ip, 0),
            Opcode::LoadGlobal1 => self.load_global(ip, 1),
            Opcode::LoadGlobal2 => self.load_global(ip, 2),
            Opcode::LoadGlobal3 => self.load_global(ip, 3),
            Opcode::StoreGlobal(index) | Opcode::ReassignGlobal(index) => {
                self.store_global(ip, index);
            }
            Opcode::Pop => self.depth -= 1,
            Opcode::Dup => {
                let value = self.operand(ip, 0);
                self.push(value);
            }
            Opcode::Jump(target) => {
                let block = self.target(ip, target as usize);
                self.b.ins().jump(block, &[]);
                return false;
            }
            Opcode::JumpIfFalse(target) => {
                let value = self.operand(ip, 0);
                let holds = self.truthy(ip, value);
                self.branch(ip, holds, next, target as usize);
                return false;
            }
            Opcode::ForRangeInit(slot) => {
                let start = self.operand(ip, 1);
                let end = self.operand(ip, 0);
                self.define_local(slot, start);
                self.define_local(slot + 1, end);
                let void = self.constant(Value::Void);
                self.define_local(slot + 2, void);
                self.depth -= 2;
            }
            Opcode::ForRangeNext(exit, counter) => {
                return self.range_step(ip, counter, None, next, exit as usize);
            }
            Opcode::ForRangeStep(exit, counter, var) => {
                return self.range_step(ip, counter, Some(var), next, exit as usize);
            }
            Opcode::ForRangeLoop(body, counter, var) => {
                return self.range_step(ip, counter, Some(var), body as usize, next);
            }
            Opcode::IterNext(exit) => {
                let iter = self.operand(ip, 0);
                let status = self.call_helper(Helper::IterNext, ip, 0, &[iter]);
                let item = self.b.create_block();
                let other = self.b.create_block();
                self.b.ins().brif(status, other, &[], item, &[]);

                self.b.switch_to_block(other);
                let failed = self.b.ins().icmp_imm(IntCC::UnsignedGreaterThan, status, 1);
                let exit_block = self.exit(ip);
                let done = self.target(ip, exit as usize);
                self.b.ins().brif(failed, exit_block, &[], done, &[]);

                self.b.switch_to_block(item);
                let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
                let value = V {
                    tag: self.b.ins().load(I64, TRUSTED, out, 0),
                    payload: self.b.ins().load(I64, TRUSTED, out, 8),
                    ty: Ty::Any,
                };
                self.push(value);
                let body = self.target(ip, next);
                self.b.ins().jump(body, &[]);
                return false;
            }
            Opcode::Return => {
                let value = self.operand(ip, 0);
                self.return_value(value);
                return false;
            }
            Opcode::ReturnLocal(slot) => {
                let value = self.read_local(ip, slot);
                self.return_value(value);
                return false;
            }
            Opcode::Add
            | Opcode::Subtract
            | Opcode::Multiply
            | Opcode::Divide
            | Opcode::Modulo
            | Opcode::Power
            | Opcode::Equal
            | Opcode::NotEqual
            | Opcode::Less
            | Opcode::LessEqual
            | Opcode::Greater
            | Opcode::GreaterEqual
            | Opcode::Index => {
                let a = self.operand(ip, 1);
                let b = self.operand(ip, 0);
                let op = BinaryOp::of(op).expect("binary opcode");
                let result = self.binary(ip, op, a, b);
                self.depth -= 2;
                self.push(result);
            }
            Opcode::Negate => {
                let a = self.operand(ip, 0);
                let result = match a.ty {
                    Ty::Int => {
                        let min = self.b.ins().icmp_imm(IntCC::NotEqual, a.payload, i64::MIN);
                        self.exit_unless(ip, min);
                        let negated = self.b.ins().ineg(a.payload);
                        self.int(negated)
                    }
                    Ty::Float => {
                        let flipped = self.b.ins().bxor_imm(a.payload, i64::MIN);
                        V {
                            payload: flipped,
                            ..a
                        }
                    }
                    _ => self.call_helper_out(Helper::Negate, ip, 0, &[a]),
                };
                self.depth -= 1;
                self.push(result);
            }
            Opcode::Not => {
                let a = self.operand(ip, 0);
                let truthy = self.truthy(ip, a);
                let negated = self.b.ins().bxor_imm(truthy, 1);
                let result = self.boolean(negated);
                self.depth -= 1;
                self.push(result);
            }
            Opcode::And | Opcode::Or => {
                let a = self.operand(ip, 1);
                let b = self.operand(ip, 0);
                // Native code tests both operands; testing one cannot fail
                // in a way that the interpreter would not see too.
                let x = self.truthy(ip, a);
                let y = self.truthy(ip, b);
                let both = if op == Opcode::And {
                    self.b.ins().band(x, y)
                } else {
                    self.b.ins().bor(x, y)
                };
                let result = self.boolean(both);
                self.depth -= 2;
                self.push(result);
            }
            Opcode::GetMethod => {
                let object = self.operand(ip, 1);
                let member = self.operand(ip, 0);
                let value = self.call_helper_out(Helper::GetMember, ip, 0, &[object, member]);
                self.depth -= 2;
                self.push(value);
            }
            Opcode::StoreIndex => {
                let object = self.operand(ip, 2);
                let index = self.operand(ip, 1);
                let value = self.operand(ip, 0);
                self.call_helper_checked(Helper::StoreIndex, ip, 0, &[object, index, value]);
                self.depth -= 3;
            }
            Opcode::Print | Opcode::Println => {
                let value = self.operand(ip, 0);
                let newline = u32::from(op == Opcode::Println);
                self.call_helper_checked(Helper::Print, ip, newline, &[value]);
                self.depth -= 1;
            }
            Opcode::List(count) => self.build(ip, Helper::List, count, count as usize),
            Opcode::Tuple(count) => self.build(ip, Helper::Tuple, count, count as usize),
            Opcode::Dict(count) => self.build(ip, Helper::Dict, count, 2 * count as usize),
            Opcode::Range => {
                let start = self.operand(ip, 0);
                let end = self.operand(ip, 1);
                let range = self.call_helper_out(Helper::Range, ip, 0, &[end, start]);
                self.depth -= 2;
                self.push(range);
            }
            Opcode::GetIter => {
                let value = self.operand(ip, 0);
                let iter = self.call_helper_out(Helper::GetIter, ip, 0, &[value]);
                self.depth -= 1;
                self.push(iter);
            }
            Opcode::Str => {
                let value = self.operand(ip, 0);
                let string = self.call_helper_out(Helper::ToStr, ip, 0, &[value]);
                self.depth -= 1;
                self.push(string);
            }
            Opcode::BinaryLL(op, a, b) => {
                let a = self.read_local(ip, a);
                let b = self.read_local(ip, b);
                let result = self.binary(ip, op, a, b);
                self.push(result);
            }
            Opcode::BinaryLK(op, a, k) => {
                let a = self.read_local(ip, a);
                let b = self.constant(self.code.get_constant(k));
                let result = self.binary(ip, op, a, b);
                self.push(result);
            }
            Opcode::BinaryLLTo(op, a, b, dst) => {
                let a = self.read_local(ip, a);
                let b = self.read_local(ip, b);
                let result = self.binary(ip, op, a, b);
                self.write_local(ip, dst, result);
            }
            Opcode::BinaryLKTo(op, a, k, dst) => {
                let a = self.read_local(ip, a);
                let b = self.constant(self.code.get_constant(k));
                let result = self.binary(ip, op, a, b);
                self.write_local(ip, dst, result);
            }
            Opcode::BinarySL(op, b) => {
                let a = self.operand(ip, 0);
                let b = self.read_local(ip, b);
                let result = self.binary(ip, op, a, b);
                self.depth -= 1;
                self.push(result);
            }
            Opcode::BinarySK(op, k) => {
                let a = self.operand(ip, 0);
                let b = self.constant(self.code.get_constant(k));
                let result = self.binary(ip, op, a, b);
                self.depth -= 1;
                self.push(result);
            }
            Opcode::JumpUnlessLL(op, a, b, target) => {
                let a = self.read_local(ip, a);
                let b = self.read_local(ip, b);
                let holds = self.condition(ip, op, a, b);
                self.branch(ip, holds, next, target as usize);
                return false;
            }
            Opcode::JumpUnlessLK(op, a, k, target) => {
                let a = self.read_local(ip, a);
                let b = self.constant(self.code.get_constant(k));
                let holds = self.condition(ip, op, a, b);
                self.branch(ip, holds, next, target as usize);
                return false;
            }
            Opcode::JumpUnless(op, target) => {
                let a = self.operand(ip, 1);
                let b = self.operand(ip, 0);
                let holds = self.condition(ip, op, a, b);
                self.branch(ip, holds, next, target as usize);
                return false;
            }
            Opcode::JumpIfLL(op, a, b, body) => {
                let a = self.read_local(ip, a);
                let b = self.read_local(ip, b);
                let holds = self.condition(ip, op, a, b);
                self.branch(ip, holds, body as usize, next);
                return false;
            }
            Opcode::JumpIfLK(op, a, k, body) => {
                let a = self.read_local(ip, a);
                let b = self.constant(self.code.get_constant(k));
                let holds = self.condition(ip, op, a, b);
                self.branch(ip, holds, body as usize, next);
                return false;
            }
            Opcode::Move(dst, src) => {
                let value = self.read_local(ip, src);
                self.write_local(ip, dst, value);
            }
            Opcode::Call(argc) => {
                let callee = self.operand(ip, 0);
                self.call(ip, callee, argc, 1);
            }
            Opcode::CallGlobal(index, argc) => {
                self.flush(ip, self.depth);
                let callee = self.global_value(ip, index);
                self.call(ip, callee, argc, 0);
            }
            Opcode::CallMethod(name, argc) => self.call_method(ip, name, argc),
            Opcode::TailCall(argc) => {
                self.tail_call(ip, argc);
                return false;
            }
            // Handled by `exits_to_interpreter`.
            Opcode::Await
            | Opcode::Throw
            | Opcode::Import
            | Opcode::PushExceptionHandler(_)
            | Opcode::PopExceptionHandler => unreachable!("exits to the interpreter"),
        }
        true
    }

    /// Call `callee` with the `argc` operands below the top `above`
    /// operands as arguments (the callee itself is the top operand of
    /// `Call`). A compiled function the call site's cache holds is called
    /// directly; anything else goes through the runtime.
    fn call(&mut self, ip: usize, callee: V, argc: u32, above: usize) {
        let depth = self.an.state(ip).stack.len();
        let argc_slots = argc as usize;
        // The callee's frame starts at its arguments, and whatever the
        // callee does may need the caller's state: put it all on the stack.
        // (`CallGlobal` has done so before loading its callee.)
        if above > 0 {
            self.flush(ip, depth);
        }
        let args_offset = (depth - above - argc_slots) as i64;
        let cache = self.b.ins().iconst(I64, self.caches[ip]);

        let try_direct = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        self.b.append_block_param(merge, I64);

        // Is it the function the cache holds?
        let key = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KEY);
        let is_function =
            self.b
                .ins()
                .icmp_imm(IntCC::Equal, callee.tag, Value::TAG_FUNCTION as i64);
        let same = self.b.ins().icmp(IntCC::Equal, callee.payload, key);
        let hit = self.b.ins().band(is_function, same);
        self.b.ins().brif(hit, try_direct, &[], slow, &[]);

        self.b.switch_to_block(try_direct);
        self.direct_call(ip, cache, args_offset, args_offset, slow, merge);

        // Through the runtime, with the arguments on top of the stack.
        self.b.switch_to_block(slow);
        let len = self.b.ins().iadd_imm(self.base, (depth - above) as i64);
        self.b
            .ins()
            .store(TRUSTED, len, self.ctx, offset::EXIT_BASE);
        let callee_slot = self.b.ins().stack_addr(I64, self.scratch[0], 0);
        self.b.ins().store(TRUSTED, callee.tag, callee_slot, 0);
        self.b.ins().store(TRUSTED, callee.payload, callee_slot, 8);
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
        let status = self.call_helper_with(Helper::Call, ip, argc, [callee_slot, cache, out]);
        self.finish_runtime_call(status, out, merge);

        self.b.switch_to_block(merge);
        let result = V {
            tag: self.b.block_params(merge)[0],
            payload: self.b.block_params(merge)[1],
            ty: Ty::Any,
        };
        self.depth = depth - above - argc_slots;
        self.push(result);
    }

    /// A collection of the top `slots` operands, built by `helper`.
    fn build(&mut self, ip: usize, helper: Helper, immediate: u32, slots: usize) {
        let state = self.an.state(ip).clone();
        let first = self.depth - slots;
        let operands = self.operands();
        for index in first..self.depth {
            let value = self.read_vars(self.operand_vars(index), state.stack[index]);
            self.store_value(operands, index, value);
        }
        let items = self
            .b
            .ins()
            .iadd_imm(operands, first as i64 * i64::from(VALUE_SIZE));
        let unused = self.b.ins().stack_addr(I64, self.scratch[1], 0);
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
        let status = self.call_helper_with(helper, ip, immediate, [items, unused, out]);
        self.exit_unless_zero(ip, status);
        let value = V {
            tag: self.b.ins().load(I64, TRUSTED, out, 0),
            payload: self.b.ins().load(I64, TRUSTED, out, 8),
            ty: Ty::Any,
        };
        self.depth = first;
        self.push(value);
    }

    /// `return callee(args)`. A call of the running function itself reuses
    /// the frame: the arguments become its locals and the code starts over,
    /// a loop. Any other callee goes through the interpreter.
    fn tail_call(&mut self, ip: usize, argc: u32) {
        let argc = argc as usize;
        let exit = self.exit(ip);
        if argc != self.arity || needs_frame(self.code.opcodes(), self.an) {
            self.b.ins().jump(exit, &[]);
            return;
        }
        let callee = self.operand(ip, 0);
        let args: Vec<V> = (0..argc)
            .map(|index| self.operand(ip, argc - index))
            .collect();
        let cache = self.b.ins().iconst(I64, self.caches[ip]);
        let check = self.b.create_block();
        let fast = self.b.create_block();

        // The cache holds the function once the runtime has seen it is this
        // one; module-bound code always goes through the interpreter.
        let key = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KEY);
        let is_function =
            self.b
                .ins()
                .icmp_imm(IntCC::Equal, callee.tag, Value::TAG_FUNCTION as i64);
        let same = self.b.ins().icmp(IntCC::Equal, callee.payload, key);
        let unbound = self.b.ins().icmp_imm(IntCC::Equal, self.module_bound, 0);
        let hit = self.b.ins().band(is_function, same);
        let hit = self.b.ins().band(hit, unbound);
        self.b.ins().brif(hit, fast, &[], check, &[]);

        self.b.switch_to_block(check);
        let callee_slot = self.b.ins().stack_addr(I64, self.scratch[0], 0);
        self.b.ins().store(TRUSTED, callee.tag, callee_slot, 0);
        self.b.ins().store(TRUSTED, callee.payload, callee_slot, 8);
        let code = self.b.ins().iconst(I64, self.code.identity as i64);
        let status = self.call_helper_with(
            Helper::TailSelf,
            ip,
            argc as u32,
            [callee_slot, cache, code],
        );
        let reusable = self.b.ins().icmp_imm(IntCC::Equal, status, 0);
        let reusable = self.b.ins().band(reusable, unbound);
        self.b.ins().brif(reusable, fast, &[], exit, &[]);

        // The arguments must have the types the code starts with.
        self.b.switch_to_block(fast);
        let start = self.an.state(0).clone();
        let mut ok: Option<IrValue> = None;
        for (slot, arg) in args.iter().enumerate() {
            let Some(expected) = start.locals[slot].tag() else {
                continue;
            };
            if arg.ty.tag() == Some(expected) {
                continue;
            }
            let matches = self
                .b
                .ins()
                .icmp_imm(IntCC::Equal, arg.tag, expected as i64);
            ok = Some(match ok {
                Some(previous) => self.b.ins().band(previous, matches),
                None => matches,
            });
        }
        let restart = self.b.create_block();
        match ok {
            Some(ok) => {
                self.b.ins().brif(ok, restart, &[], exit, &[]);
            }
            None => {
                self.b.ins().jump(restart, &[]);
            }
        }
        self.b.switch_to_block(restart);
        for slot in 0..self.frame_size {
            let value = match args.get(slot) {
                Some(&arg) => arg,
                None => self.constant(Value::Void),
            };
            self.write_vars(self.local_vars(slot), value);
        }
        let header = self.target(ip, 0);
        self.b.ins().jump(header, &[]);
    }

    /// From the current block, which has found that the call site's cache
    /// `cache` holds the callee, call its native code directly with the
    /// frame at `args_offset` operands from the base (its stack pointer, where
    /// the stack returns to, at `stack_pointer_offset`). On return go to
    /// `merge` with the result; go to `slow` to call through the runtime
    /// instead.
    fn direct_call(
        &mut self,
        ip: usize,
        cache: IrValue,
        args_offset: i64,
        stack_pointer_offset: i64,
        slow: Block,
        merge: Block,
    ) {
        let args_start = self.b.ins().iadd_imm(self.base, args_offset);
        let stack_pointer = self.b.ins().iadd_imm(self.base, stack_pointer_offset);
        self.direct_call_at(ip, cache, args_start, stack_pointer, slow, merge);
    }

    /// [`Self::direct_call`] with the frame's stack indices.
    fn direct_call_at(
        &mut self,
        ip: usize,
        cache: IrValue,
        args_start: IrValue,
        stack_pointer: IrValue,
        slow: Block,
        merge: Block,
    ) {
        let direct = self.b.create_block();
        let returned = self.b.create_block();
        let pop_frame = self.b.create_block();
        let got_result = self.b.create_block();
        let not_returned = self.b.create_block();
        let retry_slowly = self.b.create_block();
        let propagate = self.b.create_block();

        // Is there room for another native frame, and for its slots?
        let pending_len = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::PENDING_LEN);
        let pending_capacity = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::PENDING_CAPACITY);
        let room = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThan, pending_len, pending_capacity);
        let needed = self
            .b
            .ins()
            .load(I64, TRUSTED, cache, offset::CACHE_STACK_NEEDED);
        let capacity = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::STACK_CAPACITY);
        let top = self.b.ins().iadd(args_start, needed);
        let fits = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, top, capacity);
        let can = self.b.ins().band(room, fits);
        self.b.ins().brif(can, direct, &[], slow, &[]);

        // Record the frame, and call the callee's direct entry.
        self.b.switch_to_block(direct);
        let pending = self.b.ins().load(I64, TRUSTED, self.ctx, offset::PENDING);
        let record_offset = self
            .b
            .ins()
            .imul_imm(pending_len, i64::from(offset::PENDING_SIZE));
        let record = self.b.ins().iadd(pending, record_offset);
        let function = self
            .b
            .ins()
            .load(I64, TRUSTED, cache, offset::CACHE_FUNCTION);
        self.b
            .ins()
            .store(TRUSTED, function, record, offset::PENDING_FUNCTION);
        let return_ip = self.b.ins().iconst(I64, ip as i64 + 1);
        self.b
            .ins()
            .store(TRUSTED, return_ip, record, offset::PENDING_RETURN_IP);
        self.b
            .ins()
            .store(TRUSTED, args_start, record, offset::PENDING_FRAME_POINTER);
        self.b.ins().store(
            TRUSTED,
            stack_pointer,
            record,
            offset::PENDING_STACK_POINTER,
        );
        let pushed = self.b.ins().iadd_imm(pending_len, 1);
        self.b
            .ins()
            .store(TRUSTED, pushed, self.ctx, offset::PENDING_LEN);
        let entry = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_ENTRY);
        let frame_size = self
            .b
            .ins()
            .load(I64, TRUSTED, cache, offset::CACHE_FRAME_SIZE);
        let callee_base = self.b.ins().iadd(args_start, frame_size);
        let zero = self.b.ins().iconst(I32, 0);
        let call = self.b.ins().call_indirect(
            self.native_sig,
            entry,
            &[self.ctx, args_start, callee_base, zero, zero],
        );
        let status = self.b.inst_results(call)[0];
        self.reload_addresses();
        let is_return = self
            .b
            .ins()
            .icmp_imm(IntCC::Equal, status, Status::Return as i64);
        self.b
            .ins()
            .brif(is_return, returned, &[], not_returned, &[]);

        // Returned: drop the record, and the frame made for it if any.
        self.b.switch_to_block(returned);
        self.b
            .ins()
            .store(TRUSTED, pending_len, self.ctx, offset::PENDING_LEN);
        let materialized = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::MATERIALIZED);
        let was_materialized =
            self.b
                .ins()
                .icmp(IntCC::UnsignedLessThan, pending_len, materialized);
        self.b
            .ins()
            .brif(was_materialized, pop_frame, &[], got_result, &[]);
        self.b.switch_to_block(pop_frame);
        self.call_helper(Helper::PopFrame, ip, 0, &[]);
        self.b.ins().jump(got_result, &[]);
        self.b.switch_to_block(got_result);
        let tag = self.b.ins().load(I64, TRUSTED, self.ctx, offset::RESULT);
        let payload = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::RESULT + 8);
        self.b.ins().jump(merge, &[tag, payload]);

        // The callee's arguments did not have the types it was compiled
        // for (nothing ran): call it through the runtime. Anything else
        // stops every native frame.
        self.b.switch_to_block(not_returned);
        let guard_failed = self
            .b
            .ins()
            .icmp_imm(IntCC::Equal, status, Status::GuardFailed as i64);
        self.b
            .ins()
            .brif(guard_failed, retry_slowly, &[], propagate, &[]);
        self.b.switch_to_block(retry_slowly);
        self.b
            .ins()
            .store(TRUSTED, pending_len, self.ctx, offset::PENDING_LEN);
        self.b.ins().jump(slow, &[]);
        self.b.switch_to_block(propagate);
        let exited = self
            .b
            .ins()
            .icmp_imm(IntCC::Equal, status, Status::Exit as i64);
        let unwind = self.b.ins().iconst(I32, Status::Unwind as i64);
        let outward = self.b.ins().select(exited, unwind, status);
        self.b.ins().return_(&[outward]);
    }

    /// `object.name(args)`. A method of a struct whose definition the call
    /// site's cache holds is called directly when compiled; anything else
    /// goes through the runtime, which fills the cache.
    fn call_method(&mut self, ip: usize, name: u32, argc: u32) {
        let depth = self.an.state(ip).stack.len();
        let argc_slots = argc as usize;
        self.flush(ip, depth);
        let receiver = self.operand(ip, argc_slots);
        let cache = self.b.ins().iconst(I64, self.caches[ip]);
        let name = self.constant(self.code.get_constant(name));
        let name_slot = self.b.ins().stack_addr(I64, self.scratch[0], 0);
        self.b.ins().store(TRUSTED, name.tag, name_slot, 0);
        self.b.ins().store(TRUSTED, name.payload, name_slot, 8);
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);

        let static_call = self.b.create_block();
        let not_static = self.b.create_block();
        let instance_call = self.b.create_block();
        let compare = self.b.create_block();
        self.b.append_block_param(compare, I64);
        self.b.append_block_param(compare, I64);
        let try_direct = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        self.b.append_block_param(merge, I64);

        // The receiver's struct definition decides the method.
        let is_def =
            self.b
                .ins()
                .icmp_imm(IntCC::Equal, receiver.tag, Value::TAG_STRUCT_DEF as i64);
        self.b.ins().brif(is_def, static_call, &[], not_static, &[]);
        self.b.switch_to_block(static_call);
        let kind = self.b.ins().iconst(I64, CallKind::Static as i64);
        self.b.ins().jump(compare, &[receiver.payload, kind]);

        self.b.switch_to_block(not_static);
        let is_instance =
            self.b
                .ins()
                .icmp_imm(IntCC::Equal, receiver.tag, Value::TAG_STRUCT_INST as i64);
        let builtin = self.b.create_block();
        self.b
            .ins()
            .brif(is_instance, instance_call, &[], builtin, &[]);

        // A list's or string's method runs no program code: no frames.
        self.b.switch_to_block(builtin);
        let operands = self.operands();
        let object = self.b.ins().iadd_imm(
            operands,
            (depth - argc_slots - 1) as i64 * i64::from(VALUE_SIZE),
        );
        let status = self.call_helper_with(Helper::CallBuiltin, ip, argc, [name_slot, object, out]);
        let done = self.b.create_block();
        let not_done = self.b.create_block();
        self.b.ins().brif(status, not_done, &[], done, &[]);
        self.b.switch_to_block(done);
        let tag = self.b.ins().load(I64, TRUSTED, out, 0);
        let payload = self.b.ins().load(I64, TRUSTED, out, 8);
        self.b.ins().jump(merge, &[tag, payload]);
        self.b.switch_to_block(not_done);
        let other = self.b.ins().icmp_imm(IntCC::Equal, status, 1);
        let exit = self.exit(ip);
        self.b.ins().brif(other, slow, &[], exit, &[]);

        self.b.switch_to_block(instance_call);
        // (Scratch slot 0 holds the name.)
        let receiver_slot = self.b.ins().stack_addr(I64, self.scratch[1], 0);
        self.b.ins().store(TRUSTED, receiver.tag, receiver_slot, 0);
        self.b
            .ins()
            .store(TRUSTED, receiver.payload, receiver_slot, 8);
        let def = self.call_helper_with(
            Helper::StructDefOf,
            ip,
            0,
            [receiver_slot, receiver_slot, out],
        );
        let found = self.b.create_block();
        self.b.ins().brif(def, slow, &[], found, &[]);
        self.b.switch_to_block(found);
        let def = self.b.ins().load(I64, TRUSTED, out, 8);
        let kind = self.b.ins().iconst(I64, CallKind::Instance as i64);
        self.b.ins().jump(compare, &[def, kind]);

        // Is it the method the cache holds?
        self.b.switch_to_block(compare);
        let (def, kind) = (
            self.b.block_params(compare)[0],
            self.b.block_params(compare)[1],
        );
        let key = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KEY);
        let cached_kind = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KIND);
        let same_def = self.b.ins().icmp(IntCC::Equal, def, key);
        let same_kind = self.b.ins().icmp(IntCC::Equal, kind, cached_kind);
        let hit = self.b.ins().band(same_def, same_kind);
        self.b.ins().brif(hit, try_direct, &[], slow, &[]);

        // An instance method's frame starts at the instance, its `self`; a
        // static one's at the arguments. The definition or instance goes
        // when it returns.
        self.b.switch_to_block(try_direct);
        let object_offset = (depth - argc_slots - 1) as i64;
        let is_instance = self
            .b
            .ins()
            .icmp_imm(IntCC::Equal, kind, CallKind::Instance as i64);
        let args = self.b.ins().iadd_imm(self.base, object_offset + 1);
        let object = self.b.ins().iadd_imm(self.base, object_offset);
        let args_start = self.b.ins().select(is_instance, object, args);
        self.direct_call_at(ip, cache, args_start, object, slow, merge);

        // Through the runtime.
        self.b.switch_to_block(slow);
        let len = self.b.ins().iadd_imm(self.base, depth as i64);
        self.b
            .ins()
            .store(TRUSTED, len, self.ctx, offset::EXIT_BASE);
        let status = self.call_helper_with(Helper::CallMethod, ip, argc, [name_slot, cache, out]);
        self.finish_runtime_call(status, out, merge);

        self.b.switch_to_block(merge);
        let result = V {
            tag: self.b.block_params(merge)[0],
            payload: self.b.block_params(merge)[1],
            ty: Ty::Any,
        };
        self.depth = depth - argc_slots - 1;
        self.push(result);
    }

    /// After a call through the runtime: on success go to `merge` with the
    /// result, else return the status it gave.
    fn finish_runtime_call(&mut self, status: IrValue, out: IrValue, merge: Block) {
        let done = self.b.create_block();
        let stop = self.b.create_block();
        self.b.ins().brif(status, stop, &[], done, &[]);
        self.b.switch_to_block(stop);
        self.b.ins().return_(&[status]);
        self.b.switch_to_block(done);
        let tag = self.b.ins().load(I64, TRUSTED, out, 0);
        let payload = self.b.ins().load(I64, TRUSTED, out, 8);
        self.b.ins().jump(merge, &[tag, payload]);
    }

    fn return_value(&mut self, value: V) {
        self.b
            .ins()
            .store(TRUSTED, value.tag, self.ctx, offset::RESULT);
        self.b
            .ins()
            .store(TRUSTED, value.payload, self.ctx, offset::RESULT + 8);
        let status = self.b.ins().iconst(I32, Status::Return as i64);
        self.b.ins().return_(&[status]);
    }

    /// Whether global `index` can be accessed in place: the frame is not
    /// module-bound and the global exists (`i8`).
    fn global_in_place(&mut self, index: u32) -> IrValue {
        let len = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::GLOBALS_LEN);
        let in_bounds = self
            .b
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, len, i64::from(index));
        let own = self.b.ins().icmp_imm(IntCC::Equal, self.module_bound, 0);
        self.b.ins().band(in_bounds, own)
    }

    fn load_global(&mut self, ip: usize, index: u32) {
        let value = self.global_value(ip, index);
        self.push(value);
    }

    fn global_value(&mut self, ip: usize, index: u32) -> V {
        let in_bounds = self.global_in_place(index);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        self.b.append_block_param(merge, I64);
        self.b.ins().brif(in_bounds, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let globals = self.b.ins().load(I64, TRUSTED, self.ctx, offset::GLOBALS);
        let offset = index as i32 * VALUE_SIZE;
        let tag = self.b.ins().load(I64, TRUSTED, globals, offset);
        let payload = self.b.ins().load(I64, TRUSTED, globals, offset + 8);
        self.b.ins().jump(merge, &[tag, payload]);

        self.b.switch_to_block(slow);
        let value = self.call_helper_out(Helper::LoadGlobal, ip, index, &[]);
        self.b.ins().jump(merge, &[value.tag, value.payload]);

        self.b.switch_to_block(merge);
        V {
            tag: self.b.block_params(merge)[0],
            payload: self.b.block_params(merge)[1],
            ty: Ty::Any,
        }
    }

    fn store_global(&mut self, ip: usize, index: u32) {
        let value = self.operand(ip, 0);
        let in_bounds = self.global_in_place(index);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(in_bounds, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let globals = self.b.ins().load(I64, TRUSTED, self.ctx, offset::GLOBALS);
        self.store_value(globals, index as usize, value);
        self.b.ins().jump(merge, &[]);

        self.b.switch_to_block(slow);
        self.call_helper_checked(Helper::StoreGlobal, ip, index, &[value]);
        self.b.ins().jump(merge, &[]);

        self.b.switch_to_block(merge);
        self.depth -= 1;
    }
}

fn int_cc(op: BinaryOp) -> IntCC {
    match op {
        BinaryOp::Less => IntCC::SignedLessThan,
        BinaryOp::LessEqual => IntCC::SignedLessThanOrEqual,
        BinaryOp::Greater => IntCC::SignedGreaterThan,
        BinaryOp::GreaterEqual => IntCC::SignedGreaterThanOrEqual,
        BinaryOp::Equal => IntCC::Equal,
        BinaryOp::NotEqual => IntCC::NotEqual,
        _ => unreachable!("{op:?} is not a comparison"),
    }
}

/// The float condition for an ordering comparison. Equality is left to the
/// runtime, which compares floats like `FloatOrd`.
fn float_cc(op: BinaryOp) -> Option<FloatCC> {
    Some(match op {
        BinaryOp::Less => FloatCC::LessThan,
        BinaryOp::LessEqual => FloatCC::LessThanOrEqual,
        BinaryOp::Greater => FloatCC::GreaterThan,
        BinaryOp::GreaterEqual => FloatCC::GreaterThanOrEqual,
        _ => return None,
    })
}

/// The address of each call site's cache, by instruction (0 elsewhere).
fn cache_addresses(code: &CodeImage, first: i64) -> Vec<i64> {
    let size = std::mem::size_of::<CallCache>() as i64;
    let mut next = 0;
    code.opcodes()
        .iter()
        .map(|&op| {
            if !is_call_site(op) {
                return 0;
            }
            next += 1;
            first + (next - 1) * size
        })
        .collect()
}
