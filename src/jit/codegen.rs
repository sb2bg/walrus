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
    self, AbiParam, AliasRegion, AliasRegionData, Block, BlockArg, InstBuilder, JumpTableData,
    MemFlagsData, SigRef, StackSlotData, StackSlotKind, Value as IrValue,
};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::Module;

use super::analysis::{
    Analysis, CodeView, Successors, Than, Ty, binary_result, exits_to_interpreter, successors,
};
use super::inline::{InlinePlan, Inlinee};
use super::native::{
    CallCache, CallKind, FieldCache, Helper, HelperFn, NativeFn, Status, binary_op_code, offset,
    operator_immediate, pending_return,
};
use crate::arena::{self, ArenaKey, layout::VecLayout};
use crate::arenas::StringKey;
use crate::gc::policy_offset;
use crate::structs::{self, StructInstance};
use crate::value::Value;
use crate::vm::instruction_set::InstructionSet;
use crate::vm::opcode::{BinaryOp, Opcode};

/// Functions larger than this stay interpreted.
const MAX_CODE_LEN: usize = 20_000;
/// Code with more locals and operands than this stays interpreted.
const MAX_SLOTS: usize = 2_000;

/// Where the caches that a code unit's native code embeds live.
#[derive(Clone, Copy)]
pub struct CacheAddresses {
    /// Its [`call_sites`] call caches.
    pub calls: usize,
    /// Its field caches: one per instruction of the code, then of each
    /// function to inline, in order.
    pub fields: usize,
    /// A `Cell<u32>` the code counts its wrong guesses about types in (see
    /// `analysis::speculated`).
    pub misspeculations: usize,
}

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
    /// `caches` where its caches are.
    pub fn compile(
        &mut self,
        code: &CodeImage,
        analysis: &Analysis,
        helpers: fn(Helper) -> HelperFn,
        arity: usize,
        caches: CacheAddresses,
        inline: Vec<Inlinee>,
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

        // The field caches of inlined code follow the code unit's, in order.
        let mut cache_offset = code.len();
        let plans: Vec<InlinePlan> = inline
            .into_iter()
            .filter_map(|inlinee| {
                let offset = cache_offset;
                cache_offset += inlinee.code.len();
                let mut plan = InlinePlan::new(inlinee, analysis, code.opcodes())?;
                plan.field_caches = offset;
                Some(plan)
            })
            .collect();
        let max_depth = plans
            .iter()
            .map(InlinePlan::stack_needed)
            .fold(analysis.max_depth, usize::max)
            // An operator method's two arguments go above the operands.
            + 2;

        let resume_points = {
            let builder = FunctionBuilder::new(&mut self.ctx.func, &mut self.builder_ctx);
            let frontend = self.module.isa().frontend_config();
            Gen::new(
                builder, frontend, code, analysis, helpers, arity, caches, &plans,
            )
            .run()
        };

        let id = self
            .module
            .declare_anonymous_function(&self.ctx.func.signature)
            .map_err(|e| e.to_string())?;
        let dump = dump_requested();
        self.ctx.set_disasm(dump);
        let defined = self.module.define_function(id, &mut self.ctx);
        if dump
            && defined.is_ok()
            && let Some(vcode) = self.ctx.compiled_code().and_then(|c| c.vcode.as_ref())
        {
            eprintln!("; native code for {:#x}\n{vcode}", code.identity);
        }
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
            max_depth,
            inlined: plans.len(),
        })
    }
}

/// Where native code looks for a field its cache has no slot for: the slot
/// of the field named `name` (a `StringKey`'s encoding) in `shape`, which
/// `cache` then remembers; -1 if the shape has no such field.
extern "C" fn find_field(shape: *const structs::Shape, name: u64, cache: *mut FieldCache) -> i64 {
    // SAFETY: native code passes the shape of a live instance (shapes are
    // never freed) and the access's own field cache, which nothing else is
    // using while native code runs.
    let (shape, cache) = unsafe { (&*shape, &mut *cache) };
    let Some(slot) =
        std::num::NonZeroU64::new(name).and_then(|bits| shape.slot(StringKey::from_bits(bits)))
    else {
        return -1;
    };
    cache.shape = shape as *const structs::Shape as usize;
    cache.name = name;
    cache.slot = slot as u64;
    slot as i64
}

/// Whether `WALRUS_JIT_DUMP` asks for the machine code of every compiled
/// code unit on stderr, for working on the compiler.
fn dump_requested() -> bool {
    static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DUMP.get_or_init(|| std::env::var_os("WALRUS_JIT_DUMP").is_some())
}

/// What compiling a code unit produced.
pub struct Compiled {
    pub entry: NativeFn,
    /// Each resume point, with its operand stack depth.
    pub resume_points: Vec<(usize, usize)>,
    /// The most stack slots the code uses above its operand base: its
    /// operands, or the frames of inlined functions that fall back.
    pub max_depth: usize,
    /// How many call sites have their callee inlined.
    pub inlined: usize,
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
    methods: KnownMethods,
    /// See `CodeView::results`.
    results: Box<[Ty]>,
}

/// The interned names of the built-in methods native code does in place.
/// (The compiler thread cannot read the strings a name key stands for.)
#[derive(Debug, Clone, Copy, Default)]
pub struct KnownMethods {
    pub len: Option<StringKey>,
    pub push: Option<StringKey>,
    pub pop: Option<StringKey>,
    pub is_empty: Option<StringKey>,
}

/// The stack of a function called directly: where its frame starts, where
/// the stack ends when it returns, and the local its result goes to, if
/// not on the stack.
#[derive(Clone, Copy)]
struct CalleeFrame {
    args_start: IrValue,
    stack_pointer: IrValue,
    result_slot: Option<u32>,
}

/// A built-in method native code does in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListMethod {
    /// `list.len()` or `tuple.len()`.
    Len,
    /// `list.push(value)`.
    Push,
    /// `list.pop()`.
    Pop,
    /// `list.is_empty()`.
    IsEmpty,
}

impl KnownMethods {
    fn find(&self, name: Value, argc: u32) -> Option<ListMethod> {
        let Value::String(name) = name else {
            return None;
        };
        let name = Some(name);
        match argc {
            0 if self.len == name => Some(ListMethod::Len),
            0 if self.pop == name => Some(ListMethod::Pop),
            0 if self.is_empty == name => Some(ListMethod::IsEmpty),
            1 if self.push == name => Some(ListMethod::Push),
            _ => None,
        }
    }
}

impl CodeImage {
    /// A copy of `code`, and with `speculate` the types the interpreter saw
    /// its reads produce, for native code to assume.
    pub fn new(code: &InstructionSet, methods: KnownMethods, speculate: bool) -> Self {
        Self {
            opcodes: code.opcodes().into(),
            constants: code.constants.as_slice().into(),
            frame_size: code.frame_size(),
            identity: std::ptr::from_ref(code) as usize,
            methods,
            results: if speculate {
                code.jit.result_types().into()
            } else {
                Box::new([])
            },
        }
    }

    pub(super) fn opcodes(&self) -> &[Opcode] {
        &self.opcodes
    }

    fn get_constant(&self, index: u32) -> Value {
        self.constants[index as usize]
    }

    pub(super) fn frame_size(&self) -> usize {
        self.frame_size
    }

    pub(crate) fn len(&self) -> usize {
        self.opcodes.len()
    }

    pub(crate) fn view(&self) -> CodeView<'_> {
        CodeView {
            ops: &self.opcodes,
            constants: &self.constants,
            frame_size: self.frame_size,
            results: &self.results,
        }
    }
}

/// How many call caches code with `opcodes` uses: one per call site.
pub fn call_sites(opcodes: &[Opcode]) -> usize {
    opcodes.iter().map(|&op| caches_at(op)).sum()
}

/// How many call caches instruction `op` has: one per call, and two for a
/// tail call, which can restart the running function or call another (see
/// `tail_call`).
fn caches_at(op: Opcode) -> usize {
    match op {
        Opcode::Call(_) | Opcode::CallGlobal(..) | Opcode::CallMethod(..) => 1,
        Opcode::TailCall(_) => 2,
        _ if operator_site(op).is_some() => 1,
        _ => 0,
    }
}

/// For an arithmetic instruction, which a struct's operator method can
/// carry out: how many of its operands are on the stack, and the local its
/// result goes to, if not on the stack.
fn operator_site(op: Opcode) -> Option<(usize, Option<u32>)> {
    let overloadable = |op: BinaryOp| op.method_name().is_some();
    match op {
        Opcode::Add | Opcode::Subtract | Opcode::Multiply | Opcode::Divide | Opcode::Modulo => {
            Some((2, None))
        }
        Opcode::BinarySL(op, _) | Opcode::BinarySK(op, _) if overloadable(op) => Some((1, None)),
        Opcode::BinaryLL(op, ..) | Opcode::BinaryLK(op, ..) if overloadable(op) => Some((0, None)),
        Opcode::BinaryLLTo(op, _, _, dst) | Opcode::BinaryLKTo(op, _, _, dst)
            if overloadable(op) =>
        {
            Some((0, Some(dst)))
        }
        Opcode::IncrementLocal(slot) | Opcode::DecrementLocal(slot) => Some((0, Some(slot))),
        _ => None,
    }
}

/// Whether code creates closures, or has locals that closures capture: a
/// tail call of itself cannot simply rewrite its locals.
fn captures_locals(opcodes: &[Opcode], analysis: &Analysis) -> bool {
    analysis.cells.iter().any(|&cell| cell)
        || opcodes.iter().any(|op| matches!(op, Opcode::Closure(_)))
}

/// The signature of [`NativeFn`].
fn native_signature(call_conv: cranelift_codegen::isa::CallConv) -> ir::Signature {
    let mut signature = ir::Signature::new(call_conv);
    signature.params.extend([
        AbiParam::new(I64),
        AbiParam::new(I64),
        AbiParam::new(I64),
        AbiParam::new(I32),
        AbiParam::new(I64),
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

const TRUSTED: MemFlagsData = MemFlagsData::trusted();
// Memory native code reads objects through falls into regions, so that
// Cranelift can drop a load that repeats an earlier one with no store to the
// same region (and no call, which may change anything) in between. Every
// store native code makes to such memory carries its region. `Gen::new`
// registers the regions in each function, numbered as `REGIONS` lists them.
const REGIONS: [&str; 3] = ["arena tables", "object contents", "field caches"];

/// The heap's arena tables and their entries' versions and states, which
/// only the runtime changes.
fn table_memory() -> MemFlagsData {
    TRUSTED.with_alias_region(Some(AliasRegion::from_u32(0)))
}

/// The contents of objects: an instance's shape and field values, a list's
/// elements and length.
fn heap_memory() -> MemFlagsData {
    TRUSTED.with_alias_region(Some(AliasRegion::from_u32(1)))
}

/// Field caches.
fn cache_memory() -> MemFlagsData {
    TRUSTED.with_alias_region(Some(AliasRegion::from_u32(2)))
}

/// The arguments of a jump to a block.
fn block_args<const N: usize>(values: [IrValue; N]) -> [BlockArg; N] {
    values.map(BlockArg::Value)
}

const VALUE_SIZE: i32 = std::mem::size_of::<Value>() as i32;

/// Where native code finds objects in the heap (see `arena::layout`).
struct HeapLayout {
    /// The entries of the list and tuple arenas, the size of one and where
    /// its `Vec<Value>` is.
    sequences: VecLayout,
    sequence_entry: (i64, i32),
    values: VecLayout,
    /// The entries of the struct instance arena, the size of one and where
    /// its `StructInstance` is.
    instances: VecLayout,
    instance_entry: (i64, i32),
}

/// The heap layout, or `None` if Rust laid a `Vec` out in a way it cannot
/// tell; native code then reaches objects through helpers only.
fn heap_layout() -> Option<&'static HeapLayout> {
    static LAYOUT: std::sync::OnceLock<Option<HeapLayout>> = std::sync::OnceLock::new();
    LAYOUT
        .get_or_init(|| {
            Some(HeapLayout {
                sequences: arena::entries_layout::<Vec<Value>>()?,
                sequence_entry: arena::layout::entry::<Vec<Value>>(),
                values: arena::layout::vec(|| Value::Void)?,
                instances: arena::entries_layout::<StructInstance>()?,
                instance_entry: arena::layout::entry::<StructInstance>(),
            })
        })
        .as_ref()
}

/// The code native code is being generated for: the compiled code unit's,
/// or that of a function inlined into it (see [`Gen::inline_call`]).
struct Frame<'a> {
    code: &'a CodeImage,
    an: &'a Analysis,
    frame_size: usize,
    arity: usize,
    /// The address of the call cache of each call site, by instruction.
    caches: Vec<i64>,
    /// The address of the field cache of the first instruction; each
    /// instruction has one (see `FieldCache`).
    field_caches: i64,
    /// The first of the frame's variables: a tag and a payload per local
    /// and operand, then the frame's two addresses.
    vars: usize,
    /// The stack indices of the frame's locals and operands.
    fp: IrValue,
    base: IrValue,
    /// The block starting at each instruction that starts one.
    blocks: Vec<Option<Block>>,
    /// Blocks that exit to the interpreter before an instruction.
    exits: Vec<Option<Block>>,
    /// Blocks that close a loop, by loop header: they poll for garbage
    /// collection when the code calls into the runtime.
    back_edges: Vec<Option<Block>>,
    /// The operand stack depth while generating an instruction.
    depth: usize,
    /// For an inlined function, how it returns and falls back.
    inlined: Option<Inlined>,
}

impl<'a> Frame<'a> {
    fn new(
        code: &'a CodeImage,
        an: &'a Analysis,
        arity: usize,
        caches: Vec<i64>,
        field_caches: i64,
        vars: usize,
    ) -> Self {
        let len = code.len();
        // Placeholders until the frame's entry defines them.
        let placeholder = IrValue::new(0);
        Self {
            code,
            an,
            frame_size: code.frame_size(),
            arity,
            caches,
            field_caches,
            vars,
            fp: placeholder,
            base: placeholder,
            blocks: vec![None; len],
            exits: vec![None; len],
            back_edges: vec![None; len],
            depth: 0,
            inlined: None,
        }
    }

    /// How many variables the frame needs (see [`Frame::vars`]).
    fn var_count(code: &CodeImage, an: &Analysis) -> usize {
        2 * (code.frame_size() + an.max_depth) + 2
    }
}

/// How an inlined function returns and falls back.
#[derive(Clone, Copy)]
struct Inlined {
    /// The call instruction in the caller's code.
    call_ip: usize,
    /// Where `return` goes, with the value.
    returned: Block,
    /// The callee's `VmFunction`, for its frame when it falls back.
    function: usize,
    /// The stack index the call's result goes to.
    stack_pointer: IrValue,
}

/// Generates one function.
struct Gen<'a> {
    /// The address of the code unit's field caches (see [`Frame::field_caches`]).
    field_caches: i64,
    /// See [`CacheAddresses::misspeculations`].
    misspeculations: i64,
    b: FunctionBuilder<'a>,
    helpers: fn(Helper) -> HelperFn,
    helper_sig: SigRef,
    native_sig: SigRef,
    /// The signature of [`find_field`].
    find_field_sig: SigRef,
    frontend: TargetFrontendConfig,
    heap: Option<&'static HeapLayout>,
    /// The code being generated.
    f: Frame<'a>,
    /// Functions to inline, by call site of the compiled code unit, and
    /// the first variable of each.
    plans: &'a [InlinePlan],
    plan_vars: Vec<usize>,

    /// The function's parameters: the context and its globals (see
    /// `native::globals_token`).
    ctx: IrValue,
    globals: IrValue,
    /// Scratch memory for passing values to helpers.
    scratch: [ir::StackSlot; 3],

    calls_runtime: bool,
    /// Whether the code calls helpers that allocate.
    allocates: bool,
    /// Where the direct call entry continues: it polls for garbage
    /// collection when the code allocates.
    entry_poll: Option<Block>,
}

impl<'a> Gen<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        mut b: FunctionBuilder<'a>,
        frontend: TargetFrontendConfig,
        code: &'a CodeImage,
        an: &'a Analysis,
        helpers: fn(Helper) -> HelperFn,
        arity: usize,
        caches: CacheAddresses,
        plans: &'a [InlinePlan],
    ) -> Self {
        let field_caches = caches.fields as i64;
        // The variables of the code unit's frame, then of each inlined one.
        let mut vars = Frame::var_count(code, an);
        let mut plan_vars = Vec::with_capacity(plans.len());
        for plan in plans {
            plan_vars.push(vars);
            vars += Frame::var_count(&plan.inlinee.code, &plan.analysis);
        }
        for index in 0..vars {
            let var = b.declare_var(I64);
            debug_assert_eq!(var, Variable::new(index));
        }
        for (user_id, description) in (0..).zip(REGIONS) {
            let region = b.func.dfg.alias_regions.insert(AliasRegionData {
                user_id,
                description: description.into(),
            });
            assert_eq!(region, AliasRegion::from_u32(user_id));
        }

        let mut helper_sig = ir::Signature::new(b.func.signature.call_conv);
        helper_sig.params.push(AbiParam::new(I64));
        helper_sig.params.push(AbiParam::new(I32));
        helper_sig.params.push(AbiParam::new(I32));
        helper_sig.params.extend([AbiParam::new(I64); 3]);
        helper_sig.returns.push(AbiParam::new(I32));
        let helper_sig = b.import_signature(helper_sig);
        let native_sig = b.import_signature(native_signature(b.func.signature.call_conv));
        let mut find_field_sig = ir::Signature::new(b.func.signature.call_conv);
        find_field_sig.params.extend([AbiParam::new(I64); 3]);
        find_field_sig.returns.push(AbiParam::new(I64));
        let find_field_sig = b.import_signature(find_field_sig);

        let scratch = [(); 3].map(|_| {
            b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                VALUE_SIZE as u32,
                3,
            ))
        });

        // Placeholders until the entry block defines them.
        let placeholder = IrValue::new(0);
        Self {
            b,
            helpers,
            helper_sig,
            native_sig,
            find_field_sig,
            frontend,
            heap: heap_layout(),
            f: Frame::new(
                code,
                an,
                arity,
                cache_addresses(code, caches.calls as i64),
                field_caches,
                0,
            ),
            field_caches,
            misspeculations: caches.misspeculations as i64,
            plans,
            plan_vars,
            ctx: placeholder,
            globals: placeholder,
            scratch,
            calls_runtime: false,
            allocates: false,
            entry_poll: None,
        }
    }

    /// Generate the function. Returns the resume points, with their operand
    /// stack depths, in resume index order.
    fn run(mut self) -> Vec<(usize, usize)> {
        let reachable = self.create_blocks();
        // Entry: dispatch on the resume index.
        let entry = self.b.create_block();
        self.b.append_block_params_for_function_params(entry);
        self.b.switch_to_block(entry);
        let params = self.b.block_params(entry).to_vec();
        let resume = params[3];
        (self.ctx, self.f.fp, self.f.base, self.globals) =
            (params[0], params[1], params[2], params[4]);
        self.reload_addresses();

        let guard_failed = self.b.create_block();
        // The direct call entry, then the resume points.
        let resume_blocks: Vec<Block> = (0..=self.f.an.resume_points.len())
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
        for (index, &ip) in self.f.an.resume_points.clone().iter().enumerate() {
            self.b.switch_to_block(resume_blocks[index + 1]);
            self.resume(ip, guard_failed);
            resume_points.push((ip, self.f.an.state(ip).stack.len()));
        }

        self.instructions(&reachable);

        self.finish_back_edges();
        self.finish_entry_poll();
        self.finish_exits();
        self.b.seal_all_blocks();
        self.b.finalize(self.frontend);
        resume_points
    }

    /// Create the blocks of the frame's code: at resume points, jump
    /// targets and after branches. Returns which instructions native code
    /// reaches from a resume point.
    fn create_blocks(&mut self) -> Vec<bool> {
        let ops = self.f.code.opcodes();
        let len = ops.len();

        let mut reachable = vec![false; len];
        let mut worklist = self.f.an.resume_points.clone();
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

        let mut leader = vec![false; len];
        for &ip in &self.f.an.resume_points {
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
                self.f.blocks[ip] = Some(self.b.create_block());
            }
        }
        reachable
    }

    /// Generate the frame's instructions that native code reaches.
    fn instructions(&mut self, reachable: &[bool]) {
        let ops = self.f.code.opcodes();
        let mut open = false;
        for ip in 0..ops.len() {
            if !reachable[ip] {
                debug_assert!(!open, "native code falls through into unreachable code");
                continue;
            }
            if let Some(block) = self.f.blocks[ip] {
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
        debug_assert!(!open, "native code falls off the end of the code");
    }

    // ------------------------------------------------------------------
    // Variables
    // ------------------------------------------------------------------

    fn local_vars(&self, slot: usize) -> (Variable, Variable) {
        let first = self.f.vars + 2 * slot;
        (Variable::new(first), Variable::new(first + 1))
    }

    fn operand_vars(&self, index: usize) -> (Variable, Variable) {
        let first = self.f.vars + 2 * (self.f.frame_size + index);
        (Variable::new(first), Variable::new(first + 1))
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
        self.f.an.cells[slot as usize]
    }

    /// Read a local before instruction `ip`.
    fn read_local(&mut self, ip: usize, slot: u32) -> V {
        if self.is_cell(slot) {
            let out = self.call_helper_out(Helper::ReadLocal, ip, slot, &[]);
            return out;
        }
        let ty = self.f.an.local(ip, slot);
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
        let stack = &self.f.an.state(ip).stack;
        let index = stack.len() - 1 - from_top;
        let ty = stack[index];
        self.read_vars(self.operand_vars(index), ty)
    }

    fn push(&mut self, value: V) {
        let vars = self.operand_vars(self.f.depth);
        self.write_vars(vars, value);
        self.f.depth += 1;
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
            payload: self.b.ins().bitcast(I64, MemFlagsData::new(), value),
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
        let first = self.f.vars + 2 * (self.f.frame_size + self.f.an.max_depth);
        (Variable::new(first), Variable::new(first + 1))
    }

    /// Compute the frame's addresses. The stack can move whenever the
    /// runtime runs, so this follows every call out of native code.
    fn reload_addresses(&mut self) {
        let stack = self.b.ins().load(I64, TRUSTED, self.ctx, offset::STACK);
        let fp_bytes = self.b.ins().imul_imm_s(self.f.fp, i64::from(VALUE_SIZE));
        let base_bytes = self.b.ins().imul_imm_s(self.f.base, i64::from(VALUE_SIZE));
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
        let state = self.f.an.state(0).clone();
        let locals = self.locals();
        let mut ok: Option<IrValue> = None;
        for slot in 0..self.f.frame_size {
            if self.f.an.cells[slot] {
                // Captured locals live on the stack: what was there before
                // must not pass for a cell.
                if slot >= self.f.arity {
                    let void = self.constant(Value::Void);
                    self.store_value(locals, slot, void);
                }
                continue;
            }
            let vars = self.local_vars(slot);
            if slot >= self.f.arity {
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
                let matches = self.b.ins().icmp_imm_s(IntCC::Equal, tag, expected as i64);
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
        let body = self.f.blocks[0].expect("the start is a resume point");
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
        let depth = self.f.an.state(ip).stack.len();
        self.flush(ip, depth);
        self.b
            .ins()
            .store(TRUSTED, self.f.base, self.ctx, offset::EXIT_BASE);
        self.call_helper(Helper::Collect, ip, depth as u32, &[]);
        self.b.ins().jump(next, &[]);
    }

    /// Load the state at resume point `ip` and check its types.
    fn resume(&mut self, ip: usize, guard_failed: Block) {
        let state = self.f.an.state(ip).clone();
        let mut ok: Option<IrValue> = None;
        let locals = self.locals();
        let operands = self.operands();
        let slots = (0..self.f.frame_size)
            .filter(|&slot| !self.f.an.cells[slot])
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
        let mut local_payloads = vec![None; self.f.frame_size];
        for (base, index, (tag_var, payload_var), ty) in slots {
            let offset = index as i32 * VALUE_SIZE;
            let tag = self.b.ins().load(I64, TRUSTED, base, offset);
            let payload = self.b.ins().load(I64, TRUSTED, base, offset + 8);
            self.b.def_var(tag_var, tag);
            self.b.def_var(payload_var, payload);
            if base == locals {
                local_payloads[index] = Some(payload);
            }
            if let Some(expected) = ty.tag() {
                let matches = self.b.ins().icmp_imm_s(IntCC::Equal, tag, expected as i64);
                ok = Some(match ok {
                    Some(previous) => self.b.ins().band(previous, matches),
                    None => matches,
                });
            }
        }
        // The bounds the analysis found hold here held in the interpreter
        // before native code ran: check them.
        for bound in &state.bounds {
            let integer = |slot: u32| {
                (state.locals[slot as usize] == Ty::Int)
                    .then(|| local_payloads[slot as usize])
                    .flatten()
            };
            let holds = match (integer(bound.slot), bound.than) {
                (Some(value), Than::Local(other)) => integer(other).map(|than| {
                    let cc = if bound.below {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::SignedGreaterThan
                    };
                    self.b.ins().icmp(cc, value, than)
                }),
                (Some(value), Than::Constant(than)) => {
                    let cc = if bound.below {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::SignedGreaterThan
                    };
                    Some(self.b.ins().icmp_imm_s(cc, value, than))
                }
                (None, _) => None,
            };
            // A bound on a local that is not an integer here cannot be
            // checked: then never enter here.
            let holds = holds.unwrap_or_else(|| self.b.ins().iconst(I8, 0));
            ok = Some(match ok {
                Some(previous) => self.b.ins().band(previous, holds),
                None => holds,
            });
        }
        let body = self.f.blocks[ip].expect("resume points start blocks");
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
        let state = self.f.an.state(ip).clone();
        let locals = self.locals();
        for slot in 0..self.f.frame_size {
            if self.f.an.cells[slot] {
                continue;
            }
            let value = self.read_vars(self.local_vars(slot), state.locals[slot]);
            self.store_value(locals, slot, value);
        }
        if depth > 0 {
            let operands = self.operands();
            for (index, &kind) in state.stack.iter().enumerate().take(depth) {
                let value = self.read_vars(self.operand_vars(index), kind);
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
        match self.f.exits[ip] {
            Some(block) => block,
            None => {
                let block = self.b.create_block();
                self.f.exits[ip] = Some(block);
                block
            }
        }
    }

    fn finish_exits(&mut self) {
        for ip in 0..self.f.exits.len() {
            let Some(block) = self.f.exits[ip] else {
                continue;
            };
            self.b.switch_to_block(block);
            let depth = self.f.an.state(ip).stack.len();
            self.flush(ip, depth);
            let ip_value = self.b.ins().iconst(I64, ip as i64);
            self.b
                .ins()
                .store(TRUSTED, ip_value, self.ctx, offset::EXIT_IP);
            self.b
                .ins()
                .store(TRUSTED, self.f.base, self.ctx, offset::EXIT_BASE);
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
            return self.f.blocks[target].expect("jump targets start blocks");
        }
        match self.f.back_edges[target] {
            Some(block) => block,
            None => {
                let block = self.b.create_block();
                self.f.back_edges[target] = Some(block);
                block
            }
        }
    }

    fn finish_back_edges(&mut self) {
        for header in 0..self.f.back_edges.len() {
            let Some(block) = self.f.back_edges[header] else {
                continue;
            };
            let body = self.f.blocks[header].expect("loop headers start blocks");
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
    // Objects
    //
    // Native code reads and writes list and tuple elements and struct fields
    // in place (see `arena::layout`); anything else, and any key, index or
    // field it does not find, goes through a helper, which also reports
    // errors.
    // ------------------------------------------------------------------

    /// Whether a value of type `ty` may be a heap object.
    fn may_be_object(ty: Ty) -> bool {
        matches!(ty, Ty::Any | Ty::Bottom)
    }

    /// Whether `value` has the tag `tag`, which a value of type `ty` may.
    fn has_tag(&mut self, value: V, tag: u64) -> IrValue {
        self.b.ins().icmp_imm_s(IntCC::Equal, value.tag, tag as i64)
    }

    /// Continue in a new block if `status` is zero, else go to `otherwise`.
    fn continue_if_zero(&mut self, status: IrValue, otherwise: Block) {
        let next = self.b.create_block();
        self.b.ins().brif(status, otherwise, &[], next, &[]);
        self.b.switch_to_block(next);
    }

    /// Continue in a new block if `condition` holds, else go to `otherwise`.
    fn continue_if(&mut self, condition: IrValue, otherwise: Block) {
        let next = self.b.create_block();
        self.b.ins().brif(condition, next, &[], otherwise, &[]);
        self.b.switch_to_block(next);
    }

    /// The address of the object `key` names in the arena whose entries
    /// `entries` points to; to `slow` if it names none.
    fn arena_object(
        &mut self,
        entries: IrValue,
        layout: VecLayout,
        (entry_size, value_offset): (i64, i32),
        key: IrValue,
        slow: Block,
    ) -> IrValue {
        let first = self.b.ins().load(I64, table_memory(), entries, layout.ptr);
        let len = self.b.ins().load(I64, table_memory(), entries, layout.len);
        let index = self.b.ins().ireduce(I32, key);
        let index = self.b.ins().uextend(I64, index);
        let in_bounds = self.b.ins().icmp(IntCC::UnsignedLessThan, index, len);
        self.continue_if(in_bounds, slow);
        let offset = self.b.ins().imul_imm_s(index, entry_size);
        let entry = self.b.ins().iadd(first, offset);
        let version = self
            .b
            .ins()
            .uload32(table_memory(), entry, arena::layout::VERSION);
        let wanted = self.b.ins().ushr_imm_s(key, 32);
        let live = self.b.ins().icmp(IntCC::Equal, version, wanted);
        self.continue_if(live, slow);
        self.b.ins().iadd_imm_s(entry, i64::from(value_offset))
    }

    /// To `slow` unless native code may change the object at `object` (as
    /// [`Self::arena_object`] gives it, from entries with `entry` layout) in
    /// place: an old object that has not changed since the last collection
    /// must be changed by the runtime, which remembers it (the write
    /// barrier; see `arena::Generation`).
    fn check_writable(&mut self, object: IrValue, (_, value_offset): (i64, i32), slow: Block) {
        let state = self.b.ins().uload8(
            I64,
            table_memory(),
            object,
            arena::layout::STATE - value_offset,
        );
        let unchanged_old = i64::from(arena::layout::UNCHANGED_OLD);
        let writable = self
            .b
            .ins()
            .icmp_imm_s(IntCC::NotEqual, state, unchanged_old);
        self.continue_if(writable, slow);
    }

    /// The address of element `index` of the `Vec<Value>` at `vec`,
    /// counting from the end if negative; to `slow` if out of bounds.
    fn element(&mut self, vec: IrValue, index: IrValue, slow: Block) -> IrValue {
        let layout = self.heap.expect("heap layout").values;
        let data = self.b.ins().load(I64, heap_memory(), vec, layout.ptr);
        let len = self.b.ins().load(I64, heap_memory(), vec, layout.len);
        let negative = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, index, 0);
        let from_end = self.b.ins().iadd(index, len);
        let index = self.b.ins().select(negative, from_end, index);
        let in_bounds = self.b.ins().icmp(IntCC::UnsignedLessThan, index, len);
        self.continue_if(in_bounds, slow);
        let offset = self.b.ins().imul_imm_s(index, i64::from(VALUE_SIZE));
        self.b.ins().iadd(data, offset)
    }

    /// The address of the value of the field named `name` of the
    /// `StructInstance` at `instance`; to `slow` if it has none. The field
    /// cache of instruction `ip` remembers the slot for the instance's shape.
    fn field(&mut self, ip: usize, instance: IrValue, name: IrValue, slow: Block) -> IrValue {
        let layout = self.heap.expect("heap layout");
        let cache = self.f.field_caches + ip as i64 * i64::from(offset::FIELD_CACHE_SIZE);
        let cache = self.b.ins().iconst(I64, cache);
        let shape = self
            .b
            .ins()
            .load(I64, heap_memory(), instance, structs::layout::SHAPE);
        let found = self.b.create_block();
        self.b.append_block_param(found, I64);
        let search = self.b.create_block();

        // The shape and name the access saw last?
        let cached_shape = self
            .b
            .ins()
            .load(I64, cache_memory(), cache, offset::FIELD_CACHE_SHAPE);
        let cached_name = self
            .b
            .ins()
            .load(I64, cache_memory(), cache, offset::FIELD_CACHE_NAME);
        let same_shape = self.b.ins().icmp(IntCC::Equal, shape, cached_shape);
        let same_name = self.b.ins().icmp(IntCC::Equal, name, cached_name);
        let hit = self.b.ins().band(same_shape, same_name);
        let cached_slot = self
            .b
            .ins()
            .load(I64, cache_memory(), cache, offset::FIELD_CACHE_SLOT);
        self.b
            .ins()
            .brif(hit, found, &block_args([cached_slot]), search, &[]);

        // Otherwise search the shape's names, out of line: this runs once
        // per shape the access sees, and inline it costs compile time.
        self.b.switch_to_block(search);
        let callee = self.b.ins().iconst(I64, find_field as *const () as i64);
        let call = self
            .b
            .ins()
            .call_indirect(self.find_field_sig, callee, &[shape, name, cache]);
        let slot = self.b.inst_results(call)[0];
        let has_field = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, slot, 0);
        self.b
            .ins()
            .brif(has_field, found, &block_args([slot]), slow, &[]);

        // The value at the slot: the shape says the instance has it.
        self.b.switch_to_block(found);
        let slot = self.b.block_params(found)[0];
        let values = self
            .b
            .ins()
            .iadd_imm_s(instance, i64::from(structs::layout::VALUES));
        let data = self
            .b
            .ins()
            .load(I64, heap_memory(), values, layout.values.ptr);
        let value_offset = self.b.ins().imul_imm_s(slot, i64::from(VALUE_SIZE));
        self.b.ins().iadd(data, value_offset)
    }

    /// The `StructInstance` that `instance`, a struct instance value, names;
    /// to `slow` if none.
    fn instance(&mut self, instance: V, slow: Block) -> IrValue {
        let layout = self.heap.expect("heap layout");
        let arena = self
            .b
            .ins()
            .load(I64, table_memory(), self.ctx, offset::INSTANCES);
        self.arena_object(
            arena,
            layout.instances,
            layout.instance_entry,
            instance.payload,
            slow,
        )
    }

    /// The value of a field or element at `address`.
    fn load_heap_value(&mut self, address: IrValue) -> (IrValue, IrValue) {
        (
            self.b.ins().load(I64, heap_memory(), address, 0),
            self.b.ins().load(I64, heap_memory(), address, 8),
        )
    }

    fn load_value(&mut self, address: IrValue) -> (IrValue, IrValue) {
        (
            self.b.ins().load(I64, TRUSTED, address, 0),
            self.b.ins().load(I64, TRUSTED, address, 8),
        )
    }

    fn store_value_at(&mut self, address: IrValue, value: V) {
        self.b.ins().store(heap_memory(), value.tag, address, 0);
        self.b.ins().store(heap_memory(), value.payload, address, 8);
    }

    /// A block taking a value, and the value it takes.
    fn value_block(&mut self) -> Block {
        let block = self.b.create_block();
        self.b.append_block_param(block, I64);
        self.b.append_block_param(block, I64);
        block
    }

    fn block_value(&mut self, block: Block) -> V {
        V {
            tag: self.b.block_params(block)[0],
            payload: self.b.block_params(block)[1],
            ty: Ty::Any,
        }
    }

    /// `object[index]`.
    fn index(&mut self, ip: usize, object: V, index: V) -> V {
        if self.heap.is_none()
            || !Self::may_be_object(object.ty)
            || !matches!(index.ty, Ty::Int | Ty::Any | Ty::Bottom)
        {
            return self.call_helper_out(Helper::Index, ip, 0, &[object, index]);
        }
        let layout = self.heap.expect("checked above");
        let slow = self.b.create_block();
        let merge = self.value_block();

        let is_list = self.has_tag(object, Value::TAG_LIST);
        let is_tuple = self.has_tag(object, Value::TAG_TUPLE);
        let mut ok = self.b.ins().bor(is_list, is_tuple);
        if index.ty != Ty::Int {
            let is_int = self.has_tag(index, Value::TAG_INT);
            ok = self.b.ins().band(ok, is_int);
        }
        self.continue_if(ok, slow);
        let lists = self
            .b
            .ins()
            .load(I64, table_memory(), self.ctx, offset::LISTS);
        let tuples = self
            .b
            .ins()
            .load(I64, table_memory(), self.ctx, offset::TUPLES);
        let arena = self.b.ins().select(is_list, lists, tuples);
        let items = self.arena_object(
            arena,
            layout.sequences,
            layout.sequence_entry,
            object.payload,
            slow,
        );
        let element = self.element(items, index.payload, slow);
        let (tag, payload) = self.load_heap_value(element);
        self.b.ins().jump(merge, &block_args([tag, payload]));

        self.b.switch_to_block(slow);
        let value = self.call_helper_out(Helper::Index, ip, 0, &[object, index]);
        self.b
            .ins()
            .jump(merge, &block_args([value.tag, value.payload]));

        self.b.switch_to_block(merge);
        self.block_value(merge)
    }

    /// `object[index] = value`, which also sets a field.
    fn store_index(&mut self, ip: usize, object: V, index: V, value: V) {
        if self.heap.is_none() || !Self::may_be_object(object.ty) {
            self.call_helper_checked(Helper::StoreIndex, ip, 0, &[object, index, value]);
            return;
        }
        let layout = self.heap.expect("checked above");
        let slow = self.b.create_block();
        let done = self.b.create_block();

        if matches!(index.ty, Ty::Int | Ty::Any | Ty::Bottom) {
            let is_list = self.has_tag(object, Value::TAG_LIST);
            let mut ok = is_list;
            if index.ty != Ty::Int {
                let is_int = self.has_tag(index, Value::TAG_INT);
                ok = self.b.ins().band(ok, is_int);
            }
            let list = self.b.create_block();
            let not_list = self.b.create_block();
            self.b.ins().brif(ok, list, &[], not_list, &[]);

            self.b.switch_to_block(list);
            let arena = self
                .b
                .ins()
                .load(I64, table_memory(), self.ctx, offset::LISTS);
            let items = self.arena_object(
                arena,
                layout.sequences,
                layout.sequence_entry,
                object.payload,
                slow,
            );
            self.check_writable(items, layout.sequence_entry, slow);
            let element = self.element(items, index.payload, slow);
            self.store_value_at(element, value);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(not_list);
        }

        if Self::may_be_object(index.ty) {
            let is_instance = self.has_tag(object, Value::TAG_STRUCT_INST);
            let is_name = self.has_tag(index, Value::TAG_STRING);
            let ok = self.b.ins().band(is_instance, is_name);
            self.continue_if(ok, slow);
            let instance = self.instance(object, slow);
            self.check_writable(instance, layout.instance_entry, slow);
            let add = self.b.create_block();
            let field = self.field(ip, instance, index.payload, add);
            self.store_value_at(field, value);
            self.b.ins().jump(done, &[]);

            self.b.switch_to_block(add);
            self.add_field(ip, instance, [object, index, value], done);
        } else {
            self.b.ins().jump(slow, &[]);
        }

        self.b.switch_to_block(slow);
        self.call_helper_checked(Helper::StoreIndex, ip, 0, &[object, index, value]);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    /// Add field `name` to the writable `StructInstance` at `instance`
    /// (whose value is `object`), which does not have it, then go to
    /// `done`. When the instruction's field cache says how the instance's
    /// shape grows by the field and the instance has room, the value goes
    /// in the next slot in place; otherwise the `AddField` helper adds it
    /// and fills the cache.
    fn add_field(
        &mut self,
        ip: usize,
        instance: IrValue,
        [object, name, value]: [V; 3],
        done: Block,
    ) {
        let layout = self.heap.expect("heap layout");
        let cache = self.f.field_caches + ip as i64 * i64::from(offset::FIELD_CACHE_SIZE);
        let cache = self.b.ins().iconst(I64, cache);
        let in_place = self.b.create_block();
        let through_helper = self.b.create_block();

        let shape = self
            .b
            .ins()
            .load(I64, heap_memory(), instance, structs::layout::SHAPE);
        let from = self
            .b
            .ins()
            .load(I64, cache_memory(), cache, offset::FIELD_CACHE_ADD_FROM);
        let added = self
            .b
            .ins()
            .load(I64, cache_memory(), cache, offset::FIELD_CACHE_ADD_NAME);
        let values = self
            .b
            .ins()
            .iadd_imm_s(instance, i64::from(structs::layout::VALUES));
        let len = self
            .b
            .ins()
            .load(I64, heap_memory(), values, layout.values.len);
        let capacity = self
            .b
            .ins()
            .load(I64, heap_memory(), values, layout.values.cap);
        let same_shape = self.b.ins().icmp(IntCC::Equal, shape, from);
        let same_name = self.b.ins().icmp(IntCC::Equal, name.payload, added);
        let room = self.b.ins().icmp(IntCC::UnsignedLessThan, len, capacity);
        let ok = self.b.ins().band(same_shape, same_name);
        let ok = self.b.ins().band(ok, room);
        self.b.ins().brif(ok, in_place, &[], through_helper, &[]);

        // The instance's shape has the field's slot next: it is `len`.
        self.b.switch_to_block(in_place);
        let data = self
            .b
            .ins()
            .load(I64, heap_memory(), values, layout.values.ptr);
        let offset = self.b.ins().imul_imm_s(len, i64::from(VALUE_SIZE));
        let slot = self.b.ins().iadd(data, offset);
        self.store_value_at(slot, value);
        let grown = self.b.ins().iadd_imm_s(len, 1);
        self.b
            .ins()
            .store(heap_memory(), grown, values, layout.values.len);
        let to = self
            .b
            .ins()
            .load(I64, cache_memory(), cache, offset::FIELD_CACHE_ADD_TO);
        self.b
            .ins()
            .store(heap_memory(), to, instance, structs::layout::SHAPE);
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(through_helper);
        let pointers = self
            .scratch
            .map(|slot| self.b.ins().stack_addr(I64, slot, 0));
        self.store_value_at(pointers[0], object);
        let name = V { tag: cache, ..name };
        self.store_value_at(pointers[1], name);
        self.store_value_at(pointers[2], value);
        let status = self.call_helper_with(Helper::AddField, ip, 0, pointers);
        self.exit_unless_zero(ip, status);
        self.b.ins().jump(done, &[]);
    }

    /// `object.member`: a field read in place, or through a helper.
    fn get_member(&mut self, ip: usize, object: V, member: V) -> V {
        if self.heap.is_none() || !Self::may_be_object(object.ty) {
            return self.call_helper_out(Helper::GetMember, ip, 0, &[object, member]);
        }
        let slow = self.b.create_block();
        let merge = self.value_block();

        let is_instance = self.has_tag(object, Value::TAG_STRUCT_INST);
        let is_name = self.has_tag(member, Value::TAG_STRING);
        let ok = self.b.ins().band(is_instance, is_name);
        self.continue_if(ok, slow);
        let instance = self.instance(object, slow);
        let field = self.field(ip, instance, member.payload, slow);
        let (tag, payload) = self.load_heap_value(field);
        self.b.ins().jump(merge, &block_args([tag, payload]));

        self.b.switch_to_block(slow);
        let value = self.call_helper_out(Helper::GetMember, ip, 0, &[object, member]);
        self.b
            .ins()
            .jump(merge, &block_args([value.tag, value.payload]));

        self.b.switch_to_block(merge);
        self.block_value(merge)
    }

    // ------------------------------------------------------------------
    // Inlining (see `jit::inline`)
    // ------------------------------------------------------------------

    /// The plan to inline at call site `ip` of the compiled code unit.
    fn plan_at(&self, ip: usize) -> Option<usize> {
        if self.f.inlined.is_some() {
            return None;
        }
        let index = self.plans.iter().position(|plan| plan.inlinee.ip == ip)?;
        // An instance's struct definition is read in place.
        let instance = self.plans[index].inlinee.kind == CallKind::Instance;
        (!instance || self.heap.is_some()).then_some(index)
    }

    /// The call at `ip`, `op`, made as usual. `callee` is the value of the
    /// global a `CallGlobal` calls, if already read.
    fn call_site(&mut self, ip: usize, op: Opcode, callee: Option<V>) {
        match op {
            Opcode::CallGlobal(index, argc) => {
                let depth = self.f.an.state(ip).stack.len();
                self.flush(ip, depth);
                let callee = match callee {
                    Some(callee) => callee,
                    None => self.global_value(ip, index),
                };
                self.call(ip, callee, argc, 0);
            }
            Opcode::CallMethod(name, argc) => self.call_method(ip, name, argc),
            _ => unreachable!("not a call site"),
        }
    }

    /// The operand at index `index` (from the bottom) before `ip`.
    fn operand_at(&mut self, ip: usize, index: usize) -> V {
        let ty = self.f.an.state(ip).stack[index];
        self.read_vars(self.operand_vars(index), ty)
    }

    /// The call at `ip` with plan `index`'s function inlined, when the call
    /// still goes there.
    fn inline_call(&mut self, ip: usize, index: usize, op: Opcode) {
        let plans = self.plans;
        let plan = &plans[index];
        let inlinee = &plan.inlinee;
        let inline = self.b.create_block();
        let normal = self.b.create_block();
        let join = self.b.create_block();

        // Is it still the call the code was compiled for, and is there room
        // for a frame should the inlined code fall back?
        let mut global = None;
        let hit = match (op, inlinee.kind) {
            (Opcode::CallGlobal(index, _), _) => {
                let callee = self.global_value(ip, index);
                global = Some(callee);
                let is_function = self.has_tag(callee, Value::TAG_FUNCTION);
                let same =
                    self.b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, callee.payload, inlinee.key as i64);
                self.b.ins().band(is_function, same)
            }
            (_, CallKind::Static) => {
                let receiver = self.operand_at(ip, plan.result_index);
                let is_def = self.has_tag(receiver, Value::TAG_STRUCT_DEF);
                let same =
                    self.b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, receiver.payload, inlinee.key as i64);
                self.b.ins().band(is_def, same)
            }
            _ => {
                let receiver = self.operand_at(ip, plan.result_index);
                let is_instance = self.has_tag(receiver, Value::TAG_STRUCT_INST);
                self.continue_if(is_instance, normal);
                let instance = self.instance(receiver, normal);
                let def = self
                    .b
                    .ins()
                    .load(I64, TRUSTED, instance, structs::layout::DEFINITION);
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, def, inlinee.key as i64)
            }
        };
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
        let go = self.b.ins().band(hit, room);
        self.b.ins().brif(go, inline, &[], normal, &[]);

        // The callee's code, in its own frame over the caller's operands.
        self.b.switch_to_block(inline);
        let args: Vec<V> = (plan.frame_start..plan.depth)
            .map(|index| self.operand_at(ip, index))
            .collect();
        let returned = self.value_block();
        let fp = self
            .b
            .ins()
            .iadd_imm_s(self.f.base, plan.frame_start as i64);
        let stack_pointer = self
            .b
            .ins()
            .iadd_imm_s(self.f.base, plan.result_index as i64);
        let code = &inlinee.code;
        let field_caches =
            self.field_caches + plan.field_caches as i64 * i64::from(offset::FIELD_CACHE_SIZE);
        let mut frame = Frame::new(
            code,
            &plan.analysis,
            args.len(),
            vec![0; code.len()],
            field_caches,
            self.plan_vars[index],
        );
        frame.fp = fp;
        frame.base = self.b.ins().iadd_imm_s(fp, code.frame_size() as i64);
        frame.inlined = Some(Inlined {
            call_ip: ip,
            returned,
            function: inlinee.function,
            stack_pointer,
        });
        let caller = std::mem::replace(&mut self.f, frame);
        self.reload_addresses();
        let void = self.constant(Value::Void);
        for slot in 0..code.frame_size() {
            let value = args.get(slot).copied().unwrap_or(void);
            self.write_vars(self.local_vars(slot), value);
        }
        let reachable = self.create_blocks();
        let first = self.f.blocks[0].expect("the start of code starts a block");
        self.b.ins().jump(first, &[]);
        self.instructions(&reachable);
        self.f = self.finish_inlined_exits(caller);

        self.b.switch_to_block(returned);
        let result = self.block_value(returned);
        self.f.depth = plan.result_index;
        self.push(result);
        self.b.ins().jump(join, &[]);

        // Anything else: the call as usual.
        self.b.switch_to_block(normal);
        self.call_site(ip, op, global);
        self.b.ins().jump(join, &[]);

        self.b.switch_to_block(join);
    }

    /// Generate the exits of the inlined function being generated, whose
    /// caller is `caller`: write the caller's frame as it was at the call
    /// and the callee's as it is, with a pending frame record for the
    /// callee, and leave the interpreter to carry on in the callee. Returns
    /// the caller.
    fn finish_inlined_exits(&mut self, mut caller: Frame<'a>) -> Frame<'a> {
        let inlined = self.f.inlined.expect("an inlined frame");
        for ip in 0..self.f.exits.len() {
            let Some(block) = self.f.exits[ip] else {
                continue;
            };
            self.b.switch_to_block(block);
            let callee = std::mem::replace(&mut self.f, caller);
            let call_depth = self.f.an.state(inlined.call_ip).stack.len();
            self.flush(inlined.call_ip, call_depth);
            caller = std::mem::replace(&mut self.f, callee);
            let depth = self.f.an.state(ip).stack.len();
            self.flush(ip, depth);

            // The callee's frame record, as a direct call makes.
            let pending_len = self
                .b
                .ins()
                .load(I64, TRUSTED, self.ctx, offset::PENDING_LEN);
            let pending = self.b.ins().load(I64, TRUSTED, self.ctx, offset::PENDING);
            let record_offset = self
                .b
                .ins()
                .imul_imm_s(pending_len, i64::from(offset::PENDING_SIZE));
            let record = self.b.ins().iadd(pending, record_offset);
            let function = self.b.ins().iconst(I64, inlined.function as i64);
            let return_ip = self.b.ins().iconst(I64, inlined.call_ip as i64 + 1);
            for (value, field) in [
                (function, offset::PENDING_FUNCTION),
                (return_ip, offset::PENDING_RETURN_IP),
                (self.f.fp, offset::PENDING_FRAME_POINTER),
                (inlined.stack_pointer, offset::PENDING_STACK_POINTER),
            ] {
                self.b.ins().store(TRUSTED, value, record, field);
            }
            let pushed = self.b.ins().iadd_imm_s(pending_len, 1);
            self.b
                .ins()
                .store(TRUSTED, pushed, self.ctx, offset::PENDING_LEN);

            let ip_value = self.b.ins().iconst(I64, ip as i64);
            let depth_value = self.b.ins().iconst(I64, depth as i64);
            for (value, field) in [
                (ip_value, offset::EXIT_IP),
                (self.f.base, offset::EXIT_BASE),
                (depth_value, offset::EXIT_DEPTH),
            ] {
                self.b.ins().store(TRUSTED, value, self.ctx, field);
            }
            let status = self.b.ins().iconst(I32, Status::Exit as i64);
            self.b.ins().return_(&[status]);
        }
        caller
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
        if self.f.inlined.is_some() {
            // Inlined code does only what it can in place: for anything
            // else, the interpreter runs the callee (see `inline`). What
            // follows the call is never reached.
            let exit = self.exit(ip);
            self.b.ins().jump(exit, &[]);
            let unreachable = self.b.create_block();
            self.b.switch_to_block(unreachable);
            return self.b.ins().iconst(I32, 0);
        }
        match helper {
            Helper::Collect
            | Helper::PopFrame
            | Helper::TailSelf
            | Helper::StructDefOf
            | Helper::PushHandler
            | Helper::PopHandler => {}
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
                .icmp_imm_s(IntCC::Equal, value.tag, Value::TAG_INT as i64);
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
                let zero = self.b.ins().icmp_imm_s(IntCC::Equal, b, 0);
                let min = self.b.ins().icmp_imm_s(IntCC::Equal, a, i64::MIN);
                let minus_one = self.b.ins().icmp_imm_s(IntCC::Equal, b, -1);
                let overflow = self.b.ins().band(min, minus_one);
                let bad = self.b.ins().bor(zero, overflow);
                let next = self.b.create_block();
                self.b.ins().brif(bad, fail, &[], next, &[]);
                self.b.switch_to_block(next);
                let quotient = self.b.ins().sdiv(a, b);
                self.int(quotient)
            }
            BinaryOp::Modulo => {
                let zero = self.b.ins().icmp_imm_s(IntCC::Equal, b, 0);
                let next = self.b.create_block();
                self.b.ins().brif(zero, fail, &[], next, &[]);
                self.b.switch_to_block(next);
                // `x % -1` is 0, which `x % 1` gives without overflowing.
                let minus_one = self.b.ins().icmp_imm_s(IntCC::Equal, b, -1);
                let one = self.b.ins().iconst(I64, 1);
                let divisor = self.b.ins().select(minus_one, one, b);
                let remainder = self.b.ins().srem(a, divisor);
                self.int(remainder)
            }
            BinaryOp::BitAnd => {
                let r = self.b.ins().band(a, b);
                self.int(r)
            }
            BinaryOp::BitOr => {
                let r = self.b.ins().bor(a, b);
                self.int(r)
            }
            BinaryOp::BitXor => {
                let r = self.b.ins().bxor(a, b);
                self.int(r)
            }
            BinaryOp::ShiftLeft | BinaryOp::ShiftRight => {
                // A count outside 0..64 fails (a negative one is an error;
                // a large one is rare), as does a left shift that loses bits.
                let in_range = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, b, 64);
                let next = self.b.create_block();
                self.b.ins().brif(in_range, next, &[], fail, &[]);
                self.b.switch_to_block(next);
                if op == BinaryOp::ShiftRight {
                    let r = self.b.ins().sshr(a, b);
                    self.int(r)
                } else {
                    let r = self.b.ins().ishl(a, b);
                    let back = self.b.ins().sshr(r, b);
                    let lost = self.b.ins().icmp(IntCC::NotEqual, back, a);
                    checked(self, (r, lost))
                }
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

    /// A number as an `f64`, converting an integer. A value of unknown type
    /// must be one or the other.
    fn as_f64(&mut self, value: V) -> IrValue {
        match value.ty {
            Ty::Int => self.b.ins().fcvt_from_sint(F64, value.payload),
            Ty::Float => self
                .b
                .ins()
                .bitcast(F64, MemFlagsData::new(), value.payload),
            _ => {
                let is_int = self.has_tag(value, Value::TAG_INT);
                let converted = self.b.ins().fcvt_from_sint(F64, value.payload);
                let float = self
                    .b
                    .ins()
                    .bitcast(F64, MemFlagsData::new(), value.payload);
                self.b.ins().select(is_int, converted, float)
            }
        }
    }

    /// Whether native code does `a op b` on floats (see [`Self::float_binary`]).
    fn float_op(op: BinaryOp) -> bool {
        matches!(
            op,
            BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide
        ) || float_cc(op).is_some()
    }

    /// `a op b` on numbers of which at least one is a float, or `None` for
    /// operators done out of line.
    fn float_binary(&mut self, op: BinaryOp, a: V, b: V) -> Option<V> {
        if !Self::float_op(op) {
            return None;
        }
        let x = self.as_f64(a);
        let y = self.as_f64(b);
        if let Some(cc) = float_cc(op) {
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

    /// An `i8` that is 1 when `value`, of type `ty`, is a number.
    fn is_number(&mut self, value: V) -> IrValue {
        if value.ty.is_number() {
            return self.b.ins().iconst(I8, 1);
        }
        let is_int = self.has_tag(value, Value::TAG_INT);
        let is_float = self.has_tag(value, Value::TAG_FLOAT);
        self.b.ins().bor(is_int, is_float)
    }

    /// Whether a value of type `ty` may be a number.
    fn may_be_number(ty: Ty) -> bool {
        ty.is_number() || matches!(ty, Ty::Any | Ty::Bottom)
    }

    /// Branch to a new block if `a` and `b`, which may be numbers, are
    /// numbers, at least one of them a float, and return it; the caller
    /// fills it with float code. Otherwise to `slow`.
    fn when_mixed_numbers(&mut self, a: V, b: V, slow: Block) -> Block {
        let both = {
            let x = self.is_number(a);
            let y = self.is_number(b);
            self.b.ins().band(x, y)
        };
        let float = self.b.create_block();
        self.b.ins().brif(both, float, &[], slow, &[]);
        float
    }

    /// `a op b` for instruction `ip`.
    fn binary(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> V {
        let result_ty = binary_result(op, a.ty, b.ty);
        if op == BinaryOp::Index {
            let mut result = self.index(ip, a, b);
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
        if let Some(holds) = self.void_equality(ip, op, a, b) {
            return self.boolean(holds);
        }

        let dynamic = Self::may_be_number(a.ty)
            && Self::may_be_number(b.ty)
            && !matches!(op, BinaryOp::Power | BinaryOp::Index);
        if !dynamic {
            let mut result = self.binary_slow(ip, op, a, b);
            result.ty = result_ty;
            return result;
        }

        // Check for numbers at runtime: integers, then floats.
        let slow = self.b.create_block();
        let merge = self.value_block();
        let may_be_ints = a.ty != Ty::Float && b.ty != Ty::Float;
        let not_ints = if may_be_ints {
            let ints = self.b.create_block();
            let not_ints = self.b.create_block();
            let both_int = self.both_int(a, b);
            self.b.ins().brif(both_int, ints, &[], not_ints, &[]);
            self.b.switch_to_block(ints);
            let result = self
                .int_binary(op, a.payload, b.payload, slow)
                .expect("checked above");
            self.b
                .ins()
                .jump(merge, &block_args([result.tag, result.payload]));
            Some(not_ints)
        } else {
            None
        };
        if let Some(block) = not_ints {
            self.b.switch_to_block(block);
        }
        if Self::float_op(op) {
            let float = self.when_mixed_numbers(a, b, slow);
            self.b.switch_to_block(float);
            let result = self.float_binary(op, a, b).expect("checked above");
            self.b
                .ins()
                .jump(merge, &block_args([result.tag, result.payload]));
        } else {
            self.b.ins().jump(slow, &[]);
        }

        self.b.switch_to_block(slow);
        let result = self.binary_slow(ip, op, a, b);
        self.b
            .ins()
            .jump(merge, &block_args([result.tag, result.payload]));

        self.b.switch_to_block(merge);
        V {
            ty: result_ty,
            ..self.block_value(merge)
        }
    }

    /// `a op b` for operands that are not both numbers. A struct instance
    /// on the left calls its struct's operator method: directly when the
    /// site's cache holds it, else through the runtime, which fills the
    /// cache. Anything else goes through the runtime.
    fn binary_slow(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> V {
        let site = operator_site(self.f.code.opcodes()[ip])
            .filter(|_| op.method_name().is_some() && Self::may_be_object(a.ty))
            .filter(|_| self.f.inlined.is_none() && self.heap.is_some());
        let Some((on_stack, result_slot)) = site else {
            return self.call_helper_out(Helper::Binary, ip, binary_op_code(op), &[a, b]);
        };
        let merge = self.value_block();
        let instance = self.b.create_block();
        let other = self.b.create_block();
        let is_instance = self.has_tag(a, Value::TAG_STRUCT_INST);
        self.b.ins().brif(is_instance, instance, &[], other, &[]);

        self.b.switch_to_block(other);
        let result = self.call_helper_out(Helper::Binary, ip, binary_op_code(op), &[a, b]);
        self.b
            .ins()
            .jump(merge, &block_args([result.tag, result.payload]));

        // The method's frame starts where the operands were.
        self.b.switch_to_block(instance);
        let depth = self.f.an.state(ip).stack.len();
        let start = depth - on_stack;
        self.flush(ip, depth);
        let operands = self.operands();
        let args = self
            .b
            .ins()
            .iadd_imm_s(operands, start as i64 * i64::from(VALUE_SIZE));
        self.store_value_at(args, a);
        let second = self.b.ins().iadd_imm_s(args, i64::from(VALUE_SIZE));
        self.store_value_at(second, b);

        let slow = self.b.create_block();
        let try_direct = self.b.create_block();
        let cache = self.b.ins().iconst(I64, self.f.caches[ip]);
        let object = self.instance(a, slow);
        let def = self
            .b
            .ins()
            .load(I64, TRUSTED, object, structs::layout::DEFINITION);
        let key = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KEY);
        let kind = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KIND);
        let same_def = self.b.ins().icmp(IntCC::Equal, def, key);
        let same_kind = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, kind, CallKind::Instance as i64);
        let hit = self.b.ins().band(same_def, same_kind);
        self.b.ins().brif(hit, try_direct, &[], slow, &[]);

        self.b.switch_to_block(try_direct);
        let frame_start = self.b.ins().iadd_imm_s(self.f.base, start as i64);
        let frame = CalleeFrame {
            args_start: frame_start,
            stack_pointer: frame_start,
            result_slot,
        };
        self.direct_call_at(ip, cache, frame, slow, merge);

        self.b.switch_to_block(slow);
        let exit_base = self.b.ins().iadd_imm_s(self.f.base, start as i64);
        self.b
            .ins()
            .store(TRUSTED, exit_base, self.ctx, offset::EXIT_BASE);
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
        let immediate = operator_immediate(op, result_slot);
        let status = self.call_helper_with(Helper::Operator, ip, immediate, [args, cache, out]);
        self.finish_runtime_call(status, out, merge);

        self.b.switch_to_block(merge);
        V {
            ty: Ty::Any,
            ..self.block_value(merge)
        }
    }

    /// `local[slot] op constant[k]`. Stepping an integer by one needs no
    /// overflow check when a comparison bounds it (see `analysis::Bound`).
    fn local_op_constant(&mut self, ip: usize, op: BinaryOp, slot: u32, k: u32) -> V {
        let a = self.read_local(ip, slot);
        let constant = self.f.code.get_constant(k);
        let step = match (op, constant) {
            (BinaryOp::Add, Value::Int(1)) | (BinaryOp::Subtract, Value::Int(-1)) => Some(1),
            (BinaryOp::Add, Value::Int(-1)) | (BinaryOp::Subtract, Value::Int(1)) => Some(-1),
            _ => None,
        };
        if let Some(step) = step
            && a.ty == Ty::Int
            && self.f.an.state(ip).bounded(slot, step > 0)
        {
            let stepped = self.b.ins().iadd_imm_s(a.payload, step);
            return self.int(stepped);
        }
        let b = self.constant(constant);
        self.binary(ip, op, a, b)
    }

    /// An `i8` that is 1 when both values are integers.
    fn both_int(&mut self, a: V, b: V) -> IrValue {
        let is_int = |this: &mut Self, value: V| {
            (value.ty != Ty::Int).then(|| {
                this.b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, value.tag, Value::TAG_INT as i64)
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
        if let Some(holds) = self.void_equality(ip, op, a, b) {
            return holds;
        }

        let dynamic = op.is_comparison() && Self::may_be_number(a.ty) && Self::may_be_number(b.ty);
        if !dynamic {
            return self.compare_helper(ip, op, a, b);
        }

        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I8);
        let may_be_ints = a.ty != Ty::Float && b.ty != Ty::Float;
        let not_ints = if may_be_ints {
            let ints = self.b.create_block();
            let not_ints = self.b.create_block();
            let both_int = self.both_int(a, b);
            self.b.ins().brif(both_int, ints, &[], not_ints, &[]);
            self.b.switch_to_block(ints);
            let holds = self.b.ins().icmp(int_cc(op), a.payload, b.payload);
            self.b.ins().jump(merge, &block_args([holds]));
            Some(not_ints)
        } else {
            None
        };
        if let Some(block) = not_ints {
            self.b.switch_to_block(block);
        }
        if let Some(cc) = float_cc(op) {
            let float = self.when_mixed_numbers(a, b, slow);
            self.b.switch_to_block(float);
            let x = self.as_f64(a);
            let y = self.as_f64(b);
            let holds = self.b.ins().fcmp(cc, x, y);
            self.b.ins().jump(merge, &block_args([holds]));
        } else {
            self.b.ins().jump(slow, &[]);
        }

        self.b.switch_to_block(slow);
        let holds = self.compare_helper(ip, op, a, b);
        self.b.ins().jump(merge, &block_args([holds]));

        self.b.switch_to_block(merge);
        self.b.block_params(merge)[0]
    }

    /// Whether `a op b` holds (`i8`) for `==` or `!=` when one side is
    /// known to be void, or `None` for anything else. Nothing else equals
    /// void, and equality cannot be overloaded, so the tag decides, except
    /// for a closure cell, which compares as its contents (the runtime's
    /// business).
    fn void_equality(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> Option<IrValue> {
        let equal = match op {
            BinaryOp::Equal => true,
            BinaryOp::NotEqual => false,
            _ => return None,
        };
        let other = match (a.ty, b.ty) {
            (Ty::Void, _) => b,
            (_, Ty::Void) => a,
            _ => return None,
        };
        let known = match other.ty {
            Ty::Void => Some(true),
            Ty::Int | Ty::Float | Ty::Bool => Some(false),
            Ty::Bottom | Ty::Any => None,
        };
        if let Some(is_void) = known {
            return Some(self.b.ins().iconst(I8, i64::from(is_void == equal)));
        }
        let slow = self.b.create_block();
        let fast = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I8);
        let is_cell = self.has_tag(other, Value::TAG_CELL);
        self.b.ins().brif(is_cell, slow, &[], fast, &[]);

        self.b.switch_to_block(fast);
        let cc = if equal { IntCC::Equal } else { IntCC::NotEqual };
        let holds = self
            .b
            .ins()
            .icmp_imm_s(cc, other.tag, Value::TAG_VOID as i64);
        self.b.ins().jump(merge, &block_args([holds]));

        self.b.switch_to_block(slow);
        let holds = self.compare_helper(ip, op, a, b);
        self.b.ins().jump(merge, &block_args([holds]));

        self.b.switch_to_block(merge);
        Some(self.b.block_params(merge)[0])
    }

    fn compare_helper(&mut self, ip: usize, op: BinaryOp, a: V, b: V) -> IrValue {
        let status = self.call_helper(Helper::Compare, ip, binary_op_code(op), &[a, b]);
        self.decided(ip, status)
    }

    /// The `i8` answer of a helper returning 0, 1, or 2 on failure.
    fn decided(&mut self, ip: usize, status: IrValue) -> IrValue {
        let failed = self
            .b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, status, 1);
        let exit = self.exit(ip);
        let next = self.b.create_block();
        self.b.ins().brif(failed, exit, &[], next, &[]);
        self.b.switch_to_block(next);
        self.b.ins().ireduce(I8, status)
    }

    /// Whether `value` is truthy (`i8`).
    fn truthy(&mut self, ip: usize, value: V) -> IrValue {
        match value.ty {
            Ty::Bool => self.b.ins().icmp_imm_s(IntCC::NotEqual, value.payload, 0),
            Ty::Any | Ty::Bottom => {
                let fast = self.b.create_block();
                let slow = self.b.create_block();
                let merge = self.b.create_block();
                self.b.append_block_param(merge, I8);
                let is_bool =
                    self.b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, value.tag, Value::TAG_BOOL as i64);
                self.b.ins().brif(is_bool, fast, &[], slow, &[]);

                self.b.switch_to_block(fast);
                let truthy = self.b.ins().icmp_imm_s(IntCC::NotEqual, value.payload, 0);
                self.b.ins().jump(merge, &block_args([truthy]));

                self.b.switch_to_block(slow);
                let status = self.call_helper(Helper::Truthy, ip, 0, &[value]);
                let truthy = self.decided(ip, status);
                self.b.ins().jump(merge, &block_args([truthy]));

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
        let next = self.b.ins().iadd_imm_s(current.payload, 1);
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
        self.f.depth = self.f.an.state(ip).stack.len();
        let next = ip + 1;

        if exits_to_interpreter(op) {
            let exit = self.exit(ip);
            self.b.ins().jump(exit, &[]);
            return false;
        }

        match op {
            Opcode::LoadConst(k) => {
                let value = self.constant(self.f.code.get_constant(k));
                self.push(value);
            }
            Opcode::LoadConst0 => {
                let value = self.constant(self.f.code.get_constant(0));
                self.push(value);
            }
            Opcode::LoadConst1 => {
                let value = self.constant(self.f.code.get_constant(1));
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
                self.f.depth -= 1;
            }
            Opcode::Define(slot) => {
                let value = self.operand(ip, 0);
                self.define_local(slot, value);
                self.f.depth -= 1;
            }
            Opcode::IncrementLocal(slot) | Opcode::DecrementLocal(slot) => {
                let value = self.read_local(ip, slot);
                let up = matches!(op, Opcode::IncrementLocal(_));
                let result = if value.ty == Ty::Int && self.f.an.state(ip).bounded(slot, up) {
                    // A comparison bounds it: no overflow (see `analysis::Bound`).
                    let stepped = self
                        .b
                        .ins()
                        .iadd_imm_s(value.payload, if up { 1 } else { -1 });
                    self.int(stepped)
                } else {
                    let op = if up {
                        BinaryOp::Add
                    } else {
                        BinaryOp::Subtract
                    };
                    let one = self.constant(Value::Int(1));
                    self.binary(ip, op, value, one)
                };
                self.write_local(ip, slot, result);
            }
            Opcode::LoadUpvalue(index) => {
                let value = self.call_helper_out(Helper::LoadUpvalue, ip, index, &[]);
                self.push(value);
            }
            Opcode::StoreUpvalue(index) => {
                let value = self.operand(ip, 0);
                self.call_helper_checked(Helper::StoreUpvalue, ip, index, &[value]);
                self.f.depth -= 1;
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
            Opcode::Pop => self.f.depth -= 1,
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
                self.f.depth -= 2;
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
            Opcode::IterNext(exit, index) => {
                let iter = self.operand(ip, 0);
                let done = self.target(ip, exit as usize);
                let got = self.value_block();
                let helper = self.b.create_block();
                if self.heap.is_some() && Self::may_be_object(iter.ty) {
                    self.sequence_next(ip, iter, index, got, done, helper);
                } else {
                    self.b.ins().jump(helper, &[]);
                }

                // An iterator, or anything else: through the runtime.
                self.b.switch_to_block(helper);
                let status = self.call_helper(Helper::IterNext, ip, 0, &[iter]);
                let item = self.b.create_block();
                let other = self.b.create_block();
                self.b.ins().brif(status, other, &[], item, &[]);

                self.b.switch_to_block(other);
                let failed = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThan, status, 1);
                let exit_block = self.exit(ip);
                self.b.ins().brif(failed, exit_block, &[], done, &[]);

                self.b.switch_to_block(item);
                let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
                let tag = self.b.ins().load(I64, TRUSTED, out, 0);
                let payload = self.b.ins().load(I64, TRUSTED, out, 8);
                self.b.ins().jump(got, &block_args([tag, payload]));

                self.b.switch_to_block(got);
                let value = V {
                    ty: Ty::Any,
                    ..self.block_value(got)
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
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::ShiftLeft
            | Opcode::ShiftRight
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
                let mut result = self.binary(ip, op, a, b);
                if op == BinaryOp::Index {
                    result = self.speculate(ip, result);
                }
                self.f.depth -= 2;
                self.push(result);
            }
            Opcode::Negate => {
                let a = self.operand(ip, 0);
                let result = match a.ty {
                    Ty::Int => {
                        let min = self
                            .b
                            .ins()
                            .icmp_imm_s(IntCC::NotEqual, a.payload, i64::MIN);
                        self.exit_unless(ip, min);
                        let negated = self.b.ins().ineg(a.payload);
                        self.int(negated)
                    }
                    Ty::Float => {
                        let flipped = self.b.ins().bxor_imm_s(a.payload, i64::MIN);
                        V {
                            payload: flipped,
                            ..a
                        }
                    }
                    _ => self.call_helper_out(Helper::Negate, ip, 0, &[a]),
                };
                self.f.depth -= 1;
                self.push(result);
            }
            Opcode::BitNot => {
                // Integers only: the interpreter reports anything else.
                let a = self.operand(ip, 0);
                let a = self.expect_int(ip, a);
                let inverted = self.b.ins().bnot(a.payload);
                let result = self.int(inverted);
                self.f.depth -= 1;
                self.push(result);
            }
            Opcode::Not => {
                let a = self.operand(ip, 0);
                let truthy = self.truthy(ip, a);
                let negated = self.b.ins().bxor_imm_s(truthy, 1);
                let result = self.boolean(negated);
                self.f.depth -= 1;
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
                self.f.depth -= 2;
                self.push(result);
            }
            Opcode::GetMethod => {
                let object = self.operand(ip, 1);
                let member = self.operand(ip, 0);
                let value = self.get_member(ip, object, member);
                let value = self.speculate(ip, value);
                self.f.depth -= 2;
                self.push(value);
            }
            Opcode::StoreIndex => {
                let object = self.operand(ip, 2);
                let index = self.operand(ip, 1);
                let value = self.operand(ip, 0);
                self.store_index(ip, object, index, value);
                self.f.depth -= 3;
            }
            Opcode::Print | Opcode::Println => {
                let value = self.operand(ip, 0);
                let newline = u32::from(op == Opcode::Println);
                self.call_helper_checked(Helper::Print, ip, newline, &[value]);
                self.f.depth -= 1;
            }
            Opcode::List(count) => self.build(ip, Helper::List, count, count as usize),
            Opcode::Tuple(count) => self.build(ip, Helper::Tuple, count, count as usize),
            Opcode::BuildString(count) => {
                self.build(ip, Helper::BuildString, count, count as usize);
            }
            Opcode::Dict(count) => self.build(ip, Helper::Dict, count, 2 * count as usize),
            Opcode::Range => {
                let start = self.operand(ip, 0);
                let end = self.operand(ip, 1);
                let range = self.call_helper_out(Helper::Range, ip, 0, &[end, start]);
                self.f.depth -= 2;
                self.push(range);
            }
            Opcode::GetIter => {
                let value = self.operand(ip, 0);
                let iter = self.call_helper_out(Helper::GetIter, ip, 0, &[value]);
                self.f.depth -= 1;
                self.push(iter);
            }
            Opcode::Str => {
                let value = self.operand(ip, 0);
                let string = self.call_helper_out(Helper::ToStr, ip, 0, &[value]);
                self.f.depth -= 1;
                self.push(string);
            }
            Opcode::BinaryLL(op, a, b) => {
                let a = self.read_local(ip, a);
                let b = self.read_local(ip, b);
                let result = self.binary(ip, op, a, b);
                self.push(result);
            }
            Opcode::BinaryLK(op, a, k) => {
                let result = self.local_op_constant(ip, op, a, k);
                self.push(result);
            }
            Opcode::BinaryLLTo(op, a, b, dst) => {
                let a = self.read_local(ip, a);
                let b = self.read_local(ip, b);
                let result = self.binary(ip, op, a, b);
                self.write_local(ip, dst, result);
            }
            Opcode::BinaryLKTo(op, a, k, dst) => {
                let result = self.local_op_constant(ip, op, a, k);
                self.write_local(ip, dst, result);
            }
            Opcode::BinarySL(op, b) => {
                let a = self.operand(ip, 0);
                let b = self.read_local(ip, b);
                let result = self.binary(ip, op, a, b);
                self.f.depth -= 1;
                self.push(result);
            }
            Opcode::BinarySK(op, k) => {
                let a = self.operand(ip, 0);
                let b = self.constant(self.f.code.get_constant(k));
                let result = self.binary(ip, op, a, b);
                self.f.depth -= 1;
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
                let b = self.constant(self.f.code.get_constant(k));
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
                let b = self.constant(self.f.code.get_constant(k));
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
            Opcode::CallGlobal(..) | Opcode::CallMethod(..) => match self.plan_at(ip) {
                Some(plan) => self.inline_call(ip, plan, op),
                None => self.call_site(ip, op, None),
            },
            Opcode::TailCall(argc) => {
                self.tail_call(ip, argc);
                return false;
            }
            Opcode::PushExceptionHandler(_) => {
                // The handler records where the interpreter's stack ends at
                // the `try`: anything that throws exits to the interpreter
                // first, which writes the operands back there.
                self.b
                    .ins()
                    .store(TRUSTED, self.f.base, self.ctx, offset::EXIT_BASE);
                self.call_helper_checked(Helper::PushHandler, ip, self.f.depth as u32, &[]);
            }
            Opcode::PopExceptionHandler => {
                self.call_helper_checked(Helper::PopHandler, ip, 0, &[]);
            }
            // Handled by `exits_to_interpreter`.
            Opcode::Await | Opcode::Throw | Opcode::Import => {
                unreachable!("exits to the interpreter")
            }
        }
        true
    }

    /// Call `callee` with the `argc` operands below the top `above`
    /// operands as arguments (the callee itself is the top operand of
    /// `Call`). A compiled function the call site's cache holds is called
    /// directly; anything else goes through the runtime.
    fn call(&mut self, ip: usize, callee: V, argc: u32, above: usize) {
        let result = self.call_result(ip, self.f.caches[ip], callee, argc, above);
        self.push(result);
    }

    /// `call` with the call cache at `cache`, but the result is returned,
    /// not pushed.
    fn call_result(&mut self, ip: usize, cache: i64, callee: V, argc: u32, above: usize) -> V {
        let depth = self.f.an.state(ip).stack.len();
        let argc_slots = argc as usize;
        // The callee's frame starts at its arguments, and whatever the
        // callee does may need the caller's state: put it all on the stack.
        // (`CallGlobal` has done so before loading its callee.)
        if above > 0 {
            self.flush(ip, depth);
        }
        let args_offset = (depth - above - argc_slots) as i64;
        let cache = self.b.ins().iconst(I64, cache);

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
                .icmp_imm_s(IntCC::Equal, callee.tag, Value::TAG_FUNCTION as i64);
        let same = self.b.ins().icmp(IntCC::Equal, callee.payload, key);
        let hit = self.b.ins().band(is_function, same);
        let not_cached = self.b.create_block();
        self.b.ins().brif(hit, try_direct, &[], not_cached, &[]);

        self.b.switch_to_block(try_direct);
        self.direct_call(ip, cache, args_offset, args_offset, slow, merge);

        // `S(args)` of a struct without `init`, or whose `init` only sets
        // its declared fields: a new instance, made without the runtime's
        // call machinery.
        self.b.switch_to_block(not_cached);
        let construct = self.b.create_block();
        let is_def =
            self.b
                .ins()
                .icmp_imm_s(IntCC::Equal, callee.tag, Value::TAG_STRUCT_DEF as i64);
        self.b.ins().brif(is_def, construct, &[], slow, &[]);

        self.b.switch_to_block(construct);
        let def = self.b.ins().stack_addr(I64, self.scratch[0], 0);
        self.store_value_at(def, callee);
        let operands = self.operands();
        let args = self
            .b
            .ins()
            .iadd_imm_s(operands, args_offset * i64::from(VALUE_SIZE));
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
        let status = self.call_helper_with(Helper::Construct, ip, argc, [def, args, out]);
        let made = self.b.create_block();
        self.b.ins().brif(status, slow, &[], made, &[]);
        self.b.switch_to_block(made);
        let (tag, payload) = self.load_value(out);
        self.b.ins().jump(merge, &block_args([tag, payload]));

        // Through the runtime, with the arguments on top of the stack.
        self.b.switch_to_block(slow);
        let len = self.b.ins().iadd_imm_s(self.f.base, (depth - above) as i64);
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
        self.f.depth = depth - above - argc_slots;
        result
    }

    /// A collection of the top `slots` operands, built by `helper`.
    fn build(&mut self, ip: usize, helper: Helper, immediate: u32, slots: usize) {
        let state = self.f.an.state(ip).clone();
        let first = self.f.depth - slots;
        let operands = self.operands();
        for (index, &kind) in state
            .stack
            .iter()
            .enumerate()
            .take(self.f.depth)
            .skip(first)
        {
            let value = self.read_vars(self.operand_vars(index), kind);
            self.store_value(operands, index, value);
        }
        let items = self
            .b
            .ins()
            .iadd_imm_s(operands, first as i64 * i64::from(VALUE_SIZE));
        let unused = self.b.ins().stack_addr(I64, self.scratch[1], 0);
        let out = self.b.ins().stack_addr(I64, self.scratch[2], 0);
        let status = self.call_helper_with(helper, ip, immediate, [items, unused, out]);
        self.exit_unless_zero(ip, status);
        let value = V {
            tag: self.b.ins().load(I64, TRUSTED, out, 0),
            payload: self.b.ins().load(I64, TRUSTED, out, 8),
            ty: Ty::Any,
        };
        self.f.depth = first;
        self.push(value);
    }

    /// `return callee(args)`. A call of the running function itself reuses
    /// the frame: the arguments become its locals and the code starts over,
    /// a loop. Any other callee is called as usual, and what it returns
    /// returned, unless the stack is deep: then the interpreter makes the
    /// call in the running frame's place, so that a chain of tail calls
    /// (mutual recursion) runs in bounded space.
    fn tail_call(&mut self, ip: usize, argc: u32) {
        let callee = self.operand(ip, 0);
        let generic = self.b.create_block();
        if argc as usize == self.f.arity && !captures_locals(self.f.code.opcodes(), self.f.an) {
            self.tail_call_self(ip, callee, argc as usize, generic);
        } else {
            self.b.ins().jump(generic, &[]);
        }
        self.b.switch_to_block(generic);
        let deep = self.b.ins().icmp_imm_s(
            IntCC::UnsignedGreaterThan,
            self.f.base,
            TAIL_CALL_STACK_LIMIT as i64,
        );
        let exit = self.exit(ip);
        let call = self.b.create_block();
        self.b.ins().brif(deep, exit, &[], call, &[]);
        self.b.switch_to_block(call);
        let cache = self.f.caches[ip] + CALL_CACHE_SIZE;
        let result = self.call_result(ip, cache, callee, argc, 1);
        self.return_value(result);
    }

    /// The part of `tail_call` that restarts the code when `callee` is the
    /// running function, going to `generic` otherwise.
    fn tail_call_self(&mut self, ip: usize, callee: V, argc: usize, generic: Block) {
        let args: Vec<V> = (0..argc)
            .map(|index| self.operand(ip, argc - index))
            .collect();
        let cache = self.b.ins().iconst(I64, self.f.caches[ip]);
        let check = self.b.create_block();
        let fast = self.b.create_block();

        // The cache holds the function once the runtime has seen it is this
        // one, with the same globals.
        let key = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KEY);
        let is_function =
            self.b
                .ins()
                .icmp_imm_s(IntCC::Equal, callee.tag, Value::TAG_FUNCTION as i64);
        let same = self.b.ins().icmp(IntCC::Equal, callee.payload, key);
        let hit = self.b.ins().band(is_function, same);
        let same_globals = self.same_globals(cache);
        let hit = self.b.ins().band(hit, same_globals);
        self.b.ins().brif(hit, fast, &[], check, &[]);

        self.b.switch_to_block(check);
        let callee_slot = self.b.ins().stack_addr(I64, self.scratch[0], 0);
        self.b.ins().store(TRUSTED, callee.tag, callee_slot, 0);
        self.b.ins().store(TRUSTED, callee.payload, callee_slot, 8);
        let code = self.b.ins().iconst(I64, self.f.code.identity as i64);
        let status = self.call_helper_with(
            Helper::TailSelf,
            ip,
            argc as u32,
            [callee_slot, cache, code],
        );
        let reusable = self.b.ins().icmp_imm_s(IntCC::Equal, status, 0);
        let same_globals = self.same_globals(cache);
        let reusable = self.b.ins().band(reusable, same_globals);
        self.b.ins().brif(reusable, fast, &[], generic, &[]);

        // The arguments must have the types the code starts with.
        self.b.switch_to_block(fast);
        let start = self.f.an.state(0).clone();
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
                .icmp_imm_s(IntCC::Equal, arg.tag, expected as i64);
            ok = Some(match ok {
                Some(previous) => self.b.ins().band(previous, matches),
                None => matches,
            });
        }
        let restart = self.b.create_block();
        match ok {
            Some(ok) => {
                self.b.ins().brif(ok, restart, &[], generic, &[]);
            }
            None => {
                self.b.ins().jump(restart, &[]);
            }
        }
        self.b.switch_to_block(restart);
        for slot in 0..self.f.frame_size {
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
        let args_start = self.b.ins().iadd_imm_s(self.f.base, args_offset);
        let stack_pointer = self.b.ins().iadd_imm_s(self.f.base, stack_pointer_offset);
        let frame = CalleeFrame {
            args_start,
            stack_pointer,
            result_slot: None,
        };
        self.direct_call_at(ip, cache, frame, slow, merge);
    }

    /// [`Self::direct_call`] with the frame's stack indices.
    fn direct_call_at(
        &mut self,
        ip: usize,
        cache: IrValue,
        frame: CalleeFrame,
        slow: Block,
        merge: Block,
    ) {
        let CalleeFrame {
            args_start,
            stack_pointer,
            result_slot,
        } = frame;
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
            .imul_imm_s(pending_len, i64::from(offset::PENDING_SIZE));
        let record = self.b.ins().iadd(pending, record_offset);
        let function = self
            .b
            .ins()
            .load(I64, TRUSTED, cache, offset::CACHE_FUNCTION);
        self.b
            .ins()
            .store(TRUSTED, function, record, offset::PENDING_FUNCTION);
        let return_ip = self
            .b
            .ins()
            .iconst(I64, pending_return(ip + 1, result_slot) as i64);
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
        let pushed = self.b.ins().iadd_imm_s(pending_len, 1);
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
        let globals = self
            .b
            .ins()
            .load(I64, TRUSTED, cache, offset::CACHE_GLOBALS);
        let call = self.b.ins().call_indirect(
            self.native_sig,
            entry,
            &[self.ctx, args_start, callee_base, zero, globals],
        );
        let status = self.b.inst_results(call)[0];
        self.reload_addresses();
        let is_return = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, Status::Return as i64);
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
        self.b.ins().jump(merge, &block_args([tag, payload]));

        // The callee's arguments did not have the types it was compiled
        // for (nothing ran): call it through the runtime. Anything else
        // stops every native frame.
        self.b.switch_to_block(not_returned);
        let guard_failed =
            self.b
                .ins()
                .icmp_imm_s(IntCC::Equal, status, Status::GuardFailed as i64);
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
            .icmp_imm_s(IntCC::Equal, status, Status::Exit as i64);
        let unwind = self.b.ins().iconst(I32, Status::Unwind as i64);
        let outward = self.b.ins().select(exited, unwind, status);
        self.b.ins().return_(&[outward]);
    }

    /// `object.name(args)`. A method of a struct whose definition the call
    /// site's cache holds is called directly when compiled; anything else
    /// goes through the runtime, which fills the cache.
    fn call_method(&mut self, ip: usize, name: u32, argc: u32) {
        let depth = self.f.an.state(ip).stack.len();
        let argc_slots = argc as usize;
        self.flush(ip, depth);
        let receiver = self.operand(ip, argc_slots);
        let merge = self.value_block();
        let method = self
            .f
            .code
            .methods
            .find(self.f.code.get_constant(name), argc);
        if let Some(method) = method.filter(|_| self.heap.is_some())
            && Self::may_be_object(receiver.ty)
        {
            let generic = self.b.create_block();
            self.list_method(ip, method, receiver, generic, merge);
            self.b.switch_to_block(generic);
        }
        let cache = self.b.ins().iconst(I64, self.f.caches[ip]);
        let name = self.constant(self.f.code.get_constant(name));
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

        // The receiver's struct definition decides the method.
        let is_def =
            self.b
                .ins()
                .icmp_imm_s(IntCC::Equal, receiver.tag, Value::TAG_STRUCT_DEF as i64);
        self.b.ins().brif(is_def, static_call, &[], not_static, &[]);
        self.b.switch_to_block(static_call);
        let kind = self.b.ins().iconst(I64, CallKind::Static as i64);
        self.b
            .ins()
            .jump(compare, &block_args([receiver.payload, kind]));

        self.b.switch_to_block(not_static);
        let is_instance =
            self.b
                .ins()
                .icmp_imm_s(IntCC::Equal, receiver.tag, Value::TAG_STRUCT_INST as i64);
        let builtin = self.b.create_block();
        let other = match self.heap {
            Some(_) => self.b.create_block(),
            None => builtin,
        };
        self.b
            .ins()
            .brif(is_instance, instance_call, &[], other, &[]);
        if let Some(layout) = self.heap {
            // A module's function, if the slot the cache names still holds
            // the function it called. Anything else, such as a native
            // function, goes the built-in way.
            self.b.switch_to_block(other);
            let is_module =
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, receiver.tag, Value::TAG_MODULE as i64);
            self.continue_if(is_module, builtin);
            let key = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KEY);
            let cached_kind = self.b.ins().load(I64, TRUSTED, cache, offset::CACHE_KIND);
            let same_module = self.b.ins().icmp(IntCC::Equal, receiver.payload, key);
            let is_member =
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, cached_kind, CallKind::Module as i64);
            let hit = self.b.ins().band(same_module, is_member);
            self.continue_if(hit, builtin);
            let values = self
                .b
                .ins()
                .load(I64, TRUSTED, cache, offset::CACHE_MEMBER_VALUES);
            let slot = self
                .b
                .ins()
                .load(I64, TRUSTED, cache, offset::CACHE_MEMBER_SLOT);
            let lists = self
                .b
                .ins()
                .load(I64, table_memory(), self.ctx, offset::LISTS);
            let items = self.arena_object(
                lists,
                layout.sequences,
                layout.sequence_entry,
                values,
                builtin,
            );
            let address = self.element(items, slot, builtin);
            let tag = self.b.ins().load(I64, heap_memory(), address, 0);
            let payload = self.b.ins().load(I64, heap_memory(), address, 8);
            let function = self
                .b
                .ins()
                .load(I64, TRUSTED, cache, offset::CACHE_MEMBER_FUNCTION);
            let is_function =
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, tag, Value::TAG_FUNCTION as i64);
            let same_function = self.b.ins().icmp(IntCC::Equal, payload, function);
            let same = self.b.ins().band(is_function, same_function);
            self.continue_if(same, builtin);
            // The module goes when it returns, as a definition does.
            let object_offset = (depth - argc_slots - 1) as i64;
            let frame = CalleeFrame {
                args_start: self.b.ins().iadd_imm_s(self.f.base, object_offset + 1),
                stack_pointer: self.b.ins().iadd_imm_s(self.f.base, object_offset),
                result_slot: None,
            };
            self.direct_call_at(ip, cache, frame, slow, merge);
        }

        // A list's, string's or dict's method runs no program code: no frames.
        self.b.switch_to_block(builtin);
        let operands = self.operands();
        let object = self.b.ins().iadd_imm_s(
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
        self.b.ins().jump(merge, &block_args([tag, payload]));
        self.b.switch_to_block(not_done);
        let other = self.b.ins().icmp_imm_s(IntCC::Equal, status, 1);
        let exit = self.exit(ip);
        self.b.ins().brif(other, slow, &[], exit, &[]);

        self.b.switch_to_block(instance_call);
        let def = match self.heap {
            Some(_) => {
                let instance = self.instance(receiver, slow);
                self.b
                    .ins()
                    .load(I64, TRUSTED, instance, structs::layout::DEFINITION)
            }
            None => {
                // (Scratch slot 0 holds the name.)
                let receiver_slot = self.b.ins().stack_addr(I64, self.scratch[1], 0);
                self.store_value_at(receiver_slot, receiver);
                let status = self.call_helper_with(
                    Helper::StructDefOf,
                    ip,
                    0,
                    [receiver_slot, receiver_slot, out],
                );
                self.continue_if_zero(status, slow);
                self.b.ins().load(I64, TRUSTED, out, 8)
            }
        };
        let kind = self.b.ins().iconst(I64, CallKind::Instance as i64);
        self.b.ins().jump(compare, &block_args([def, kind]));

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
            .icmp_imm_s(IntCC::Equal, kind, CallKind::Instance as i64);
        let args = self.b.ins().iadd_imm_s(self.f.base, object_offset + 1);
        let object = self.b.ins().iadd_imm_s(self.f.base, object_offset);
        let args_start = self.b.ins().select(is_instance, object, args);
        let frame = CalleeFrame {
            args_start,
            stack_pointer: object,
            result_slot: None,
        };
        self.direct_call_at(ip, cache, frame, slow, merge);

        // Through the runtime.
        self.b.switch_to_block(slow);
        let len = self.b.ins().iadd_imm_s(self.f.base, depth as i64);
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
        self.f.depth = depth - argc_slots - 1;
        self.push(result);
    }

    /// A built-in list method done in place, going to `merge` with its
    /// result, or to `generic` when the receiver is not a list (or a full
    /// one, to push, or an empty one, to pop).
    fn list_method(
        &mut self,
        ip: usize,
        method: ListMethod,
        receiver: V,
        generic: Block,
        merge: Block,
    ) {
        let layout = self.heap.expect("heap layout");
        let is_list = self.has_tag(receiver, Value::TAG_LIST);
        let lists = self
            .b
            .ins()
            .load(I64, table_memory(), self.ctx, offset::LISTS);
        match method {
            ListMethod::Len => {
                let is_tuple = self.has_tag(receiver, Value::TAG_TUPLE);
                let sequence = self.b.ins().bor(is_list, is_tuple);
                self.continue_if(sequence, generic);
                let tuples = self
                    .b
                    .ins()
                    .load(I64, table_memory(), self.ctx, offset::TUPLES);
                let arena = self.b.ins().select(is_list, lists, tuples);
                let items = self.arena_object(
                    arena,
                    layout.sequences,
                    layout.sequence_entry,
                    receiver.payload,
                    generic,
                );
                let len = self
                    .b
                    .ins()
                    .load(I64, heap_memory(), items, layout.values.len);
                let tag = self.b.ins().iconst(I64, Value::TAG_INT as i64);
                self.b.ins().jump(merge, &block_args([tag, len]));
            }
            ListMethod::Push => {
                let value = self.operand(ip, 0);
                self.continue_if(is_list, generic);
                let items = self.arena_object(
                    lists,
                    layout.sequences,
                    layout.sequence_entry,
                    receiver.payload,
                    generic,
                );
                self.check_writable(items, layout.sequence_entry, generic);
                let values = layout.values;
                let len = self.b.ins().load(I64, heap_memory(), items, values.len);
                let capacity = self.b.ins().load(I64, heap_memory(), items, values.cap);
                let room = self.b.ins().icmp(IntCC::UnsignedLessThan, len, capacity);
                self.continue_if(room, generic);
                let data = self.b.ins().load(I64, heap_memory(), items, values.ptr);
                let offset = self.b.ins().imul_imm_s(len, i64::from(VALUE_SIZE));
                let slot = self.b.ins().iadd(data, offset);
                self.store_value_at(slot, value);
                let new_len = self.b.ins().iadd_imm_s(len, 1);
                self.b
                    .ins()
                    .store(heap_memory(), new_len, items, values.len);
                let tag = self.b.ins().iconst(I64, Value::TAG_VOID as i64);
                let payload = self.b.ins().iconst(I64, 0);
                self.b.ins().jump(merge, &block_args([tag, payload]));
            }
            ListMethod::Pop => {
                self.continue_if(is_list, generic);
                let items = self.arena_object(
                    lists,
                    layout.sequences,
                    layout.sequence_entry,
                    receiver.payload,
                    generic,
                );
                self.check_writable(items, layout.sequence_entry, generic);
                let values = layout.values;
                let len = self.b.ins().load(I64, heap_memory(), items, values.len);
                // Popping an empty list is an error the runtime reports.
                let nonempty = self.b.ins().icmp_imm_s(IntCC::NotEqual, len, 0);
                self.continue_if(nonempty, generic);
                let new_len = self.b.ins().iadd_imm_s(len, -1);
                let data = self.b.ins().load(I64, heap_memory(), items, values.ptr);
                let offset = self.b.ins().imul_imm_s(new_len, i64::from(VALUE_SIZE));
                let slot = self.b.ins().iadd(data, offset);
                let tag = self.b.ins().load(I64, heap_memory(), slot, 0);
                let payload = self.b.ins().load(I64, heap_memory(), slot, 8);
                self.b
                    .ins()
                    .store(heap_memory(), new_len, items, values.len);
                self.b.ins().jump(merge, &block_args([tag, payload]));
            }
            ListMethod::IsEmpty => {
                self.continue_if(is_list, generic);
                let items = self.arena_object(
                    lists,
                    layout.sequences,
                    layout.sequence_entry,
                    receiver.payload,
                    generic,
                );
                let len = self
                    .b
                    .ins()
                    .load(I64, heap_memory(), items, layout.values.len);
                let empty = self.b.ins().icmp_imm_s(IntCC::Equal, len, 0);
                let payload = self.b.ins().uextend(I64, empty);
                let tag = self.b.ins().iconst(I64, Value::TAG_BOOL as i64);
                self.b.ins().jump(merge, &block_args([tag, payload]));
            }
        }
    }

    /// `IterNext` on a list or tuple, in place: go to `got` with the item at
    /// the index in local `index`, advancing it, or to `done` past the end;
    /// to `other` for anything else.
    fn sequence_next(
        &mut self,
        ip: usize,
        sequence: V,
        index: u32,
        got: Block,
        done: Block,
        other: Block,
    ) {
        let layout = self.heap.expect("heap layout");
        let position = self.read_local(ip, index);
        if position.ty != Ty::Int {
            let is_int = self.has_tag(position, Value::TAG_INT);
            self.continue_if(is_int, other);
        }
        let is_list = self.has_tag(sequence, Value::TAG_LIST);
        let is_tuple = self.has_tag(sequence, Value::TAG_TUPLE);
        let is_sequence = self.b.ins().bor(is_list, is_tuple);
        self.continue_if(is_sequence, other);
        let lists = self
            .b
            .ins()
            .load(I64, table_memory(), self.ctx, offset::LISTS);
        let tuples = self
            .b
            .ins()
            .load(I64, table_memory(), self.ctx, offset::TUPLES);
        let arena = self.b.ins().select(is_list, lists, tuples);
        let items = self.arena_object(
            arena,
            layout.sequences,
            layout.sequence_entry,
            sequence.payload,
            other,
        );
        let len = self
            .b
            .ins()
            .load(I64, heap_memory(), items, layout.values.len);
        // The index starts at 0 and only grows, so it is never negative.
        let in_bounds = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThan, position.payload, len);
        self.continue_if(in_bounds, done);
        let data = self
            .b
            .ins()
            .load(I64, heap_memory(), items, layout.values.ptr);
        let offset = self
            .b
            .ins()
            .imul_imm_s(position.payload, i64::from(VALUE_SIZE));
        let slot = self.b.ins().iadd(data, offset);
        let tag = self.b.ins().load(I64, heap_memory(), slot, 0);
        let payload = self.b.ins().load(I64, heap_memory(), slot, 8);
        let advanced = self.b.ins().iadd_imm_s(position.payload, 1);
        let advanced = self.int(advanced);
        self.write_local(ip, index, advanced);
        self.b.ins().jump(got, &block_args([tag, payload]));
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
        self.b.ins().jump(merge, &block_args([tag, payload]));
    }

    fn return_value(&mut self, value: V) {
        if let Some(inlined) = self.f.inlined {
            self.b
                .ins()
                .jump(inlined.returned, &block_args([value.tag, value.payload]));
            return;
        }
        self.b
            .ins()
            .store(TRUSTED, value.tag, self.ctx, offset::RESULT);
        self.b
            .ins()
            .store(TRUSTED, value.payload, self.ctx, offset::RESULT + 8);
        let status = self.b.ins().iconst(I32, Status::Return as i64);
        self.b.ins().return_(&[status]);
    }

    /// Whether the function the call cache `cache` holds has the frame's
    /// globals (`i8`).
    fn same_globals(&mut self, cache: IrValue) -> IrValue {
        let globals = self
            .b
            .ins()
            .load(I64, TRUSTED, cache, offset::CACHE_GLOBALS);
        self.b.ins().icmp(IntCC::Equal, globals, self.globals)
    }

    /// The address of global `index` of the frame: in the VM's globals, or
    /// in the list of its module's values. To `slow` if it has none yet, or,
    /// to `write` it, if the runtime must (see [`Self::check_writable`]).
    fn global_address(&mut self, index: u32, write: bool, slow: Block) -> IrValue {
        let own = self.b.create_block();
        let module = self.b.create_block();
        let found = self.b.create_block();
        self.b.append_block_param(found, I64);
        self.b.ins().brif(self.globals, module, &[], own, &[]);

        self.b.switch_to_block(own);
        let len = self
            .b
            .ins()
            .load(I64, TRUSTED, self.ctx, offset::GLOBALS_LEN);
        let in_bounds = self
            .b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, len, i64::from(index));
        self.continue_if(in_bounds, slow);
        let globals = self.b.ins().load(I64, TRUSTED, self.ctx, offset::GLOBALS);
        let address = self
            .b
            .ins()
            .iadd_imm_s(globals, i64::from(index) * i64::from(VALUE_SIZE));
        self.b.ins().jump(found, &block_args([address]));

        self.b.switch_to_block(module);
        match self.heap {
            Some(layout) => {
                let key = self.b.ins().iadd_imm_s(self.globals, -1);
                let lists = self
                    .b
                    .ins()
                    .load(I64, table_memory(), self.ctx, offset::LISTS);
                let items =
                    self.arena_object(lists, layout.sequences, layout.sequence_entry, key, slow);
                if write {
                    self.check_writable(items, layout.sequence_entry, slow);
                }
                let index = self.b.ins().iconst(I64, i64::from(index));
                let address = self.element(items, index, slow);
                self.b.ins().jump(found, &block_args([address]));
            }
            None => {
                self.b.ins().jump(slow, &[]);
            }
        }

        self.b.switch_to_block(found);
        self.b.block_params(found)[0]
    }

    fn load_global(&mut self, ip: usize, index: u32) {
        let value = self.global_value(ip, index);
        let value = self.speculate(ip, value);
        self.push(value);
    }

    /// `value`, which instruction `ip` read, with the type the code assumes
    /// it has (see `analysis::speculated`), checked: if it has another, the
    /// guess is counted as wrong and the interpreter runs the instruction.
    /// The instruction's operands must still be in place.
    fn speculate(&mut self, ip: usize, value: V) -> V {
        let Some(ty) = super::analysis::speculated(&self.f.code.view(), ip) else {
            return value;
        };
        if value.ty == ty {
            return value;
        }
        let tag = ty.tag().expect("a guessed type has a tag");
        let matches = self.b.ins().icmp_imm_s(IntCC::Equal, value.tag, tag as i64);
        let wrong = self.b.create_block();
        let right = self.b.create_block();
        self.b.ins().brif(matches, right, &[], wrong, &[]);

        self.b.switch_to_block(wrong);
        let counter = self.b.ins().iconst(I64, self.misspeculations);
        let count = self.b.ins().load(I32, TRUSTED, counter, 0);
        let count = self.b.ins().iadd_imm_s(count, 1);
        self.b.ins().store(TRUSTED, count, counter, 0);
        let exit = self.exit(ip);
        self.b.ins().jump(exit, &[]);

        self.b.switch_to_block(right);
        V { ty, ..value }
    }

    fn global_value(&mut self, ip: usize, index: u32) -> V {
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        self.b.append_block_param(merge, I64);

        let address = self.global_address(index, false, slow);
        let tag = self.b.ins().load(I64, TRUSTED, address, 0);
        let payload = self.b.ins().load(I64, TRUSTED, address, 8);
        self.b.ins().jump(merge, &block_args([tag, payload]));

        self.b.switch_to_block(slow);
        let value = self.call_helper_out(Helper::LoadGlobal, ip, index, &[]);
        self.b
            .ins()
            .jump(merge, &block_args([value.tag, value.payload]));

        self.b.switch_to_block(merge);
        V {
            tag: self.b.block_params(merge)[0],
            payload: self.b.block_params(merge)[1],
            ty: Ty::Any,
        }
    }

    fn store_global(&mut self, ip: usize, index: u32) {
        let value = self.operand(ip, 0);
        let slow = self.b.create_block();
        let merge = self.b.create_block();

        let address = self.global_address(index, true, slow);
        self.store_value_at(address, value);
        self.b.ins().jump(merge, &[]);

        self.b.switch_to_block(slow);
        self.call_helper_checked(Helper::StoreGlobal, ip, index, &[value]);
        self.b.ins().jump(merge, &[]);

        self.b.switch_to_block(merge);
        self.f.depth -= 1;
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

/// The address of each call site's (first) cache, by instruction (0
/// elsewhere).
fn cache_addresses(code: &CodeImage, first: i64) -> Vec<i64> {
    let mut next = first;
    code.opcodes()
        .iter()
        .map(|&op| match caches_at(op) {
            0 => 0,
            count => {
                let address = next;
                next += count as i64 * CALL_CACHE_SIZE;
                address
            }
        })
        .collect()
}

/// The stack index past which a frame's tail calls of other functions are
/// made by the interpreter, in the frame's place (see `tail_call`).
const TAIL_CALL_STACK_LIMIT: usize = 1 << 14;

const CALL_CACHE_SIZE: i64 = std::mem::size_of::<CallCache>() as i64;
