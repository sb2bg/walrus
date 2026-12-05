//! Cranelift JIT compiler for hot integer range loops.
//!
//! The compiler recognises a small family of `for i in start..end` loops whose
//! bodies only accumulate into an integer local and/or print the loop index:
//!
//! - `acc += i` (optionally with `print(i)` / `println(i)`)
//! - `acc += 1` (`IncrementLocal`)
//! - `print(i)` / `println(i)` alone
//! - an empty body
//!
//! Compiled loops keep the interpreter's semantics exactly. In particular,
//! integer overflow is not wrapped: a compiled loop stops *before* the
//! iteration whose accumulation would overflow and hands that iteration back
//! to the interpreter, which then raises the overflow error itself.

#![cfg(feature = "jit")]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, FuncRef, InstBuilder, MemFlags, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{self as codegen};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use log::debug;
use rustc_hash::{FxHashMap, FxHashSet};

use super::hotspot::CodeLocation;
use crate::vm::instruction_set::InstructionSet;
use crate::vm::opcode::{BinaryOp, Opcode};

/// Signature of a compiled loop: `(start, end, *acc) -> stopped_at`.
///
/// The accumulator is read from and written back through the pointer. The
/// return value is the index the loop stopped at: `end` when it completed, or
/// the index of the iteration that would overflow.
type RangeLoopFn = unsafe extern "C" fn(i64, i64, *mut i64) -> i64;

extern "C" fn jit_print_int(value: i64) {
    print!("{value}");
}

extern "C" fn jit_println_int(value: i64) {
    println!("{value}");
}

/// Why a loop could not be compiled.
#[derive(Debug, Clone)]
pub enum JitError {
    /// The loop body contains an operation the compiler does not handle.
    UnsupportedOperation(String),
    /// Cranelift failed to compile the generated code.
    CompilationFailed(String),
    /// The bytecode does not have the shape of a supported loop.
    NotJitCompatible(String),
}

impl std::fmt::Display for JitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JitError::UnsupportedOperation(op) => write!(f, "Unsupported operation: {op}"),
            JitError::CompilationFailed(msg) => write!(f, "Compilation failed: {msg}"),
            JitError::NotJitCompatible(reason) => write!(f, "Not JIT compatible: {reason}"),
        }
    }
}

pub type JitResult<T> = Result<T, JitError>;

/// A natively compiled range loop.
#[derive(Debug)]
pub struct CompiledLoop {
    func_ptr: *const u8,
    /// The local the loop body accumulates into, relative to the frame pointer.
    pub accumulator_local: Option<u32>,
    /// The local holding the visible loop variable, relative to the frame pointer.
    pub loop_var_local: u32,
}

impl CompiledLoop {
    /// Run the loop from `start` to `end`. Returns the index it stopped at;
    /// see [`RangeLoopFn`].
    pub fn run(&self, start: i64, end: i64, accumulator: &mut i64) -> i64 {
        // SAFETY: `func_ptr` was produced by `JitCompiler::compile_range_loop`
        // for exactly the `RangeLoopFn` signature, and the module that owns
        // the code lives as long as the compiler that hands out `&self`.
        unsafe {
            let function: RangeLoopFn = std::mem::transmute(self.func_ptr);
            function(start, end, accumulator)
        }
    }
}

/// Compiles hot loops and caches the results by code location.
pub struct JitCompiler {
    module: JITModule,
    ctx: codegen::Context,
    compiled: FxHashMap<CodeLocation, CompiledLoop>,
    /// Loops that failed to compile; they are not retried.
    rejected: FxHashSet<CodeLocation>,
    print_int_id: FuncId,
    println_int_id: FuncId,
}

impl JitCompiler {
    pub fn new() -> JitResult<Self> {
        let failed = |what: &str, err: &dyn std::fmt::Display| {
            JitError::CompilationFailed(format!("{what}: {err}"))
        };

        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", "speed")
            .map_err(|e| failed("failed to set opt_level", &e))?;
        let isa = cranelift_native::builder()
            .map_err(|e| failed("failed to create ISA builder", &e))?
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| failed("failed to create ISA", &e))?;

        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        builder.symbol("jit_print_int", jit_print_int as *const u8);
        builder.symbol("jit_println_int", jit_println_int as *const u8);
        let mut module = JITModule::new(builder);

        let mut print_sig = module.make_signature();
        print_sig.params.push(AbiParam::new(types::I64));
        let print_int_id = module
            .declare_function("jit_print_int", Linkage::Import, &print_sig)
            .map_err(|e| failed("failed to declare jit_print_int", &e))?;
        let println_int_id = module
            .declare_function("jit_println_int", Linkage::Import, &print_sig)
            .map_err(|e| failed("failed to declare jit_println_int", &e))?;

        Ok(Self {
            module,
            ctx: codegen::Context::new(),
            compiled: FxHashMap::default(),
            rejected: FxHashSet::default(),
            print_int_id,
            println_int_id,
        })
    }

    pub fn compiled_loop(&self, location: CodeLocation) -> Option<&CompiledLoop> {
        self.compiled.get(&location)
    }

    /// Whether compiling the loop at `location` already failed.
    pub fn is_rejected(&self, location: CodeLocation) -> bool {
        self.rejected.contains(&location)
    }

    /// Compile the range loop whose `ForRangeNext` header is at
    /// `location.ip` in `code`. Failures are remembered.
    pub fn compile_range_loop(
        &mut self,
        code: &InstructionSet,
        location: CodeLocation,
    ) -> JitResult<&CompiledLoop> {
        if !self.compiled.contains_key(&location) {
            match self.compile_uncached(code, location) {
                Ok(compiled) => {
                    debug!("JIT: compiled loop at {location}");
                    self.compiled.insert(location, compiled);
                }
                Err(err) => {
                    debug!("JIT: cannot compile loop at {location}: {err}");
                    self.rejected.insert(location);
                    return Err(err);
                }
            }
        }
        Ok(&self.compiled[&location])
    }

    fn compile_uncached(
        &mut self,
        code: &InstructionSet,
        location: CodeLocation,
    ) -> JitResult<CompiledLoop> {
        let analysis = analyze_range_loop(code, location.ip())?;
        let failed = |what: &str, err: &dyn std::fmt::Display| {
            JitError::CompilationFailed(format!("{what}: {err}"))
        };

        self.ctx = codegen::Context::new();
        let pointer_type = self.module.target_config().pointer_type();
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(types::I64)); // start
        sig.params.push(AbiParam::new(types::I64)); // end
        sig.params.push(AbiParam::new(pointer_type)); // accumulator
        sig.returns.push(AbiParam::new(types::I64)); // stopped at

        let func_id = self
            .module
            .declare_anonymous_function(&sig)
            .map_err(|e| failed("failed to declare function", &e))?;
        self.ctx.func.signature = sig;

        let print = match analysis.print {
            Some(Opcode::Print) => Some(
                self.module
                    .declare_func_in_func(self.print_int_id, &mut self.ctx.func),
            ),
            Some(_) => Some(
                self.module
                    .declare_func_in_func(self.println_int_id, &mut self.ctx.func),
            ),
            None => None,
        };

        let mut func_ctx = FunctionBuilderContext::new();
        build_loop(
            FunctionBuilder::new(&mut self.ctx.func, &mut func_ctx),
            &analysis,
            print,
        );

        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| failed("failed to define function", &e))?;
        self.module
            .finalize_definitions()
            .map_err(|e| failed("failed to finalize", &e))?;

        Ok(CompiledLoop {
            func_ptr: self.module.get_finalized_function(func_id),
            accumulator_local: analysis.accumulator.map(|(local, _)| local),
            loop_var_local: analysis.loop_var_local,
        })
    }

    pub fn stats(&self) -> JitStats {
        JitStats {
            compiled_loops: self.compiled.len(),
            rejected_loops: self.rejected.len(),
        }
    }
}

/// Emit the IR for a compiled loop:
///
/// ```text
/// entry(start, end, acc_ptr): jump header(start, load acc_ptr)
/// header(i, acc):             brif i < end, body, exit(i, acc)
/// body:                       new_acc, overflow = acc + step
///                             brif overflow, exit(i, acc), rest
/// rest:                       print(i); jump header(i + 1, new_acc)
/// exit(stop, acc):            store acc, acc_ptr; return stop
/// ```
fn build_loop(mut builder: FunctionBuilder, analysis: &LoopAnalysis, print: Option<FuncRef>) {
    let entry = builder.create_block();
    let header = builder.create_block();
    let body = builder.create_block();
    let rest = builder.create_block();
    let exit = builder.create_block();

    builder.append_block_params_for_function_params(entry);
    builder.append_block_param(header, types::I64); // i
    builder.append_block_param(header, types::I64); // acc
    builder.append_block_param(exit, types::I64); // stopped at
    builder.append_block_param(exit, types::I64); // acc

    builder.switch_to_block(entry);
    let params = builder.block_params(entry).to_vec();
    let (start, end, acc_ptr) = (params[0], params[1], params[2]);
    let initial = builder
        .ins()
        .load(types::I64, MemFlags::trusted(), acc_ptr, 0);
    builder.ins().jump(header, &[start, initial]);

    builder.switch_to_block(header);
    let i = builder.block_params(header)[0];
    let acc = builder.block_params(header)[1];
    let in_range = builder.ins().icmp(IntCC::SignedLessThan, i, end);
    builder.ins().brif(in_range, body, &[], exit, &[i, acc]);

    builder.switch_to_block(body);
    let new_acc = match analysis.accumulator {
        Some((_, step)) => {
            let addend = match step {
                Step::Index => i,
                Step::One => builder.ins().iconst(types::I64, 1),
            };
            let (sum, overflow) = builder.ins().sadd_overflow(acc, addend);
            builder.ins().brif(overflow, exit, &[i, acc], rest, &[]);
            sum
        }
        None => {
            builder.ins().jump(rest, &[]);
            acc
        }
    };

    builder.switch_to_block(rest);
    if let Some(print) = print {
        builder.ins().call(print, &[i]);
    }
    // `i < end <= i64::MAX`, so `i + 1` cannot overflow.
    let next = builder.ins().iadd_imm(i, 1);
    builder.ins().jump(header, &[next, new_acc]);

    builder.switch_to_block(exit);
    let stopped_at = builder.block_params(exit)[0];
    let final_acc = builder.block_params(exit)[1];
    builder
        .ins()
        .store(MemFlags::trusted(), final_acc, acc_ptr, 0);
    builder.ins().return_(&[stopped_at]);

    builder.seal_all_blocks();
    builder.finalize();
}

/// What the accumulator gains on each iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Index,
    One,
}

/// The recognised shape of a loop body.
#[derive(Debug)]
struct LoopAnalysis {
    loop_var_local: u32,
    /// The accumulator local and what it gains per iteration.
    accumulator: Option<(u32, Step)>,
    /// `Print` or `Println` of the loop variable.
    print: Option<Opcode>,
}

/// Match the loop at `header_ip` against the supported shapes.
///
/// A range loop compiles to:
///
/// ```text
/// header:   ForRangeStep(exit, counter, loop_var)
///           ...body...
///           ForRangeLoop(header + 1, counter, loop_var)
/// exit:
/// ```
///
/// The unfused header `ForRangeNext(exit, counter), StoreAt(loop_var)` and
/// the unrotated back edge `Jump(header)` are accepted too.
fn analyze_range_loop(code: &InstructionSet, header_ip: usize) -> JitResult<LoopAnalysis> {
    let ops = code.opcodes();
    let not_compatible = |reason: String| Err(JitError::NotJitCompatible(reason));

    let (exit, loop_var_local, body_start) = match ops.get(header_ip..) {
        Some([Opcode::ForRangeStep(exit, _, var), ..]) => (*exit, *var, header_ip + 1),
        Some([Opcode::ForRangeNext(exit, _), Opcode::StoreAt(var), ..]) => {
            (*exit, *var, header_ip + 2)
        }
        _ => return not_compatible(format!("no range loop header at IP {header_ip}")),
    };
    let exit_ip = exit as usize;
    if exit_ip <= body_start || exit_ip > ops.len() {
        return not_compatible(format!("invalid loop range {header_ip}..{exit_ip}"));
    }
    let back_edge = exit_ip - 1;
    let rotated = matches!(
        ops[back_edge],
        Opcode::ForRangeLoop(body, _, var) if body as usize == body_start && var == loop_var_local
    );
    if !rotated && ops[back_edge] != Opcode::Jump(header_ip as u32) {
        return not_compatible(format!("loop at IP {header_ip} has no back edge"));
    }

    let mut analysis = LoopAnalysis {
        loop_var_local,
        accumulator: None,
        print: None,
    };
    let body = &ops[body_start..back_edge];
    let mut rest = body;
    while !rest.is_empty() {
        rest = match rest {
            // print(i) / println(i)
            [load, print @ (Opcode::Print | Opcode::Println), tail @ ..]
                if load_local_index(*load) == Some(loop_var_local) =>
            {
                if analysis.print.replace(*print).is_some() {
                    return not_compatible("more than one print".into());
                }
                tail
            }
            // acc += 1
            [Opcode::IncrementLocal(acc), tail @ ..] => {
                set_accumulator(&mut analysis, *acc, Step::One)?;
                tail
            }
            // acc = acc + i
            [
                Opcode::BinaryLLTo(BinaryOp::Add, acc, var, target),
                tail @ ..,
            ] if acc == target && *var == loop_var_local && *target != loop_var_local => {
                set_accumulator(&mut analysis, *target, Step::Index)?;
                tail
            }
            // acc = acc + i, unfused
            [
                load_acc,
                load_var,
                Opcode::Add,
                Opcode::Reassign(target),
                tail @ ..,
            ] if load_local_index(*load_acc) == Some(*target)
                && load_local_index(*load_var) == Some(loop_var_local)
                && *target != loop_var_local =>
            {
                set_accumulator(&mut analysis, *target, Step::Index)?;
                tail
            }
            [other, ..] => {
                return Err(JitError::UnsupportedOperation(format!(
                    "{other:?} in range loop at IP {header_ip}"
                )));
            }
            [] => unreachable!("loop ends when the body is exhausted"),
        };
    }

    Ok(analysis)
}

fn set_accumulator(analysis: &mut LoopAnalysis, local: u32, step: Step) -> JitResult<()> {
    if analysis.accumulator.replace((local, step)).is_some() {
        return Err(JitError::NotJitCompatible(
            "more than one accumulator update".into(),
        ));
    }
    Ok(())
}

fn load_local_index(opcode: Opcode) -> Option<u32> {
    match opcode {
        Opcode::Load(index) => Some(index),
        Opcode::LoadLocal0 => Some(0),
        Opcode::LoadLocal1 => Some(1),
        Opcode::LoadLocal2 => Some(2),
        Opcode::LoadLocal3 => Some(3),
        _ => None,
    }
}

#[derive(Debug, Default)]
pub struct JitStats {
    pub compiled_loops: usize,
    pub rejected_loops: usize,
}

impl std::fmt::Display for JitStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "JIT Stats: {} loops compiled, {} rejected",
            self.compiled_loops, self.rejected_loops
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::Span;
    use crate::vm::opcode::Instruction;

    fn code(ops: &[Opcode]) -> InstructionSet {
        let mut code = InstructionSet::new();
        for &op in ops {
            code.push(Instruction::new(op, Span::default()));
        }
        code
    }

    /// `for i in 0..end { acc = acc + i }` with the loop header at IP 0.
    fn sum_loop() -> InstructionSet {
        code(&[
            Opcode::ForRangeNext(7, 0),
            Opcode::StoreAt(2),
            Opcode::Load(3),
            Opcode::Load(2),
            Opcode::Add,
            Opcode::Reassign(3),
            Opcode::Jump(0),
        ])
    }

    #[test]
    fn compiled_sum_matches_interpreter() {
        let code = sum_loop();
        let mut jit = JitCompiler::new().unwrap();
        let location = CodeLocation::new(code.id(), 0);
        let compiled = jit.compile_range_loop(&code, location).unwrap();
        assert_eq!(compiled.accumulator_local, Some(3));

        let mut acc = 5;
        assert_eq!(compiled.run(0, 10, &mut acc), 10);
        assert_eq!(acc, 5 + 45);
    }

    #[test]
    fn compiled_sum_stops_before_overflowing() {
        let code = sum_loop();
        let mut jit = JitCompiler::new().unwrap();
        let compiled = jit
            .compile_range_loop(&code, CodeLocation::new(code.id(), 0))
            .unwrap();

        let mut acc = i64::MAX - 3;
        // 0 + 1 + 2 fit; adding 3 would overflow, so iteration 3 is left to
        // the interpreter.
        assert_eq!(compiled.run(0, 10, &mut acc), 3);
        assert_eq!(acc, i64::MAX);
    }

    #[test]
    fn loops_in_different_code_units_do_not_share_compiled_code() {
        let summing = sum_loop();
        let counting = code(&[
            Opcode::ForRangeNext(3, 0),
            Opcode::StoreAt(2),
            Opcode::Jump(0),
        ]);
        let mut jit = JitCompiler::new().unwrap();
        jit.compile_range_loop(&summing, CodeLocation::new(summing.id(), 0))
            .unwrap();
        assert!(
            jit.compiled_loop(CodeLocation::new(counting.id(), 0))
                .is_none()
        );
        let empty = jit
            .compile_range_loop(&counting, CodeLocation::new(counting.id(), 0))
            .unwrap();
        assert_eq!(empty.accumulator_local, None);
    }

    #[test]
    fn unsupported_bodies_are_rejected_once() {
        let code = code(&[
            Opcode::ForRangeNext(4, 0),
            Opcode::StoreAt(2),
            Opcode::Load(2),
            Opcode::Pop,
            Opcode::Jump(0),
        ]);
        let mut jit = JitCompiler::new().unwrap();
        let location = CodeLocation::new(code.id(), 0);
        assert!(jit.compile_range_loop(&code, location).is_err());
        assert!(jit.is_rejected(location));
    }
}
