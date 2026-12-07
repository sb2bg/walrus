//! Inlining small functions into the code that calls them.
//!
//! A call site whose callee is known when its caller is compiled — a global
//! that holds a function, or a method that one struct defines — can have
//! the callee's code generated in place: no frame, no call, and the
//! arguments stay in registers. Native code checks that the call still
//! goes where it did (the global holds the same function, or the receiver
//! has the same struct definition) and makes the call as usual otherwise.
//!
//! Only small leaf functions are inlined: no calls, loops, closures or
//! globals, nothing that needs the runtime every time it runs. Anything the
//! inlined code cannot do in place (a type it does not expect, an error)
//! falls back to the interpreter: the caller's frame and a frame for the
//! callee are written to the stack, as if the call had been made, and the
//! interpreter carries on in the callee (see `codegen`).

use super::analysis::{self, Analysis, Ty};
use super::codegen::CodeImage;
use super::native::CallKind;
use crate::vm::instruction_set::InstructionSet;
use crate::vm::opcode::Opcode;

/// The longest code inlined, in instructions.
const MAX_LEN: usize = 48;
/// The most locals an inlined function may have.
const MAX_FRAME: usize = 16;

/// A function to inline at a call site, as the compiler thread gets it.
pub struct Inlinee {
    /// The call site, in the caller's code.
    pub ip: usize,
    /// What the call must be calling: the payload of the function value, or
    /// for a method call, of the receiver's struct definition.
    pub key: u64,
    /// `Function` for a call of a global, `Static` or `Instance` for a
    /// method call on a struct definition or on an instance.
    pub kind: CallKind,
    /// The `VmFunction`, which the caller's compiled code keeps alive: the
    /// frame written for the callee when it falls back names it.
    pub function: usize,
    pub code: CodeImage,
}

/// Whether `code`, the code of a function with no captures, module or bound
/// receiver, is small and simple enough to inline.
pub fn inlinable(code: &InstructionSet) -> bool {
    let ops = code.opcodes();
    ops.len() <= MAX_LEN
        && code.frame_size() <= MAX_FRAME
        && ops.iter().enumerate().all(|(ip, &op)| allowed(op, ip))
}

/// Instructions inlined code may contain: those native code does in place
/// at least for some types, and only forward jumps.
fn allowed(op: Opcode, ip: usize) -> bool {
    use Opcode::*;
    let forward = |target: u32| target as usize > ip;
    match op {
        Jump(target)
        | JumpIfFalse(target)
        | JumpUnless(_, target)
        | JumpUnlessLL(.., target)
        | JumpUnlessLK(.., target)
        | JumpIfLL(.., target)
        | JumpIfLK(.., target) => forward(target),
        LoadConst(_) | LoadConst0 | LoadConst1 | Load(_) | LoadLocal0 | LoadLocal1 | LoadLocal2
        | LoadLocal3 | Reassign(_) | StoreAt(_) | IncrementLocal(_) | DecrementLocal(_) | Dup
        | True | False | Void | Return | ReturnLocal(_) | Pop | Add | Subtract | Multiply
        | Divide | Modulo | BitAnd | BitOr | BitXor | ShiftLeft | ShiftRight | BitNot | Negate
        | Not | Equal | NotEqual | Greater | GreaterEqual | Less | LessEqual | And | Or | Index
        | StoreIndex | GetMethod | BinaryLL(..) | BinaryLK(..) | BinaryLLTo(..)
        | BinaryLKTo(..) | BinarySL(..) | BinarySK(..) | Move(..) => true,
        _ => false,
    }
}

/// An [`Inlinee`] ready to generate: its analysis, for the types of the
/// arguments at the call site, and where its frame starts in the caller's
/// operands.
pub struct InlinePlan {
    pub inlinee: Inlinee,
    pub analysis: Analysis,
    /// The caller's operand index of the callee's first local (its first
    /// argument, or `self`), and of where the result goes.
    pub frame_start: usize,
    pub result_index: usize,
    /// The caller's operand depth at the call.
    pub depth: usize,
    /// The index of the field cache of the callee's first instruction among
    /// the compiled code's field caches.
    pub field_caches: usize,
}

impl InlinePlan {
    /// Plan `inlinee` for the caller whose analysis is `caller`, or `None`
    /// if the call does not match the callee.
    pub fn new(inlinee: Inlinee, caller: &Analysis, caller_ops: &[Opcode]) -> Option<Self> {
        let state = caller.states.get(inlinee.ip)?.as_ref()?;
        let depth = state.stack.len();
        let (argc, receiver) = match caller_ops.get(inlinee.ip)? {
            Opcode::CallGlobal(_, argc) => (*argc as usize, 0),
            Opcode::CallMethod(_, argc) => (*argc as usize, 1),
            _ => return None,
        };
        let result_index = depth.checked_sub(argc + receiver)?;
        let frame_start = match inlinee.kind {
            CallKind::Instance => result_index,
            CallKind::Function | CallKind::Static => depth - argc,
            // Module members are never inlined: they run on their own globals.
            CallKind::Module => return None,
        };
        let code = &inlinee.code;
        let arity = depth - frame_start;
        if arity > code.frame_size() || (receiver == 0) != (inlinee.kind == CallKind::Function) {
            return None;
        }
        // The arguments as the caller has them; the other locals are void.
        let mut entry = state.stack[frame_start..].to_vec();
        entry.resize(code.frame_size(), Ty::Void);
        let cells = vec![false; code.frame_size()];
        let analysis = analysis::analyze(code.view(), entry, cells).ok()?;
        Some(Self {
            inlinee,
            analysis,
            frame_start,
            result_index,
            depth,
            field_caches: 0,
        })
    }

    /// Stack slots the callee needs above the caller's operand base when it
    /// falls back: its frame and operands.
    pub fn stack_needed(&self) -> usize {
        self.frame_start + self.inlinee.code.frame_size() + self.analysis.max_depth
    }
}
