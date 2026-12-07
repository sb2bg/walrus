//! Instruction fusion.
//!
//! The compiler emits a plain stack-machine instruction stream. This pass
//! replaces common instruction sequences with superinstructions that read
//! local variables and constants directly, so the VM dispatches fewer
//! instructions and moves fewer values through the operand stack. For
//! example, the loop condition `i < n` compiles to
//!
//! ```text
//! LoadLocal i, LoadLocal n, Less, JumpIfFalse exit
//! ```
//!
//! which becomes the single instruction `JumpUnlessLL(Less, i, n, exit)`.
//!
//! Loops are then rotated: the jump back to a loop header that tests the
//! loop condition becomes a copy of that test which jumps into the loop body,
//! so each iteration runs one instruction fewer.
//!
//! A sequence is only fused when no jump lands inside it, so every jump target
//! still starts an instruction. Execution only ever resumes after a call at the
//! instruction following it, and calls only end sequences, so return addresses
//! stay valid too. A fused instruction keeps the source span (and operand
//! spans) of the instruction in its sequence that can fail, so error messages
//! are unchanged.

use super::instruction_set::InstructionSet;
use super::opcode::{BinaryOp, Opcode};

/// The longest sequence any rule matches.
const MAX_SEQUENCE: usize = 4;

/// Fuse instruction sequences in `code`, rewriting every jump target.
pub fn fuse(code: &mut InstructionSet) {
    let ops = code.opcodes();
    let len = ops.len();

    let mut is_target = vec![false; len + 1];
    for &op in ops {
        if let Some(target) = jump_target(op)
            && let Some(flag) = is_target.get_mut(target as usize)
        {
            *flag = true;
        }
    }

    let mut fused = Vec::with_capacity(len);
    // For each new instruction, the old one whose spans it reports.
    let mut origins = Vec::with_capacity(len);
    // For each old instruction, the new instruction containing it.
    let mut new_index = vec![0; len + 1];

    let mut i = 0;
    while i < len {
        // Instructions after the first may join a sequence only if no jump
        // lands on them.
        let mut window = 1;
        while window < MAX_SEQUENCE && i + window < len && !is_target[i + window] {
            window += 1;
        }
        let (opcode, consumed, blame) =
            match_sequence(&ops[i..i + window]).unwrap_or((ops[i], 1, 0));
        for index in &mut new_index[i..i + consumed] {
            *index = fused.len();
        }
        fused.push(opcode);
        origins.push(i + blame);
        i += consumed;
    }
    new_index[len] = fused.len();

    for op in &mut fused {
        retarget(op, |target| new_index[target as usize] as u32);
    }
    rotate_loops(&mut fused, &mut origins);
    code.replace_opcodes(fused, &origins);
}

/// Replace each backward `Jump` to a loop header that tests the loop
/// condition, and exits to just after the jump, with a copy of the test that
/// continues at the loop body. The copy reports the header's spans.
///
/// Every loop header stays in place: it runs the first test, and jumps
/// (`continue`) still land on it.
fn rotate_loops(ops: &mut [Opcode], origins: &mut [usize]) {
    use Opcode::*;

    for back_edge in 0..ops.len() {
        let Jump(header) = ops[back_edge] else {
            continue;
        };
        let header = header as usize;
        if header >= back_edge {
            continue;
        }
        let exit = back_edge as u32 + 1;
        let body = header as u32 + 1;
        let rotated = match ops[header] {
            ForRangeStep(target, counter, var) if target == exit => {
                ForRangeLoop(body, counter, var)
            }
            JumpUnlessLL(op, a, b, target) if target == exit => JumpIfLL(op, a, b, body),
            JumpUnlessLK(op, a, k, target) if target == exit => JumpIfLK(op, a, k, body),
            _ => continue,
        };
        ops[back_edge] = rotated;
        origins[back_edge] = origins[header];
    }
}

/// Match a rule at the start of `window`. Returns the fused instruction, the
/// number of instructions it replaces and the offset of the one whose spans
/// it reports.
fn match_sequence(window: &[Opcode]) -> Option<(Opcode, usize, usize)> {
    use Opcode::*;

    // `a cmp b` as a branch condition.
    if let [a, b, op, JumpIfFalse(target), ..] = *window
        && let Some(op) = comparison(op)
    {
        if let (Some(a), Some(b)) = (local_index(a), local_index(b)) {
            return Some((JumpUnlessLL(op, a, b, target), 4, 2));
        }
        if let (Some(a), Some(k)) = (local_index(a), constant_index(b)) {
            return Some((JumpUnlessLK(op, a, k, target), 4, 2));
        }
    }

    // `dst = a op b` with every operand named.
    if let [a, b, op, StoreAt(dst) | Reassign(dst), ..] = *window
        && let Some(op) = BinaryOp::of(op)
        && let Some(a) = local_index(a)
    {
        if let Some(b) = local_index(b) {
            return Some((BinaryLLTo(op, a, b, dst), 4, 2));
        }
        if let Some(k) = constant_index(b) {
            return Some((BinaryLKTo(op, a, k, dst), 4, 2));
        }
    }

    // `a op b` with both operands named.
    if let [a, b, op, ..] = *window
        && let Some(op) = BinaryOp::of(op)
        && let Some(a) = local_index(a)
    {
        if let Some(b) = local_index(b) {
            return Some((BinaryLL(op, a, b), 3, 2));
        }
        if let Some(k) = constant_index(b) {
            return Some((BinaryLK(op, a, k), 3, 2));
        }
    }

    if let [op, JumpIfFalse(target), ..] = *window
        && let Some(op) = comparison(op)
    {
        return Some((JumpUnless(op, target), 2, 0));
    }

    // `a op b` where `a` is already on the stack.
    if let [b, op, ..] = *window
        && let Some(op) = BinaryOp::of(op)
    {
        if let Some(b) = local_index(b) {
            return Some((BinarySL(op, b), 2, 1));
        }
        if let Some(k) = constant_index(b) {
            return Some((BinarySK(op, k), 2, 1));
        }
    }

    match *window {
        [ForRangeNext(exit, counter), StoreAt(var), ..] => {
            Some((ForRangeStep(exit, counter, var), 2, 0))
        }
        [load, Return, ..] => local_index(load).map(|index| (ReturnLocal(index), 2, 1)),
        [load, Call(argc), ..] => global_index(load).map(|index| (CallGlobal(index, argc), 2, 1)),
        [load, StoreAt(dst) | Reassign(dst), ..] => {
            local_index(load).map(|src| (Move(dst, src), 2, 1))
        }
        _ => None,
    }
}

fn comparison(op: Opcode) -> Option<BinaryOp> {
    BinaryOp::of(op).filter(|op| op.is_comparison())
}

fn local_index(op: Opcode) -> Option<u32> {
    match op {
        Opcode::Load(index) => Some(index),
        Opcode::LoadLocal0 => Some(0),
        Opcode::LoadLocal1 => Some(1),
        Opcode::LoadLocal2 => Some(2),
        Opcode::LoadLocal3 => Some(3),
        _ => None,
    }
}

fn constant_index(op: Opcode) -> Option<u32> {
    match op {
        Opcode::LoadConst(index) => Some(index),
        Opcode::LoadConst0 => Some(0),
        Opcode::LoadConst1 => Some(1),
        _ => None,
    }
}

fn global_index(op: Opcode) -> Option<u32> {
    match op {
        Opcode::LoadGlobal(index) => Some(index),
        Opcode::LoadGlobal0 => Some(0),
        Opcode::LoadGlobal1 => Some(1),
        Opcode::LoadGlobal2 => Some(2),
        Opcode::LoadGlobal3 => Some(3),
        _ => None,
    }
}

/// The instruction address an opcode refers to, if any.
fn jump_target(op: Opcode) -> Option<u32> {
    match op {
        Opcode::Jump(target)
        | Opcode::JumpIfFalse(target)
        | Opcode::IterNext(target, _)
        | Opcode::PushExceptionHandler(target)
        | Opcode::ForRangeNext(target, _)
        | Opcode::ForRangeStep(target, _, _)
        | Opcode::JumpUnlessLL(_, _, _, target)
        | Opcode::JumpUnlessLK(_, _, _, target)
        | Opcode::JumpUnless(_, target)
        | Opcode::JumpIfLL(_, _, _, target)
        | Opcode::JumpIfLK(_, _, _, target)
        | Opcode::ForRangeLoop(target, _, _) => Some(target),
        _ => None,
    }
}

fn retarget(op: &mut Opcode, map: impl Fn(u32) -> u32) {
    match op {
        Opcode::Jump(target)
        | Opcode::JumpIfFalse(target)
        | Opcode::IterNext(target, _)
        | Opcode::PushExceptionHandler(target)
        | Opcode::ForRangeNext(target, _)
        | Opcode::ForRangeStep(target, _, _)
        | Opcode::JumpUnlessLL(_, _, _, target)
        | Opcode::JumpUnlessLK(_, _, _, target)
        | Opcode::JumpUnless(_, target)
        | Opcode::JumpIfLL(_, _, _, target)
        | Opcode::JumpIfLK(_, _, _, target)
        | Opcode::ForRangeLoop(target, _, _) => *target = map(*target),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::Span;
    use crate::vm::opcode::Instruction;

    fn code(ops: &[Opcode]) -> InstructionSet {
        let mut code = InstructionSet::new();
        for (i, &op) in ops.iter().enumerate() {
            code.push(Instruction::new(op, Span::unknown(i, i + 1)));
        }
        code
    }

    #[test]
    fn fuses_a_counting_loop_and_retargets_jumps() {
        use Opcode::*;
        // while i < n { i += 1 }
        let mut code = code(&[
            Load(4),
            Load(5),
            Less,
            JumpIfFalse(6),
            IncrementLocal(4),
            Jump(0),
            Void,
        ]);
        fuse(&mut code);
        assert_eq!(
            code.opcodes(),
            &[
                JumpUnlessLL(BinaryOp::Less, 4, 5, 3),
                IncrementLocal(4),
                // The loop is rotated: the back edge repeats the test.
                JumpIfLL(BinaryOp::Less, 4, 5, 1),
                Void
            ]
        );
        // Both tests report the `Less` instruction's span.
        assert_eq!(code.span(0), Span::unknown(2, 3));
        assert_eq!(code.span(2), Span::unknown(2, 3));
    }

    #[test]
    fn rotates_a_range_loop_and_stores_results_directly() {
        use Opcode::*;
        // for i in a..b { s = s + i }
        let mut code = code(&[
            ForRangeNext(7, 0),
            StoreAt(2),
            Load(3),
            Load(2),
            Add,
            Reassign(3),
            Jump(0),
            Void,
        ]);
        fuse(&mut code);
        assert_eq!(
            code.opcodes(),
            &[
                ForRangeStep(3, 0, 2),
                BinaryLLTo(BinaryOp::Add, 3, 2, 3),
                ForRangeLoop(1, 0, 2),
                Void
            ]
        );
    }

    #[test]
    fn keeps_jumps_to_loops_that_exit_elsewhere() {
        use Opcode::*;
        // A back edge whose loop exits past other code is left alone.
        let mut code = code(&[
            LoadLocal0,
            LoadLocal1,
            Less,
            JumpIfFalse(7),
            IncrementLocal(0),
            Jump(0),
            Pop,
            Void,
        ]);
        fuse(&mut code);
        assert_eq!(
            code.opcodes(),
            &[
                JumpUnlessLL(BinaryOp::Less, 0, 1, 4),
                IncrementLocal(0),
                Jump(0),
                Pop,
                Void
            ]
        );
    }

    #[test]
    fn never_fuses_across_a_jump_target() {
        use Opcode::*;
        let mut code = code(&[Jump(2), LoadLocal0, LoadLocal1, Add, Pop]);
        fuse(&mut code);
        assert_eq!(
            code.opcodes(),
            &[Jump(2), LoadLocal0, BinarySL(BinaryOp::Add, 1), Pop]
        );
    }
}
