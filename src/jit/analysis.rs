//! Bytecode analysis for the JIT compiler.
//!
//! One forward dataflow pass over a code unit finds, for every instruction,
//! the depth of the operand stack and what is known about the type of each
//! local and each operand when it starts. Native code keeps values whose type
//! is known in registers and skips the checks the interpreter makes.
//!
//! The pass follows every instruction, including the ones native code hands
//! back to the interpreter (calls, for example): those keep the locals of the
//! frame and produce values of unknown type. So the types it infers hold for
//! any execution of the code, interpreted or native, that starts from a state
//! the entry types describe. Native code is entered in the middle of a
//! function too (see [`Analysis::resume_points`]); it checks the types there
//! on entry, so a wrong guess about the entry state costs speed, never
//! correctness.

use crate::value::Value;
use crate::vm::instruction_set::InstructionSet;
use crate::vm::opcode::{BinaryOp, Opcode};

/// The parts of a code unit the analysis reads: an `InstructionSet`, or the
/// copy of one the compiler thread has.
#[derive(Debug, Clone, Copy)]
pub struct CodeView<'a> {
    pub ops: &'a [Opcode],
    pub constants: &'a [Value],
    pub frame_size: usize,
    /// The types the interpreter saw instructions that read values produce
    /// (see [`speculated`]), by instruction; empty to assume none.
    pub results: &'a [Ty],
}

impl<'a> From<&'a InstructionSet> for CodeView<'a> {
    fn from(code: &'a InstructionSet) -> Self {
        Self {
            ops: code.opcodes(),
            constants: code.constants.as_slice(),
            frame_size: code.frame_size(),
            results: &[],
        }
    }
}

/// What is known about the type of a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    /// No value reaches here.
    Bottom,
    Int,
    Float,
    Bool,
    Void,
    /// Anything, including the types above.
    Any,
}

impl Ty {
    pub fn of(value: &Value) -> Ty {
        match value {
            Value::Int(_) => Ty::Int,
            Value::Float(_) => Ty::Float,
            Value::Bool(_) => Ty::Bool,
            Value::Void => Ty::Void,
            _ => Ty::Any,
        }
    }

    /// The least type that covers both.
    pub fn join(self, other: Ty) -> Ty {
        match (self, other) {
            (Ty::Bottom, ty) | (ty, Ty::Bottom) => ty,
            (a, b) if a == b => a,
            _ => Ty::Any,
        }
    }

    /// The tag every value of this type has, if there is one.
    pub fn tag(self) -> Option<u64> {
        match self {
            Ty::Int => Some(Value::TAG_INT),
            Ty::Float => Some(Value::TAG_FLOAT),
            Ty::Bool => Some(Value::TAG_BOOL),
            Ty::Void => Some(Value::TAG_VOID),
            Ty::Bottom | Ty::Any => None,
        }
    }

    pub fn is_number(self) -> bool {
        matches!(self, Ty::Int | Ty::Float)
    }
}

/// The type of `a op b`.
/// The type native code assumes the value instruction `ip` reads has: the
/// one it always had when the interpreter profiled the code. Native code
/// checks it, and exits to the interpreter before the instruction if the
/// value has another (see `codegen`). Only instructions that read a value
/// (a field, an element or a global) and change nothing are guessed about,
/// so that the interpreter can run them again.
pub fn speculated(code: &CodeView, ip: usize) -> Option<Ty> {
    let guessable = matches!(
        code.ops.get(ip)?,
        Opcode::GetMethod
            | Opcode::Index
            | Opcode::LoadGlobal(_)
            | Opcode::LoadGlobal0
            | Opcode::LoadGlobal1
            | Opcode::LoadGlobal2
            | Opcode::LoadGlobal3
    );
    let ty = *code.results.get(ip)?;
    (guessable && matches!(ty, Ty::Int | Ty::Float | Ty::Bool)).then_some(ty)
}

pub fn binary_result(op: BinaryOp, a: Ty, b: Ty) -> Ty {
    use BinaryOp::*;
    match op {
        Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual => Ty::Bool,
        Index => Ty::Any,
        // Integers only: anything else is an error.
        BitAnd | BitOr | BitXor | ShiftLeft | ShiftRight => Ty::Int,
        // Integers raised to a negative power give a float.
        Power if a == Ty::Int && b == Ty::Int => Ty::Any,
        Add | Subtract | Multiply | Divide | Modulo | Power => match (a, b) {
            (Ty::Int, Ty::Int) => Ty::Int,
            (a, b) if a.is_number() && b.is_number() => Ty::Float,
            _ => Ty::Any,
        },
    }
}

/// The types of the locals and operands before an instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub locals: Vec<Ty>,
    pub stack: Vec<Ty>,
    /// Integer locals known to be strictly below or above another integer
    /// on every path here (see [`Bound`]).
    pub bounds: Vec<Bound>,
}

/// An integer local strictly below (or above) another integer, a local or a
/// constant, which a comparison on the way established: adding one to it
/// (or subtracting one) cannot overflow. Writing either local ends it.
///
/// Native code entered at a loop header checks the bounds that hold there
/// (see `codegen`): they were established before it ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    pub slot: u32,
    /// `slot < than`, or else `slot > than`.
    pub below: bool,
    pub than: Than,
}

/// What a [`Bound`] compares against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Than {
    Local(u32),
    Constant(i64),
}

impl State {
    /// Whether `slot` is known to be below (or above) some integer.
    pub fn bounded(&self, slot: u32, below: bool) -> bool {
        self.bounds
            .iter()
            .any(|bound| bound.slot == slot && bound.below == below)
    }

    fn forget(&mut self, slot: u32) {
        self.bounds
            .retain(|bound| bound.slot != slot && bound.than != Than::Local(slot));
    }

    /// Learn what `a op b` (or its negation, if not `holds`) says about
    /// integers `a` and `b`.
    fn learn(&mut self, op: BinaryOp, a: u32, b: Than, holds: bool) {
        use BinaryOp::{Greater, GreaterEqual, Less, LessEqual};
        let relation = match (op, holds) {
            (Less, true) | (GreaterEqual, false) => Less,
            (LessEqual, true) | (Greater, false) => LessEqual,
            (Greater, true) | (LessEqual, false) => Greater,
            (GreaterEqual, true) | (Less, false) => GreaterEqual,
            _ => return,
        };
        let mut learned = |slot, below, than| {
            let bound = Bound { slot, below, than };
            if !self.bounds.contains(&bound) {
                self.bounds.push(bound);
            }
        };
        match (relation, b) {
            (Less, _) => learned(a, true, b),
            (Greater, _) => learned(a, false, b),
            (LessEqual, Than::Constant(k)) if k < i64::MAX => {
                learned(a, true, Than::Constant(k + 1));
            }
            (GreaterEqual, Than::Constant(k)) if k > i64::MIN => {
                learned(a, false, Than::Constant(k - 1));
            }
            _ => {}
        }
        // `a < b` bounds `b` from below as well.
        if let Than::Local(b) = b {
            match relation {
                Less => learned(b, false, Than::Local(a)),
                Greater => learned(b, true, Than::Local(a)),
                _ => {}
            }
        }
    }

    /// Widen to cover `other` as well. Returns whether anything changed, or
    /// `None` if the operand stacks differ in depth.
    fn merge(&mut self, other: &State) -> Option<bool> {
        if self.stack.len() != other.stack.len() {
            return None;
        }
        let mut changed = false;
        for (mine, &theirs) in self
            .locals
            .iter_mut()
            .chain(self.stack.iter_mut())
            .zip(other.locals.iter().chain(other.stack.iter()))
        {
            let joined = mine.join(theirs);
            changed |= joined != *mine;
            *mine = joined;
        }
        let known = self.bounds.len();
        self.bounds.retain(|bound| other.bounds.contains(bound));
        changed |= self.bounds.len() != known;
        Some(changed)
    }
}

/// Instructions that native code leaves to the interpreter. Native code
/// stops before them, and the interpreter runs them and carries on.
pub fn exits_to_interpreter(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Await
            | Opcode::Throw
            | Opcode::Import
            | Opcode::PushExceptionHandler(_)
            | Opcode::PopExceptionHandler
    )
}

/// Where control can go from `op` at `ip` (ignoring exceptions), in the
/// interpreter. Native code does not continue past instructions that exit to
/// the interpreter.
pub fn successors(op: Opcode, ip: usize) -> Successors {
    let next = ip + 1;
    match op {
        Opcode::Return | Opcode::ReturnLocal(_) | Opcode::TailCall(_) | Opcode::Throw => {
            Successors::None
        }
        Opcode::Jump(target) => Successors::One(target as usize),
        Opcode::JumpIfFalse(target)
        | Opcode::JumpUnless(_, target)
        | Opcode::JumpUnlessLL(.., target)
        | Opcode::JumpUnlessLK(.., target)
        | Opcode::JumpIfLL(.., target)
        | Opcode::JumpIfLK(.., target)
        | Opcode::IterNext(target)
        | Opcode::ForRangeNext(target, _)
        | Opcode::ForRangeStep(target, ..)
        | Opcode::ForRangeLoop(target, ..) => Successors::Two(next, target as usize),
        _ => Successors::One(next),
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Successors {
    None,
    One(usize),
    Two(usize, usize),
}

impl Successors {
    pub fn iter(self) -> impl Iterator<Item = usize> {
        let (a, b) = match self {
            Successors::None => (None, None),
            Successors::One(a) => (Some(a), None),
            Successors::Two(a, b) => (Some(a), Some(b)),
        };
        a.into_iter().chain(b)
    }
}

/// What the analysis found out about a code unit.
#[derive(Debug)]
pub struct Analysis {
    /// The state before each instruction, or `None` where none is reachable.
    pub states: Vec<Option<State>>,
    /// Instructions where the interpreter can enter native code: the start
    /// and loop headers (targets of backward jumps). Native code calls
    /// functions itself, so a frame the interpreter runs after a call
    /// returns gets back into native code at its next loop header.
    pub resume_points: Vec<usize>,
    /// The most operands on the stack at once.
    pub max_depth: usize,
    /// Local slots some closure captures. They may hold a cell, so their
    /// values are always read and written through the runtime.
    pub cells: Vec<bool>,
}

impl Analysis {
    pub fn state(&self, ip: usize) -> &State {
        self.states[ip]
            .as_ref()
            .expect("native code is only generated for reachable instructions")
    }

    /// The local's type before `ip`. Captured locals are always `Any`.
    pub fn local(&self, ip: usize, slot: u32) -> Ty {
        self.state(ip).locals[slot as usize]
    }
}

/// Analyze `code`, whose locals have the types `entry` when it starts and
/// whose captured slots are marked in `cells`.
pub fn analyze(code: CodeView, entry: Vec<Ty>, cells: Vec<bool>) -> Result<Analysis, String> {
    let ops = code.ops;
    let frame_size = code.frame_size;
    if entry.len() != frame_size || cells.len() != frame_size {
        return Err("entry state does not match the frame".into());
    }

    let mut states: Vec<Option<State>> = vec![None; ops.len()];
    let mut queued = vec![false; ops.len()];
    let mut worklist = Vec::new();
    // `try` blocks: the first protected instruction, the catch target, and
    // the stack depth the handler restores.
    let mut handlers: Vec<(usize, usize, usize)> = Vec::new();

    let mut start = State {
        locals: entry,
        stack: Vec::new(),
        bounds: Vec::new(),
    };
    for (ty, &cell) in start.locals.iter_mut().zip(&cells) {
        if cell {
            *ty = Ty::Any;
        }
    }

    let flow = |states: &mut Vec<Option<State>>,
                worklist: &mut Vec<usize>,
                queued: &mut Vec<bool>,
                target: usize,
                state: State|
     -> Result<(), String> {
        let Some(slot) = states.get_mut(target) else {
            return Err(format!("jump to {target} is out of bounds"));
        };
        let changed = match slot {
            None => {
                *slot = Some(state);
                true
            }
            Some(existing) => existing
                .merge(&state)
                .ok_or_else(|| format!("stack depths differ at {target}"))?,
        };
        if changed && !queued[target] {
            queued[target] = true;
            worklist.push(target);
        }
        Ok(())
    };

    if ops.is_empty() {
        return Err("empty code".into());
    }
    flow(&mut states, &mut worklist, &mut queued, 0, start)?;

    while let Some(ip) = worklist.pop() {
        queued[ip] = false;
        let state = states[ip]
            .clone()
            .expect("queued instructions have a state");
        let op = ops[ip];

        // A throw anywhere in a `try` block lands in its catch block, with
        // the locals as they are there and the thrown value on the stack.
        for &(first, catch, depth) in &handlers {
            if (first..catch).contains(&ip) {
                let mut stack = state
                    .stack
                    .get(..depth)
                    .ok_or("try block pops below its handler")?
                    .to_vec();
                stack.push(Ty::Any);
                let caught = State {
                    locals: state.locals.clone(),
                    stack,
                    bounds: Vec::new(),
                };
                flow(&mut states, &mut worklist, &mut queued, catch, caught)?;
            }
        }
        if let Opcode::PushExceptionHandler(catch) = op {
            let handler = (ip + 1, catch as usize, state.stack.len());
            if !handlers.contains(&handler) {
                handlers.push(handler);
                // Revisit the protected instructions already seen.
                for protected in handler.0..handler.1.min(ops.len()) {
                    if states[protected].is_some() && !queued[protected] {
                        queued[protected] = true;
                        worklist.push(protected);
                    }
                }
            }
        }

        for (target, out) in transfer(&code, &cells, ip, op, state)? {
            flow(&mut states, &mut worklist, &mut queued, target, out)?;
        }
    }

    let max_depth = states
        .iter()
        .flatten()
        .map(|state| state.stack.len())
        .max()
        .unwrap_or(0);

    let mut resume = vec![false; ops.len()];
    resume[0] = true;
    for (ip, &op) in ops.iter().enumerate() {
        if states[ip].is_none() {
            continue;
        }
        for target in successors(op, ip).iter() {
            if target <= ip {
                resume[target] = true;
            }
        }
    }
    let resume_points = (0..ops.len())
        .filter(|&ip| resume[ip] && states[ip].is_some())
        .collect();

    Ok(Analysis {
        states,
        resume_points,
        max_depth,
        cells,
    })
}

/// The two ways out of a compare-and-branch at `ip` on `local[a] op than`,
/// with what each tells about the integers compared (if they are).
fn branches(
    op: Opcode,
    a: u32,
    than: Option<Than>,
    ip: usize,
    target: u32,
    state: State,
) -> Vec<(usize, State)> {
    let (compare, jumps_if) = match op {
        Opcode::JumpUnlessLL(compare, ..) | Opcode::JumpUnlessLK(compare, ..) => (compare, false),
        Opcode::JumpIfLL(compare, ..) | Opcode::JumpIfLK(compare, ..) => (compare, true),
        _ => unreachable!("not a compare-and-branch"),
    };
    let mut taken = state.clone();
    let mut fallthrough = state;
    if let Some(than) = than {
        taken.learn(compare, a, than, jumps_if);
        fallthrough.learn(compare, a, than, !jumps_if);
    }
    vec![(ip + 1, fallthrough), (target as usize, taken)]
}

/// The states after `op`, paired with where they lead.
fn transfer(
    code: &CodeView,
    cells: &[bool],
    ip: usize,
    op: Opcode,
    mut state: State,
) -> Result<Vec<(usize, State)>, String> {
    let frame_size = state.locals.len();
    let next = ip + 1;

    macro_rules! pop {
        () => {
            state
                .stack
                .pop()
                .ok_or_else(|| format!("stack underflow at {ip}"))?
        };
    }
    macro_rules! pop_n {
        ($n:expr) => {{
            let n: usize = $n;
            if state.stack.len() < n {
                return Err(format!("stack underflow at {ip}"));
            }
            state.stack.truncate(state.stack.len() - n);
        }};
    }
    let check = |slot: u32| -> Result<usize, String> {
        let slot = slot as usize;
        if slot < frame_size {
            Ok(slot)
        } else {
            Err(format!("local {slot} is outside the frame at {ip}"))
        }
    };
    let local = |state: &State, slot: u32| -> Result<Ty, String> { Ok(state.locals[check(slot)?]) };
    // Writes to captured locals go to their cells: the slot stays `Any`.
    let store = |state: &mut State, slot: u32, ty: Ty| -> Result<(), String> {
        let index = check(slot)?;
        state.locals[index] = if cells[index] { Ty::Any } else { ty };
        state.forget(slot);
        Ok(())
    };
    let constant = |index: u32| -> Result<Ty, String> {
        code.constants
            .get(index as usize)
            .map(Ty::of)
            .ok_or_else(|| format!("constant {index} is out of bounds"))
    };

    match op {
        Opcode::LoadConst(k) => state.stack.push(constant(k)?),
        Opcode::LoadConst0 => state.stack.push(constant(0)?),
        Opcode::LoadConst1 => state.stack.push(constant(1)?),
        Opcode::True | Opcode::False => state.stack.push(Ty::Bool),
        Opcode::Void => state.stack.push(Ty::Void),
        Opcode::Closure(_)
        | Opcode::LoadUpvalue(_)
        | Opcode::LoadGlobal(_)
        | Opcode::LoadGlobal0
        | Opcode::LoadGlobal1
        | Opcode::LoadGlobal2
        | Opcode::LoadGlobal3 => state.stack.push(speculated(code, ip).unwrap_or(Ty::Any)),
        Opcode::Load(slot) => {
            let ty = local(&state, slot)?;
            state.stack.push(ty);
        }
        Opcode::LoadLocal0 | Opcode::LoadLocal1 | Opcode::LoadLocal2 | Opcode::LoadLocal3 => {
            let slot = match op {
                Opcode::LoadLocal0 => 0,
                Opcode::LoadLocal1 => 1,
                Opcode::LoadLocal2 => 2,
                _ => 3,
            };
            let ty = local(&state, slot)?;
            state.stack.push(ty);
        }
        Opcode::StoreAt(slot) | Opcode::Reassign(slot) | Opcode::Define(slot) => {
            let ty = pop!();
            store(&mut state, slot, ty)?;
        }
        Opcode::StoreUpvalue(_) | Opcode::StoreGlobal(_) | Opcode::ReassignGlobal(_) => {
            pop!();
        }
        Opcode::IncrementLocal(slot) | Opcode::DecrementLocal(slot) => {
            // `local + 1` (or `- 1`).
            let ty = binary_result(BinaryOp::Add, local(&state, slot)?, Ty::Int);
            store(&mut state, slot, ty)?;
        }
        Opcode::List(n) | Opcode::Tuple(n) => {
            pop_n!(n as usize);
            state.stack.push(Ty::Any);
        }
        Opcode::Dict(n) => {
            pop_n!(2 * n as usize);
            state.stack.push(Ty::Any);
        }
        Opcode::Range => {
            pop_n!(2);
            state.stack.push(Ty::Any);
        }
        Opcode::Pop => {
            pop!();
        }
        Opcode::Dup => {
            let ty = *state.stack.last().ok_or("stack underflow")?;
            state.stack.push(ty);
        }
        Opcode::Jump(target) => return Ok(vec![(target as usize, state)]),
        Opcode::JumpIfFalse(target) => {
            pop!();
            return Ok(vec![(next, state.clone()), (target as usize, state)]);
        }
        Opcode::JumpUnless(_, target) => {
            pop_n!(2);
            return Ok(vec![(next, state.clone()), (target as usize, state)]);
        }
        Opcode::JumpUnlessLL(_, a, b, target) | Opcode::JumpIfLL(_, a, b, target) => {
            let ints = local(&state, a)? == Ty::Int && local(&state, b)? == Ty::Int;
            let than = ints.then_some(Than::Local(b));
            return Ok(branches(op, a, than, ip, target, state));
        }
        Opcode::JumpUnlessLK(_, a, k, target) | Opcode::JumpIfLK(_, a, k, target) => {
            let than = match (local(&state, a)?, code.constants.get(k as usize)) {
                (Ty::Int, Some(&Value::Int(k))) => Some(Than::Constant(k)),
                _ => None,
            };
            return Ok(branches(op, a, than, ip, target, state));
        }
        Opcode::ForRangeInit(slot) => {
            let end = pop!();
            let start = pop!();
            store(&mut state, slot, start)?;
            store(&mut state, slot + 1, end)?;
            store(&mut state, slot + 2, Ty::Void)?;
        }
        Opcode::ForRangeNext(exit, counter) => {
            // Both bounds are integers, or the step raises an error.
            store(&mut state, counter, Ty::Int)?;
            store(&mut state, counter + 1, Ty::Int)?;
            let done = state.clone();
            state.stack.push(Ty::Int);
            return Ok(vec![(next, state), (exit as usize, done)]);
        }
        Opcode::ForRangeStep(exit, counter, var) => {
            store(&mut state, counter, Ty::Int)?;
            store(&mut state, counter + 1, Ty::Int)?;
            let done = state.clone();
            store(&mut state, var, Ty::Int)?;
            return Ok(vec![(next, state), (exit as usize, done)]);
        }
        Opcode::ForRangeLoop(body, counter, var) => {
            store(&mut state, counter, Ty::Int)?;
            store(&mut state, counter + 1, Ty::Int)?;
            let done = state.clone();
            store(&mut state, var, Ty::Int)?;
            return Ok(vec![(body as usize, state), (next, done)]);
        }
        Opcode::GetIter | Opcode::Await | Opcode::Import | Opcode::Str => {
            pop!();
            state.stack.push(Ty::Any);
        }
        Opcode::IterNext(exit) => {
            if state.stack.is_empty() {
                return Err(format!("stack underflow at {ip}"));
            }
            let mut done = state.clone();
            done.stack.pop();
            state.stack.push(Ty::Any);
            return Ok(vec![(next, state), (exit as usize, done)]);
        }
        Opcode::Call(argc) | Opcode::CallMethod(_, argc) => {
            pop_n!(argc as usize + 1);
            state.stack.push(Ty::Any);
        }
        Opcode::CallGlobal(_, argc) => {
            pop_n!(argc as usize);
            state.stack.push(Ty::Any);
        }
        Opcode::Return | Opcode::Throw => {
            pop!();
            return Ok(Vec::new());
        }
        Opcode::ReturnLocal(slot) => {
            check(slot)?;
            return Ok(Vec::new());
        }
        Opcode::TailCall(argc) => {
            pop_n!(argc as usize + 1);
            return Ok(Vec::new());
        }
        Opcode::PushExceptionHandler(_) | Opcode::PopExceptionHandler => {}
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
            let b = pop!();
            let a = pop!();
            let op = BinaryOp::of(op).expect("binary opcode");
            let ty = speculated(code, ip).unwrap_or_else(|| binary_result(op, a, b));
            state.stack.push(ty);
        }
        Opcode::And | Opcode::Or => {
            pop_n!(2);
            state.stack.push(Ty::Bool);
        }
        Opcode::Not => {
            pop!();
            state.stack.push(Ty::Bool);
        }
        Opcode::Negate => {
            let a = pop!();
            state.stack.push(if a.is_number() { a } else { Ty::Any });
        }
        Opcode::BitNot => {
            pop!();
            state.stack.push(Ty::Int);
        }
        Opcode::GetMethod => {
            pop_n!(2);
            state.stack.push(speculated(code, ip).unwrap_or(Ty::Any));
        }
        Opcode::StoreIndex => pop_n!(3),
        Opcode::Print | Opcode::Println => {
            pop!();
        }
        Opcode::BinaryLL(op, a, b) => {
            let ty = binary_result(op, local(&state, a)?, local(&state, b)?);
            state.stack.push(ty);
        }
        Opcode::BinaryLK(op, a, k) => {
            let ty = binary_result(op, local(&state, a)?, constant(k)?);
            state.stack.push(ty);
        }
        Opcode::BinaryLLTo(op, a, b, dst) => {
            let ty = binary_result(op, local(&state, a)?, local(&state, b)?);
            store(&mut state, dst, ty)?;
        }
        Opcode::BinaryLKTo(op, a, k, dst) => {
            let ty = binary_result(op, local(&state, a)?, constant(k)?);
            store(&mut state, dst, ty)?;
        }
        Opcode::BinarySL(op, b) => {
            let a = pop!();
            state.stack.push(binary_result(op, a, local(&state, b)?));
        }
        Opcode::BinarySK(op, k) => {
            let a = pop!();
            state.stack.push(binary_result(op, a, constant(k)?));
        }
        Opcode::Move(dst, src) => {
            let ty = local(&state, src)?;
            store(&mut state, dst, ty)?;
        }
    }
    Ok(vec![(next, state)])
}
