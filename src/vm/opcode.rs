use std::fmt::{Display, Formatter};

use crate::span::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    LoadConst(u32),
    Closure(u32),
    Load(u32),
    LoadUpvalue(u32),
    LoadGlobal(u32),
    List(u32),
    Tuple(u32),
    Dict(u32),
    Reassign(u32),
    StoreUpvalue(u32),
    ReassignGlobal(u32),
    JumpIfFalse(u32),
    Jump(u32),
    /// The next item of the iterable on top of the stack, pushed, or to
    /// the exit (exit, index slot) once there is none, popping the
    /// iterable. A list or tuple is walked by the index in the local slot;
    /// anything else is an iterator.
    IterNext(u32, u32),
    /// Write a local: (slot). A local captured by a closure is written
    /// through its cell.
    StoreAt(u32),
    /// Start a new variable in a local slot: (slot). Unlike `StoreAt`, it
    /// replaces a cell left by a previous variable in the slot, so a closure
    /// that captured that variable keeps it. The compiler only emits it for
    /// slots some closure captures; elsewhere it is `StoreAt`.
    Define(u32),
    StoreGlobal(u32),
    Call(u32),
    TailCall(u32), // Tail call optimization: reuses current frame instead of pushing new one
    PushExceptionHandler(u32), // Catch target IP
    PopExceptionHandler,

    // Specialized constant loading (zero-operand for efficiency)
    LoadConst0,  // Load constant at index 0
    LoadConst1,  // Load constant at index 1
    LoadLocal0,  // Load local at index 0
    LoadLocal1,  // Load local at index 1
    LoadLocal2,  // Load local at index 2
    LoadLocal3,  // Load local at index 3
    LoadGlobal0, // Load global at index 0
    LoadGlobal1, // Load global at index 1
    LoadGlobal2, // Load global at index 2
    LoadGlobal3, // Load global at index 3

    // Specialized arithmetic (hot-path optimizations)
    IncrementLocal(u32), // local[idx] += 1 (extremely common in loops)
    DecrementLocal(u32), // local[idx] -= 1

    // Optimized range loops (avoids heap allocation for iterators)
    // ForRangeInit: pops end, start from stack, stores in locals[idx] and locals[idx+1]
    // ForRangeNext(jump_target, idx): if locals[idx] < locals[idx+1], push locals[idx]++, else jump
    ForRangeInit(u32), // Initialize range loop: (local_idx for current, end stored at idx+1)
    ForRangeNext(u32, u32), // (jump_if_done, local_idx) - increment and check

    // Stack manipulation
    Dup, // Duplicate top of stack

    // Zero-operand opcodes
    GetIter,
    Range,
    True,
    False,
    Void,
    Await,
    Return,
    Pop,
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    Power,
    BitAnd,
    BitOr,
    BitXor,
    ShiftLeft,
    ShiftRight,
    BitNot,
    Negate,
    Not,
    Equal,
    NotEqual,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    And,
    Or,
    Print,
    Println,
    Throw,
    Index,
    StoreIndex, // Store value at index (for list[i] = x and dict[k] = v)
    GetMethod,  // Get a method from a struct definition
    /// `object.name(args...)`: the method name constant and the argument
    /// count. The object and then the arguments are on the stack.
    CallMethod(u32, u32),

    // Runtime helpers
    Str, // Convert top-of-stack value to string (used by f-strings)
    /// Join the string forms of the top `n` values into one string (an
    /// f-string with more than one part).
    BuildString(u32),
    Import, // (module_name) -> module value

    // Superinstructions, produced from common sequences by the peephole pass
    // (see `peephole.rs`). Operands are local slots and constant indices.
    /// `local[a] op local[b]`, pushed.
    BinaryLL(BinaryOp, u32, u32),
    /// `local[a] op constant[k]`, pushed.
    BinaryLK(BinaryOp, u32, u32),
    /// `local[dst] = local[a] op local[b]`: (op, a, b, dst).
    BinaryLLTo(BinaryOp, u32, u32, u32),
    /// `local[dst] = local[a] op constant[k]`: (op, a, k, dst).
    BinaryLKTo(BinaryOp, u32, u32, u32),
    /// `pop() op local[b]`, pushed.
    BinarySL(BinaryOp, u32),
    /// `pop() op constant[k]`, pushed.
    BinarySK(BinaryOp, u32),
    /// Jump to the target unless `local[a] cmp local[b]`.
    JumpUnlessLL(BinaryOp, u32, u32, u32),
    /// Jump to the target unless `local[a] cmp constant[k]`.
    JumpUnlessLK(BinaryOp, u32, u32, u32),
    /// Pop two operands and jump to the target unless `a cmp b`.
    JumpUnless(BinaryOp, u32),
    /// Jump to the target if `local[a] cmp local[b]`. Closes a rotated
    /// `while` loop: it repeats the test of the loop header.
    JumpIfLL(BinaryOp, u32, u32, u32),
    /// Jump to the target if `local[a] cmp constant[k]` (see `JumpIfLL`).
    JumpIfLK(BinaryOp, u32, u32, u32),
    /// `ForRangeNext(exit, counter)` that stores the index in a local instead
    /// of pushing it: (exit, counter, variable).
    ForRangeStep(u32, u32, u32),
    /// The back edge of a rotated range loop: `ForRangeStep` that continues
    /// at the loop body and falls through when the range is done:
    /// (body, counter, variable).
    ForRangeLoop(u32, u32, u32),
    /// `local[dst] = local[src]`: (dst, src).
    Move(u32, u32),
    /// Return `local[a]`.
    ReturnLocal(u32),
    /// Call global `g` with `n` arguments: (g, n).
    CallGlobal(u32, u32),
}

impl Opcode {
    /// The operator this instruction applies, as named in error messages:
    /// superinstructions report the plain operator they perform.
    pub fn operator(self) -> Opcode {
        match self {
            Opcode::BinaryLL(op, ..)
            | Opcode::BinaryLK(op, ..)
            | Opcode::BinaryLLTo(op, ..)
            | Opcode::BinaryLKTo(op, ..)
            | Opcode::BinarySL(op, ..)
            | Opcode::BinarySK(op, ..)
            | Opcode::JumpUnlessLL(op, ..)
            | Opcode::JumpUnlessLK(op, ..)
            | Opcode::JumpUnless(op, ..)
            | Opcode::JumpIfLL(op, ..)
            | Opcode::JumpIfLK(op, ..) => op.opcode(),
            other => other,
        }
    }
}

/// The operation of a fused binary instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    Power,
    BitAnd,
    BitOr,
    BitXor,
    ShiftLeft,
    ShiftRight,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Index,
}

impl BinaryOp {
    /// The name of the method a struct defines for this operator
    /// (`fn + : self, other`), for the operators a struct can define.
    pub fn method_name(self) -> Option<&'static str> {
        Some(match self {
            Self::Add => "+",
            Self::Subtract => "-",
            Self::Multiply => "*",
            Self::Divide => "/",
            Self::Modulo => "%",
            _ => return None,
        })
    }

    /// The operation performed by a plain binary opcode.
    pub fn of(opcode: Opcode) -> Option<Self> {
        Some(match opcode {
            Opcode::Add => Self::Add,
            Opcode::Subtract => Self::Subtract,
            Opcode::Multiply => Self::Multiply,
            Opcode::Divide => Self::Divide,
            Opcode::Modulo => Self::Modulo,
            Opcode::Power => Self::Power,
            Opcode::BitAnd => Self::BitAnd,
            Opcode::BitOr => Self::BitOr,
            Opcode::BitXor => Self::BitXor,
            Opcode::ShiftLeft => Self::ShiftLeft,
            Opcode::ShiftRight => Self::ShiftRight,
            Opcode::Equal => Self::Equal,
            Opcode::NotEqual => Self::NotEqual,
            Opcode::Less => Self::Less,
            Opcode::LessEqual => Self::LessEqual,
            Opcode::Greater => Self::Greater,
            Opcode::GreaterEqual => Self::GreaterEqual,
            Opcode::Index => Self::Index,
            _ => return None,
        })
    }

    /// The plain opcode for this operation.
    pub fn opcode(self) -> Opcode {
        match self {
            Self::Add => Opcode::Add,
            Self::Subtract => Opcode::Subtract,
            Self::Multiply => Opcode::Multiply,
            Self::Divide => Opcode::Divide,
            Self::Modulo => Opcode::Modulo,
            Self::Power => Opcode::Power,
            Self::BitAnd => Opcode::BitAnd,
            Self::BitOr => Opcode::BitOr,
            Self::BitXor => Opcode::BitXor,
            Self::ShiftLeft => Opcode::ShiftLeft,
            Self::ShiftRight => Opcode::ShiftRight,
            Self::Equal => Opcode::Equal,
            Self::NotEqual => Opcode::NotEqual,
            Self::Less => Opcode::Less,
            Self::LessEqual => Opcode::LessEqual,
            Self::Greater => Opcode::Greater,
            Self::GreaterEqual => Opcode::GreaterEqual,
            Self::Index => Opcode::Index,
        }
    }

    /// Whether this is a bitwise operator, defined on integers only.
    pub fn is_bitwise(self) -> bool {
        matches!(
            self,
            Self::BitAnd | Self::BitOr | Self::BitXor | Self::ShiftLeft | Self::ShiftRight
        )
    }

    /// Whether the result is a boolean that a conditional jump can consume.
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Equal
                | Self::NotEqual
                | Self::Less
                | Self::LessEqual
                | Self::Greater
                | Self::GreaterEqual
        )
    }
}

const _: () = assert!(std::mem::size_of::<Opcode>() <= 16);

impl Display for Opcode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Opcode::Add => write!(f, "+"),
            Opcode::Subtract => write!(f, "-"),
            Opcode::Multiply => write!(f, "*"),
            Opcode::Divide => write!(f, "/"),
            Opcode::Modulo => write!(f, "%"),
            Opcode::Power => write!(f, "**"),
            Opcode::BitAnd => write!(f, "&"),
            Opcode::BitOr => write!(f, "|"),
            Opcode::BitXor => write!(f, "^"),
            Opcode::ShiftLeft => write!(f, "<<"),
            Opcode::ShiftRight => write!(f, ">>"),
            Opcode::BitNot => write!(f, "~"),
            Opcode::Negate => write!(f, "-"),
            Opcode::Not => write!(f, "not"),
            Opcode::Equal => write!(f, "=="),
            Opcode::NotEqual => write!(f, "!="),
            Opcode::Greater => write!(f, ">"),
            Opcode::GreaterEqual => write!(f, ">="),
            Opcode::Less => write!(f, "<"),
            Opcode::LessEqual => write!(f, "<="),
            Opcode::And => write!(f, "and"),
            Opcode::Or => write!(f, "or"),
            Opcode::Index => write!(f, "[]"),
            Opcode::Range => write!(f, ".."),
            _ => write!(f, "{:?}", self),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Instruction {
    opcode: Opcode,
    span: Span,
}

impl Instruction {
    pub fn new(opcode: Opcode, span: Span) -> Self {
        Self { opcode, span }
    }

    pub fn opcode(&self) -> Opcode {
        self.opcode
    }

    pub fn span(&self) -> Span {
        self.span
    }
}
