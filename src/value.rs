use crate::host::Instant;
use std::fmt;
use std::fmt::{Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::mpsc;

use float_ord::FloatOrd;

use crate::arenas::{
    ChannelKey, DictKey, FuncKey, IterKey, ListKey, RangeKey, StringKey, StructDefKey,
    StructInstKey, TaskKey, TupleKey,
};

/// HTTP request data parsed from a background I/O read.
#[derive(Debug, Clone)]
pub struct IoHttpRequest {
    pub method: String,
    pub target: String,
    pub path: String,
    pub query: String,
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: String,
    pub content_length: i64,
}

/// Outcome of reading an HTTP request from a stream on a worker thread.
#[derive(Debug, Clone)]
pub enum IoHttpOutcome {
    Eof,
    BadRequest(String),
    Request(IoHttpRequest),
}

/// Result of a background I/O operation, sent from a worker thread back to the VM thread.
pub enum IoResult {
    Stream(std::net::TcpStream),
    Bytes(Vec<u8>),
    ByteCount(usize),
    /// A socket the event loop took over (see `stdlib::net`).
    Handle(i64),
    HttpOutcome(IoHttpOutcome),
    Void,
}

/// A channel receiver wrapped in Rc for cheap cloning within the single-threaded VM.
/// mpsc::Receiver::try_recv takes &self, so shared access through Rc is safe.
#[derive(Clone)]
pub struct IoChannel(Rc<mpsc::Receiver<Result<IoResult, String>>>);

impl IoChannel {
    pub fn new(receiver: mpsc::Receiver<Result<IoResult, String>>) -> Self {
        Self(Rc::new(receiver))
    }

    pub fn try_recv(&self) -> Result<Result<IoResult, String>, mpsc::TryRecvError> {
        self.0.try_recv()
    }
}

impl Debug for IoChannel {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "IoChannel(..)")
    }
}

#[derive(Debug, Clone)]
pub enum AsyncTask {
    Pending {
        function: FuncKey,
        args: Vec<Value>,
    },
    Sleep {
        wake_at: Instant,
    },
    Timeout {
        task: TaskKey,
        deadline: Instant,
    },
    Gather {
        tasks: Vec<TaskKey>,
    },
    Race {
        tasks: Vec<TaskKey>,
    },
    AllSettled {
        tasks: Vec<TaskKey>,
    },
    /// A background I/O operation running on a worker thread.
    /// Resolves when the worker sends a result through the channel.
    Channel(IoChannel),
    /// A socket operation parked on the event loop, which completes the
    /// task when the socket is ready (see `stdlib::net`).
    Socket,
    /// Waiting for a value from a user-facing async channel.
    UserRecv {
        channel: ChannelKey,
    },
    Ready(Value),
    Failed(Value),
    Cancelled,
}

impl AsyncTask {
    /// The user-visible state name reported by `asyncx.status` and when printing a task.
    pub fn state_name(&self) -> &'static str {
        match self {
            AsyncTask::Pending { .. }
            | AsyncTask::Sleep { .. }
            | AsyncTask::Timeout { .. }
            | AsyncTask::Gather { .. }
            | AsyncTask::Race { .. }
            | AsyncTask::AllSettled { .. }
            | AsyncTask::Channel(_)
            | AsyncTask::Socket
            | AsyncTask::UserRecv { .. } => "pending",
            AsyncTask::Ready(_) => "ready",
            AsyncTask::Failed(_) => "failed",
            AsyncTask::Cancelled => "cancelled",
        }
    }
}

/// A Walrus value.
///
/// Values are small `Copy` handles: scalars are stored inline and everything
/// else is a key into the heap ([`crate::arenas::ValueHolder`]). It is copied
/// on every stack operation, so it is kept at 16 bytes: a tag and one word.
// Every payload is a single 64-bit integer (floats as their bits, booleans
// and heap keys widened to a word), so the compiler treats a `Value` as a
// pair of scalars, the tag and the payload, and moves it in two registers.
// With mixed payload types it would be an opaque 16-byte aggregate, copied
// with vector moves that stall on recently written stack slots.
//
// The layout is fixed (`repr(u64)`: a word-sized tag, then the payload
// word, with the tags numbered explicitly) because JIT-compiled code reads
// and writes values in place.
#[derive(Debug, Copy, Clone)]
#[repr(u64)]
pub enum Value {
    Int(i64) = 0,
    Float(F64) = 1,
    Bool(Bool) = 2,
    /// An interned `start..end` range (see `ValueHolder::alloc_range`).
    Range(RangeKey) = 3,
    String(StringKey) = 4,
    List(ListKey) = 5,
    /// Internal mutable cell used to keep a captured local alive after its frame exits.
    Cell(ListKey) = 6,
    Tuple(TupleKey) = 7,
    Dict(DictKey) = 8,
    Module(DictKey) = 9,
    Function(FuncKey) = 10,
    Iter(IterKey) = 11,
    Task(TaskKey) = 12,
    StructDef(StructDefKey) = 13,
    StructInst(StructInstKey) = 14,
    /// Sending half of an `asyncx.channel()`.
    Sender(ChannelKey) = 15,
    /// Receiving half of an `asyncx.channel()`.
    Receiver(ChannelKey) = 16,
    Void = 17,
}

const _: () = assert!(std::mem::size_of::<Value>() == 16);

/// A float payload, stored as its bits (see [`Value`]). Compares and hashes
/// like [`FloatOrd`].
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F64(u64);

impl F64 {
    #[inline]
    pub fn new(value: f64) -> Self {
        Self(value.to_bits())
    }

    #[inline]
    pub fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

impl PartialEq for F64 {
    fn eq(&self, other: &Self) -> bool {
        FloatOrd(self.get()) == FloatOrd(other.get())
    }
}

impl Eq for F64 {}

impl Hash for F64 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        FloatOrd(self.get()).hash(state);
    }
}

impl Debug for F64 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.get())
    }
}

/// A boolean payload, one word wide (see [`Value`]).
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bool {
    False = 0,
    True = 1,
}

impl Bool {
    #[inline]
    pub fn get(self) -> bool {
        self == Bool::True
    }
}

impl From<bool> for Bool {
    #[inline]
    fn from(value: bool) -> Self {
        if value { Bool::True } else { Bool::False }
    }
}

impl Value {
    // Tags of the variants JIT-compiled code creates or tests.
    pub const TAG_INT: u64 = 0;
    pub const TAG_FLOAT: u64 = 1;
    pub const TAG_BOOL: u64 = 2;
    pub const TAG_STRING: u64 = 4;
    pub const TAG_LIST: u64 = 5;
    pub const TAG_CELL: u64 = 6;
    pub const TAG_TUPLE: u64 = 7;
    pub const TAG_MODULE: u64 = 9;
    pub const TAG_FUNCTION: u64 = 10;
    pub const TAG_STRUCT_DEF: u64 = 13;
    pub const TAG_STRUCT_INST: u64 = 14;
    pub const TAG_VOID: u64 = 17;

    /// The tag word of the value.
    #[inline]
    pub fn tag(&self) -> u64 {
        // SAFETY: `Value` is `repr(u64)`, so every value starts with its
        // tag as an initialized `u64`.
        unsafe { *(self as *const Value).cast::<u64>() }
    }

    /// The payload word of the value: an integer, the bits of a float, a
    /// boolean as 0 or 1, or a heap key. `Void` has none, and gives 0.
    #[inline]
    pub fn payload_bits(&self) -> u64 {
        match self {
            Value::Void => 0,
            // SAFETY: every other variant stores its payload as an
            // initialized word right after the tag (see `tag`).
            _ => unsafe { *(self as *const Value).cast::<u64>().add(1) },
        }
    }

    #[inline]
    pub fn bool(value: bool) -> Value {
        Value::Bool(value.into())
    }

    #[inline]
    pub fn float(value: f64) -> Value {
        Value::Float(F64::new(value))
    }
}
const _: () = assert!(std::mem::size_of::<Option<Value>>() == 16);
const _: () = assert!(std::mem::size_of::<crate::WalrusResult<Value>>() == 16);
const _: () = assert!(std::mem::size_of::<Option<TaskKey>>() == 8);

impl Value {
    /// Whether the value refers to a heap object.
    #[inline]
    pub fn is_reference(self) -> bool {
        !matches!(
            self,
            Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Void
        )
    }

    pub fn is_hashable_key(self) -> bool {
        matches!(
            self,
            Value::Int(_)
                | Value::Float(_)
                | Value::Bool(_)
                | Value::Range(_)
                | Value::String(_)
                | Value::Void
        )
    }

    pub fn get_type(&self) -> &'static str {
        match self {
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Bool(_) => "bool",
            Value::Range(_) => "range",
            Value::String(_) => "string",
            Value::List(_) => "list",
            Value::Cell(_) => "cell",
            Value::Tuple(_) => "tuple",
            Value::Dict(_) => "dict",
            Value::Module(_) => "module",
            Value::Function(_) => "function",
            Value::Iter(_) => "iter",
            Value::Task(_) => "task",
            Value::StructDef(_) => "struct",
            Value::StructInst(_) => "struct instance",
            Value::Sender(_) => "channel sender",
            Value::Receiver(_) => "channel receiver",
            Value::Void => "void",
        }
    }
}

fn exact_i64_from_float(value: f64) -> Option<i64> {
    const I64_UPPER_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;

    if !value.is_finite()
        || value.fract() != 0.0
        || value < i64::MIN as f64
        || value >= I64_UPPER_EXCLUSIVE
    {
        return None;
    }

    let integer = value as i64;
    (integer as f64 == value).then_some(integer)
}

impl PartialEq for Value {
    /// Ints and strings, the commonest dict keys, compare inline.
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Value::Int(left), Value::Int(right)) => left == right,
            (Value::String(left), Value::String(right)) => left == right,
            _ => self.eq_other(other),
        }
    }
}

impl Value {
    #[inline(never)]
    fn eq_other(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Value::Int(left), Value::Int(right)) => left == right,
            (Value::Int(left), Value::Float(right)) | (Value::Float(right), Value::Int(left)) => {
                exact_i64_from_float(right.get()) == Some(left)
            }
            (Value::Float(left), Value::Float(right)) => left == right,
            (Value::Bool(left), Value::Bool(right)) => left == right,
            (Value::Range(left), Value::Range(right)) => left == right,
            (Value::String(left), Value::String(right)) => left == right,
            (Value::List(left), Value::List(right)) => left == right,
            (Value::Cell(left), Value::Cell(right)) => left == right,
            (Value::Tuple(left), Value::Tuple(right)) => left == right,
            (Value::Dict(left), Value::Dict(right)) => left == right,
            (Value::Module(left), Value::Module(right)) => left == right,
            (Value::Function(left), Value::Function(right)) => left == right,
            (Value::Iter(left), Value::Iter(right)) => left == right,
            (Value::Task(left), Value::Task(right)) => left == right,
            (Value::StructDef(left), Value::StructDef(right)) => left == right,
            (Value::StructInst(left), Value::StructInst(right)) => left == right,
            (Value::Sender(left), Value::Sender(right)) => left == right,
            (Value::Receiver(left), Value::Receiver(right)) => left == right,
            (Value::Void, Value::Void) => true,
            _ => false,
        }
    }
}

impl Eq for Value {}

impl Hash for Value {
    /// Ints and strings, the commonest dict keys, hash inline.
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match *self {
            Value::Int(value) => {
                0u8.hash(state);
                value.hash(state);
            }
            Value::String(value) => {
                4u8.hash(state);
                value.hash(state);
            }
            _ => self.hash_other(state),
        }
    }
}

impl Value {
    #[inline(never)]
    fn hash_other<H: Hasher>(&self, state: &mut H) {
        match *self {
            Value::Int(value) => {
                0u8.hash(state);
                value.hash(state);
            }
            Value::Float(value) => {
                // Floats that equal an integer hash like that integer, so
                // `d[1]` and `d[1.0]` address the same entry.
                if let Some(integer) = exact_i64_from_float(value.get()) {
                    0u8.hash(state);
                    integer.hash(state);
                } else {
                    1u8.hash(state);
                    value.hash(state);
                }
            }
            Value::Bool(value) => {
                2u8.hash(state);
                value.get().hash(state);
            }
            Value::Range(value) => {
                3u8.hash(state);
                value.hash(state);
            }
            Value::String(value) => {
                4u8.hash(state);
                value.hash(state);
            }
            Value::List(value) => {
                5u8.hash(state);
                value.hash(state);
            }
            Value::Tuple(value) => {
                6u8.hash(state);
                value.hash(state);
            }
            Value::Dict(value) => {
                7u8.hash(state);
                value.hash(state);
            }
            Value::Module(value) => {
                8u8.hash(state);
                value.hash(state);
            }
            Value::Function(value) => {
                9u8.hash(state);
                value.hash(state);
            }
            Value::Iter(value) => {
                10u8.hash(state);
                value.hash(state);
            }
            Value::Task(value) => {
                11u8.hash(state);
                value.hash(state);
            }
            Value::StructDef(value) => {
                12u8.hash(state);
                value.hash(state);
            }
            Value::StructInst(value) => {
                13u8.hash(state);
                value.hash(state);
            }
            Value::Void => 14u8.hash(state),
            Value::Cell(value) => {
                15u8.hash(state);
                value.hash(state);
            }
            Value::Sender(value) => {
                16u8.hash(state);
                value.hash(state);
            }
            Value::Receiver(value) => {
                17u8.hash(state);
                value.hash(state);
            }
        }
    }
}

/// Debug-oriented rendering that does not consult the heap. Use
/// [`ValueHolder::stringify`](crate::arenas::ValueHolder::stringify) for the
/// user-visible representation.
impl Display for Value {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Value::Int(int) => write!(f, "{int}"),
            Value::Float(float) => write!(f, "{}", float.get()),
            Value::Bool(bool) => write!(f, "{}", bool.get()),
            Value::Void => write!(f, "void"),
            other => write!(f, "{other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_match_the_layout_jit_code_assumes() {
        assert_eq!(Value::Int(-1).tag(), Value::TAG_INT);
        assert_eq!(Value::float(1.5).tag(), Value::TAG_FLOAT);
        assert_eq!(Value::bool(true).tag(), Value::TAG_BOOL);
        assert_eq!(Value::Void.tag(), Value::TAG_VOID);
        assert_eq!(Value::String(StringKey::default()).tag(), Value::TAG_STRING);
        assert_eq!(Value::List(ListKey::default()).tag(), Value::TAG_LIST);
        assert_eq!(Value::Cell(ListKey::default()).tag(), Value::TAG_CELL);
        assert_eq!(Value::Tuple(TupleKey::default()).tag(), Value::TAG_TUPLE);
        assert_eq!(
            Value::StructDef(StructDefKey::default()).tag(),
            Value::TAG_STRUCT_DEF
        );
        assert_eq!(
            Value::StructInst(StructInstKey::default()).tag(),
            Value::TAG_STRUCT_INST
        );
        let words: [u64; 2] = unsafe { std::mem::transmute(Value::Int(-7)) };
        assert_eq!(words, [Value::TAG_INT, -7i64 as u64]);
        let words: [u64; 2] = unsafe { std::mem::transmute(Value::bool(true)) };
        assert_eq!(words, [Value::TAG_BOOL, 1]);
        let words: [u64; 2] = unsafe { std::mem::transmute(Value::float(2.0)) };
        assert_eq!(words, [Value::TAG_FLOAT, 2.0f64.to_bits()]);
        assert_eq!(Value::Int(-7).payload_bits(), -7i64 as u64);
        assert_eq!(Value::bool(true).payload_bits(), 1);
        assert_eq!(Value::Void.payload_bits(), 0);
    }
}
