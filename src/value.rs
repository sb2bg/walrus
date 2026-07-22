use std::fmt;
use std::fmt::{Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::mpsc;
use std::time::Instant;

use float_ord::FloatOrd;

use crate::WalrusResult;
use crate::arenas::{
    DictKey, FuncKey, IterKey, ListKey, Resolve, StringKey, StructDefKey, StructInstKey, TaskKey,
    TupleKey, ValueHolder,
};
use crate::iter::{CollectionIter, DictIter, RangeIter, StrIter, ValueIterator};
use crate::range::RangeValue;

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
    Listener(std::net::TcpListener),
    Bytes(Vec<u8>),
    ByteCount(usize),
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
pub enum ValueIter {
    Range(RangeIter),
    Collection(CollectionIter),
    Dict(DictIter),
    Str(StrIter),
}

impl ValueIter {
    pub fn referenced_value(&self) -> Option<Value> {
        match self {
            ValueIter::Range(_) => None,
            ValueIter::Collection(iter) => Some(iter.source_value()),
            ValueIter::Dict(iter) => Some(iter.source_value()),
            ValueIter::Str(iter) => Some(iter.source_value()),
        }
    }
}

impl ValueIterator for ValueIter {
    fn next(&mut self, arena: &mut ValueHolder) -> Option<Value> {
        match self {
            ValueIter::Range(iter) => iter.next(arena),
            ValueIter::Collection(iter) => iter.next(arena),
            ValueIter::Dict(iter) => iter.next(arena),
            ValueIter::Str(iter) => iter.next(arena),
        }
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
    /// Waiting for a value from a user-facing async channel.
    UserRecv {
        channel_id: usize,
    },
    Ready(Value),
    Failed(Value),
    Cancelled,
}

#[derive(Debug, Copy, Clone)]
pub enum Value {
    // todo: consolidate ints and floats into single number type
    Int(i64),
    Float(FloatOrd<f64>),
    Bool(bool),
    Range(RangeValue),
    String(StringKey),
    List(ListKey),
    /// Internal mutable cell used to keep a captured local alive after its frame exits.
    Cell(ListKey),
    Tuple(TupleKey),
    Dict(DictKey),
    Module(DictKey),
    Function(FuncKey),
    Iter(IterKey),
    Task(TaskKey),
    StructDef(StructDefKey),
    StructInst(StructInstKey),
    Void,
}

impl Value {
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

    pub fn get_type(&self) -> &str {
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
            Value::Void => "void",
        }
    }

    pub fn is_truthy(self) -> WalrusResult<bool> {
        Ok(match self {
            Value::Void => false,
            Value::Bool(b) => b,
            Value::Int(i) => i != 0,
            Value::Float(FloatOrd(f)) => f != 0.0,
            Value::String(s) => !s.resolve()?.is_empty(),
            Value::List(l) => !l.resolve()?.is_empty(),
            Value::Cell(cell) => cell
                .resolve()?
                .first()
                .copied()
                .unwrap_or(Value::Void)
                .is_truthy()?,
            Value::Tuple(t) => !t.resolve()?.is_empty(),
            Value::Dict(d) => !d.resolve()?.is_empty(),
            Value::Module(d) => !d.resolve()?.is_empty(),
            Value::Range(r) => !r.is_empty(),
            Value::Function(_) => true,
            Value::Iter(_) => true,
            Value::Task(_) => true,
            Value::StructDef(_) => true,
            Value::StructInst(_) => true,
        })
    }

    pub fn stringify(self) -> WalrusResult<String> {
        Ok(match self {
            Value::Int(i) => i.to_string(),
            Value::Float(FloatOrd(f)) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Range(r) => r.to_string(),
            Value::String(s) => s.resolve()?.to_string(),
            Value::List(l) => {
                let list = l.resolve()?;
                let mut s = String::new();

                s.push('[');

                for (i, item) in list.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&item.stringify()?);
                }

                s.push(']');
                s
            }
            Value::Cell(cell) => cell
                .resolve()?
                .first()
                .copied()
                .unwrap_or(Value::Void)
                .stringify()?,
            Value::Tuple(t) => {
                let tuple = t.resolve()?;
                let mut s = String::new();

                s.push('(');

                for (i, item) in tuple.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&item.stringify()?);
                }

                s.push(')');
                s
            }
            Value::Dict(d) => {
                let dict = d.resolve()?;
                let mut s = String::new();
                let mut entries = Vec::with_capacity(dict.len());

                s.push('{');

                for (&key, &value) in &dict {
                    entries.push((key.stringify()?, value));
                }
                entries.sort_by(|(left, _), (right, _)| left.cmp(right));

                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(key);
                    s.push_str(": ");
                    s.push_str(&value.stringify()?);
                }

                s.push('}');
                s
            }
            Value::Module(d) => {
                let dict = d.resolve()?;
                let mut s = String::new();
                let mut entries = Vec::with_capacity(dict.len());

                s.push('{');

                for (&key, &value) in &dict {
                    entries.push((key.stringify()?, value));
                }
                entries.sort_by(|(left, _), (right, _)| left.cmp(right));

                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(key);
                    s.push_str(": ");
                    s.push_str(&value.stringify()?);
                }

                s.push('}');
                s
            }
            Value::Function(f) => {
                let func = f.resolve()?;
                func.to_string()
            }
            Value::Iter(_) => "iter".to_string(),
            Value::Task(task) => {
                use crate::arenas::with_arena;
                with_arena(|arena| -> crate::WalrusResult<String> {
                    let task = arena.get_task(task)?;
                    let state = match task {
                        AsyncTask::Pending { .. } => "pending",
                        AsyncTask::Sleep { .. } => "pending",
                        AsyncTask::Timeout { .. } => "pending",
                        AsyncTask::Gather { .. } => "pending",
                        AsyncTask::Race { .. } => "pending",
                        AsyncTask::AllSettled { .. } => "pending",
                        AsyncTask::Channel(_) => "pending",
                        AsyncTask::UserRecv { .. } => "pending",
                        AsyncTask::Ready(_) => "ready",
                        AsyncTask::Failed(_) => "failed",
                        AsyncTask::Cancelled => "cancelled",
                    };
                    Ok(format!("<task:{state}>"))
                })?
            }
            Value::StructDef(s) => {
                use crate::arenas::with_arena;
                with_arena(|arena| arena.get_struct_def(s).map(|def| def.to_string()))?
            }
            Value::StructInst(s) => {
                use crate::arenas::with_arena;
                with_arena(|arena| arena.get_struct_inst(s).map(|inst| inst.to_string()))?
            }
            Value::Void => "void".to_string(),
        })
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
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Value::Int(left), Value::Int(right)) => left == right,
            (Value::Int(left), Value::Float(FloatOrd(right)))
            | (Value::Float(FloatOrd(right)), Value::Int(left)) => {
                exact_i64_from_float(right) == Some(left)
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
            (Value::Void, Value::Void) => true,
            _ => false,
        }
    }
}

impl Eq for Value {}

impl Hash for Value {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match *self {
            Value::Int(value) => {
                0u8.hash(state);
                value.hash(state);
            }
            Value::Float(FloatOrd(value)) => {
                if let Some(integer) = exact_i64_from_float(value) {
                    0u8.hash(state);
                    integer.hash(state);
                } else {
                    1u8.hash(state);
                    FloatOrd(value).hash(state);
                }
            }
            Value::Bool(value) => {
                2u8.hash(state);
                value.hash(state);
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
            Value::Cell(value) => {
                15u8.hash(state);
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
        }
    }
}

// fixme: maybe replace with a to_string method, not impl
impl Display for Value {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Value::Int(int) => write!(f, "{}", int),
            Value::Float(FloatOrd(float)) => write!(f, "{}", float),
            Value::Bool(bool) => write!(f, "{}", bool),
            Value::Range(range) => write!(f, "{}", range),
            Value::String(str) => write!(f, "{:?}", str),
            Value::List(list) => write!(f, "{:?}", list),
            Value::Cell(cell) => write!(f, "<cell:{:?}>", cell),
            Value::Tuple(tuple) => write!(f, "{:?}", tuple),
            Value::Dict(dict) => write!(f, "{:?}", dict),
            Value::Module(module) => write!(f, "{:?}", module),
            Value::Function(func) => write!(f, "{:?}", func),
            Value::Iter(iter) => write!(f, "{:?}", iter),
            Value::Task(task) => write!(f, "{:?}", task),
            Value::StructDef(s) => write!(f, "{:?}", s),
            Value::StructInst(s) => write!(f, "{:?}", s),
            Value::Void => write!(f, "void"),
        }
    }
}
