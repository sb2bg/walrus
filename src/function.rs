use crate::arenas::{DictKey, ListKey};
use crate::source_ref::SourceMap;
use crate::span::FileId;
use crate::value::Value;
use crate::vm::instruction_set::InstructionSet;
use std::fmt::Display;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub struct VmModuleBinding {
    pub module_key: DictKey,
    pub global_names: Rc<Vec<String>>,
    pub global_values: Rc<Vec<Value>>,
    pub source_map: SourceMap,
    pub file_id: FileId,
    pub source: Rc<str>,
    pub filename: Rc<str>,
}

#[derive(Debug, Clone)]
pub struct VmFunction {
    pub name: String,
    pub arity: usize,
    pub is_async: bool,
    pub code: Rc<InstructionSet>,
    pub module_binding: Option<Rc<VmModuleBinding>>,
    /// How to obtain this function's closed-over cells from its defining frame.
    pub captures: Vec<CaptureSource>,
    /// Runtime cells captured by this particular closure instance.
    pub upvalues: Vec<ListKey>,
    /// Receiver captured when an instance method is extracted as a value.
    pub bound_receiver: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    Local(u32),
    Upvalue(u32),
}

impl VmFunction {
    pub fn new(name: String, arity: usize, code: InstructionSet) -> Self {
        Self::new_with_async(name, arity, code, false)
    }

    pub fn new_async(name: String, arity: usize, code: InstructionSet) -> Self {
        Self::new_with_async(name, arity, code, true)
    }

    fn new_with_async(name: String, arity: usize, code: InstructionSet, is_async: bool) -> Self {
        Self {
            name,
            arity,
            is_async,
            code: Rc::new(code),
            module_binding: None,
            captures: Vec::new(),
            upvalues: Vec::new(),
            bound_receiver: None,
        }
    }

    pub fn with_captures(mut self, captures: Vec<CaptureSource>) -> Self {
        self.captures = captures;
        self
    }

    pub fn call_arity(&self) -> usize {
        if self.bound_receiver.is_some() {
            self.arity.saturating_sub(1)
        } else {
            self.arity
        }
    }

    pub fn bind(mut self, receiver: Value) -> Self {
        self.bound_receiver = Some(receiver);
        self
    }
}

#[derive(Debug, Clone)]
pub enum WalrusFunction {
    Vm(VmFunction),
    Native(NativeFunction),
}

/// Native function ID for stdlib functions callable from VM
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeFunction {
    // Core
    CoreLen,
    CoreIter,
    CoreStr,
    CoreType,
    CoreInput,
    CoreGc,
    CoreHeapStats,
    CoreGcThreshold,
    CoreTimestamp,
    // Async primitives
    AsyncSpawn,
    AsyncSleep,
    AsyncTimeout,
    AsyncGather,
    AsyncRace,
    AsyncAllSettled,
    AsyncStatus,
    AsyncCancel,
    AsyncCancelled,
    AsyncYield,
    AsyncChannel,
    AsyncSend,
    AsyncRecv,
    AsyncClose,
    // File I/O
    FileOpen,
    FileRead,
    FileReadLine,
    FileWrite,
    FileClose,
    FileExists,
    ReadFile,
    WriteFile,
    // System
    EnvGet,
    Args,
    Cwd,
    Exit,
    // Networking
    NetTcpBind,
    NetTcpAccept,
    NetTcpConnect,
    NetTcpLocalPort,
    NetTcpPeerAddr,
    NetTcpStreamLocalAddr,
    NetTcpSetReadTimeout,
    NetTcpSetWriteTimeout,
    NetTcpSetNodelay,
    NetTcpShutdown,
    NetTcpRead,
    NetTcpReadLine,
    NetTcpWrite,
    NetTcpClose,
    NetTcpCloseListener,
    // HTTP
    HttpParseRequestLine,
    HttpParseQuery,
    HttpParseQueryPairs,
    HttpNormalizePath,
    HttpMatchRoute,
    HttpStatusText,
    HttpResponse,
    HttpResponseWithHeaders,
    HttpMakeResponse,
    HttpMakeResponseWithHeaders,
    HttpSerializeResponse,
    HttpReadRequest,
    // Math
    MathPi,
    MathE,
    MathTau,
    MathInf,
    MathNaN,
    MathAbs,
    MathSign,
    MathMin,
    MathMax,
    MathClamp,
    MathFloor,
    MathCeil,
    MathRound,
    MathTrunc,
    MathFract,
    MathSqrt,
    MathCbrt,
    MathPow,
    MathHypot,
    MathSin,
    MathCos,
    MathTan,
    MathAsin,
    MathAcos,
    MathAtan,
    MathAtan2,
    MathExp,
    MathLn,
    MathLog2,
    MathLog10,
    MathLog,
    MathLerp,
    MathDegrees,
    MathRadians,
    MathIsFinite,
    MathIsNaN,
    MathIsInf,
    MathSeed,
    MathRandFloat,
    MathRandBool,
    MathRandInt,
    MathRandRange,
    // JSON
    JsonEncode,
    JsonDecode,
}

impl NativeFunction {
    pub fn name(&self) -> &'static str {
        crate::native_registry::native_spec(*self).name
    }

    pub fn arity(&self) -> usize {
        crate::native_registry::native_spec(*self).arity
    }

    pub fn module(&self) -> &'static str {
        crate::native_registry::native_spec(*self).module
    }

    pub fn params(&self) -> &'static [&'static str] {
        crate::native_registry::native_spec(*self).params
    }

    pub fn docs(&self) -> &'static str {
        crate::native_registry::native_spec(*self).docs
    }
}

impl Display for WalrusFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}",
            match self {
                WalrusFunction::Vm(func) => {
                    if func.is_async {
                        format!("<async_function({})>", func.name)
                    } else {
                        format!("<function({})>", func.name)
                    }
                }
                WalrusFunction::Native(func) => format!("<native_function({})>", func.name()),
            }
        )
    }
}

impl PartialEq for WalrusFunction {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (WalrusFunction::Vm(f1), WalrusFunction::Vm(f2)) => cmp(f1, f2),
            (WalrusFunction::Native(f1), WalrusFunction::Native(f2)) => f1 == f2,
            _ => false,
        }
    }
}

fn cmp<T>(a1: &T, a2: &T) -> bool {
    std::ptr::eq(a1, a2)
}
