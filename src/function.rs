use crate::arenas::{DictKey, ListKey, StringKey};
use crate::source_ref::SourceMap;
use crate::span::FileId;
use crate::value::Value;
use crate::vm::instruction_set::InstructionSet;
use std::fmt::Display;
use std::rc::Rc;

/// Binds functions exported from a module to that module's globals, so they
/// keep resolving global names against their own module after being imported.
#[derive(Debug, Clone)]
pub struct VmModuleBinding {
    pub module_key: DictKey,
    /// The module's values: its globals, by index (see
    /// `ValueHolder::module_values`). Code bound to the module reads and
    /// writes them in place.
    pub globals: ListKey,
    /// Interned name of each global slot, indexed like the module's globals.
    pub global_keys: Rc<[StringKey]>,
    pub source_map: SourceMap,
    pub file_id: FileId,
    pub source: Rc<str>,
    pub filename: Rc<str>,
}

/// A compiled Walrus function or closure. Heap function values and call
/// frames share it through an `Rc`, so a call costs one reference count.
#[derive(Debug, Clone)]
pub struct VmFunction {
    pub name: Rc<str>,
    pub arity: usize,
    pub is_async: bool,
    pub code: Rc<InstructionSet>,
    pub module_binding: Option<Rc<VmModuleBinding>>,
    /// How to obtain this function's closed-over cells from its defining frame.
    pub captures: Rc<[CaptureSource]>,
    /// Runtime cells captured by this particular closure instance.
    pub upvalues: Rc<[ListKey]>,
    /// Receiver captured when an instance method is extracted as a value.
    pub bound_receiver: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    Local(u32),
    Upvalue(u32),
}

impl VmFunction {
    pub fn new(name: impl Into<Rc<str>>, arity: usize, code: InstructionSet) -> Self {
        Self::new_with_async(name.into(), arity, code, false)
    }

    pub fn new_async(name: impl Into<Rc<str>>, arity: usize, code: InstructionSet) -> Self {
        Self::new_with_async(name.into(), arity, code, true)
    }

    fn new_with_async(name: Rc<str>, arity: usize, code: InstructionSet, is_async: bool) -> Self {
        Self {
            name,
            arity,
            is_async,
            code: Rc::new(code),
            module_binding: None,
            captures: Rc::from([]),
            upvalues: Rc::from([]),
            bound_receiver: None,
        }
    }

    pub fn with_captures(mut self, captures: Vec<CaptureSource>) -> Self {
        self.captures = captures.into();
        self
    }

    /// Number of arguments a caller supplies (excluding a bound receiver).
    pub fn call_arity(&self) -> usize {
        if self.bound_receiver.is_some() {
            self.arity.saturating_sub(1)
        } else {
            self.arity
        }
    }

    /// Whether a call with `argc` arguments simply enters this function: it
    /// is synchronous, has no bound receiver and takes exactly `argc`.
    #[inline]
    pub fn is_plain_call(&self, argc: usize) -> bool {
        self.arity == argc && !self.is_async && self.bound_receiver.is_none()
    }

    pub fn bind(mut self, receiver: Value) -> Self {
        self.bound_receiver = Some(receiver);
        self
    }
}

#[derive(Debug, Clone)]
pub enum WalrusFunction {
    Vm(Rc<VmFunction>),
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
    CoreChr,
    CoreOrd,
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
    ReadBytes,
    WriteBytes,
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
    // Time
    TimeNow,
    TimeNowMs,
    TimeMonotonic,
    TimeDate,
    TimeIso,
    TimeFromDate,
    TimeSleep,
    // File system and paths
    FsListDir,
    FsMkdir,
    FsRemove,
    FsRename,
    FsCopy,
    FsExists,
    FsIsFile,
    FsIsDir,
    FsSize,
    FsModified,
    PathJoin,
    PathBasename,
    PathDirname,
    PathExtension,
    PathStem,
    PathNormalize,
    PathAbsolute,
    PathIsAbsolute,
    // Processes
    ProcessRun,
    ProcessShell,
    ProcessPid,
    // Regular expressions
    RegexIsMatch,
    RegexFind,
    RegexFindAll,
    RegexReplace,
    RegexSplit,
    // Terminal
    TermRaw,
    TermKeys,
    TermSize,
    TermWrite,
    RegexEscape,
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
        match self {
            WalrusFunction::Vm(func) if func.is_async => {
                write!(f, "<async_function({})>", func.name)
            }
            WalrusFunction::Vm(func) => write!(f, "<function({})>", func.name),
            WalrusFunction::Native(func) => write!(f, "<native_function({})>", func.name()),
        }
    }
}
