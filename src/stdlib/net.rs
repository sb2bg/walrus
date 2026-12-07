//! TCP sockets, driven by an event loop.
//!
//! Every socket is non-blocking and registered with one `mio` poller per
//! thread. An asynchronous operation (accept, read, write, reading an HTTP
//! request) is first tried right away, on the VM thread: when the data is
//! already there it completes without waiting. Otherwise it is parked on
//! its socket, in order behind any other operation parked there, and the
//! scheduler retries it when the poller reports the socket ready (see
//! [`poll`]). Sockets are edge-triggered: an operation is parked only after
//! the socket said it would block, so readiness is never missed.
//!
//! Connecting stays on the blocking I/O pool (it resolves host names), as
//! does file I/O; the pool wakes the poller when a job finishes.

use std::collections::{HashMap, VecDeque};
use std::io::{self, ErrorKind, Read, Write};
use std::net::Shutdown;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mio::net::{TcpListener, TcpStream};
use mio::{Events, Interest, Poll, Token};

pub use mio::Waker;

use super::NET_TABLE;
use crate::WalrusResult;
use crate::arenas::TaskKey;
use crate::error::WalrusError;
use crate::span::Span;
use crate::value::{IoResult, Value};

/// The poller's token for the waker; sockets use their handles.
const WAKER: Token = Token(usize::MAX);
/// How much a read asks the operating system for at once.
const READ_CHUNK: usize = 16 * 1024;

pub fn ensure_valid_port(port: i64, op: &str) -> WalrusResult<u16> {
    if !(0..=65535).contains(&port) {
        return Err(Box::new(WalrusError::GenericError {
            message: format!("net.{op}: invalid port {port} (expected 0..65535)"),
        }));
    }

    Ok(port as u16)
}

fn generic(message: String) -> Box<WalrusError> {
    Box::new(WalrusError::GenericError { message })
}

// ----------------------------------------------------------------------
// Sockets
// ----------------------------------------------------------------------

/// An asynchronous socket operation.
pub enum SocketOp {
    Accept,
    /// Up to this many bytes, as soon as there are any.
    Read(usize),
    /// One line, without its line ending.
    ReadLine,
    /// One HTTP request, with a body of at most this many bytes.
    ReadRequest(usize),
    Write(Vec<u8>),
}

impl SocketOp {
    fn name(&self) -> &'static str {
        match self {
            SocketOp::Accept => "net.tcp_accept",
            SocketOp::Read(_) => "net.tcp_read",
            SocketOp::ReadLine => "net.tcp_read_line",
            SocketOp::ReadRequest(_) => "http.read_request",
            SocketOp::Write(_) => "net.tcp_write",
        }
    }

    fn is_write(&self) -> bool {
        matches!(self, SocketOp::Write(_))
    }
}

/// An operation waiting for its socket.
struct Parked {
    task: TaskKey,
    op: SocketOp,
    /// How much of a write has been written.
    written: usize,
    deadline: Option<Instant>,
}

/// An operation that has finished: the task it completes and its result.
pub type Completion = (TaskKey, Result<IoResult, String>);

/// What starting an operation did.
pub enum Started {
    Done(Result<IoResult, String>),
    /// The operation waits for the socket: park it with [`park`].
    Blocked(Pending),
}

/// An operation to park, as [`start`] left it.
pub struct Pending {
    handle: i64,
    op: SocketOp,
    written: usize,
}

struct Listener {
    listener: TcpListener,
    accepts: VecDeque<Parked>,
}

struct Stream {
    stream: TcpStream,
    /// Bytes read but not yet consumed.
    buffer: Vec<u8>,
    /// The peer has closed its side.
    eof: bool,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
    reads: VecDeque<Parked>,
    writes: VecDeque<Parked>,
}

enum Socket {
    Listener(Listener),
    Stream(Stream),
}

/// The sockets of a thread, and their poller.
pub(super) struct NetState {
    poll: Poll,
    events: Events,
    waker: Arc<Waker>,
    sockets: HashMap<i64, Socket>,
    next_handle: i64,
    /// How many operations are parked.
    parked: usize,
    /// Where reads land before they join a stream's buffer.
    scratch: Box<[u8]>,
}

impl NetState {
    pub(super) fn new() -> Self {
        let poll = Poll::new().expect("cannot create the I/O poller");
        let waker =
            Arc::new(Waker::new(poll.registry(), WAKER).expect("cannot create the I/O waker"));
        Self {
            poll,
            events: Events::with_capacity(1024),
            waker,
            sockets: HashMap::new(),
            next_handle: 1,
            parked: 0,
            scratch: vec![0; READ_CHUNK].into_boxed_slice(),
        }
    }

    fn insert(&mut self, socket: Socket) -> io::Result<i64> {
        let handle = self.next_handle;
        self.next_handle += 1;
        let token = Token(handle as usize);
        let registry = self.poll.registry();
        let mut socket = socket;
        match &mut socket {
            Socket::Listener(listener) => {
                registry.register(&mut listener.listener, token, Interest::READABLE)?
            }
            Socket::Stream(stream) => registry.register(
                &mut stream.stream,
                token,
                Interest::READABLE | Interest::WRITABLE,
            )?,
        }
        self.sockets.insert(handle, socket);
        Ok(handle)
    }

    fn insert_stream(&mut self, stream: TcpStream) -> io::Result<i64> {
        self.insert(Socket::Stream(Stream {
            stream,
            buffer: Vec::new(),
            eof: false,
            read_timeout: None,
            write_timeout: None,
            reads: VecDeque::new(),
            writes: VecDeque::new(),
        }))
    }

    fn stream(&mut self, handle: i64) -> Option<&mut Stream> {
        match self.sockets.get_mut(&handle)? {
            Socket::Stream(stream) => Some(stream),
            Socket::Listener(_) => None,
        }
    }

    fn listener(&mut self, handle: i64) -> Option<&mut Listener> {
        match self.sockets.get_mut(&handle)? {
            Socket::Listener(listener) => Some(listener),
            Socket::Stream(_) => None,
        }
    }

    /// Try `op` on socket `handle` once, if nothing is parked ahead of it.
    fn start(&mut self, handle: i64, op: SocketOp) -> Result<Started, String> {
        let invalid = || match op {
            SocketOp::Accept => format!("{}: invalid listener handle {handle}", op.name()),
            _ => format!("{}: invalid stream handle {handle}", op.name()),
        };
        let mut written = 0;
        let outcome = match &op {
            SocketOp::Accept => {
                let accepted = match self.sockets.get_mut(&handle) {
                    Some(Socket::Listener(listener)) if listener.accepts.is_empty() => {
                        listener.listener.accept()
                    }
                    Some(Socket::Listener(_)) => Err(ErrorKind::WouldBlock.into()),
                    _ => return Err(invalid()),
                };
                match accepted {
                    Ok((stream, _)) => Some(
                        self.insert_stream(stream)
                            .map(IoResult::Handle)
                            .map_err(|err| format!("net.tcp_accept: accept failed: {err}")),
                    ),
                    Err(err) if err.kind() == ErrorKind::WouldBlock => None,
                    Err(err) => Some(Err(format!("net.tcp_accept: accept failed: {err}"))),
                }
            }
            _ => match self.sockets.get_mut(&handle) {
                Some(Socket::Stream(stream)) => {
                    let queue = if op.is_write() {
                        &stream.writes
                    } else {
                        &stream.reads
                    };
                    if queue.is_empty() {
                        stream.attempt(&op, &mut written, &mut self.scratch)
                    } else {
                        None
                    }
                }
                _ => return Err(invalid()),
            },
        };
        Ok(match outcome {
            Some(result) => Started::Done(result),
            None => Started::Blocked(Pending {
                handle,
                op,
                written,
            }),
        })
    }

    fn park(&mut self, pending: Pending, task: TaskKey) {
        let Pending {
            handle,
            op,
            written,
        } = pending;
        let now = Instant::now();
        let queue = match self.sockets.get_mut(&handle) {
            Some(Socket::Listener(listener)) => (&mut listener.accepts, None),
            Some(Socket::Stream(stream)) if op.is_write() => {
                (&mut stream.writes, stream.write_timeout)
            }
            Some(Socket::Stream(stream)) => (&mut stream.reads, stream.read_timeout),
            None => return,
        };
        let (queue, timeout) = queue;
        queue.push_back(Parked {
            task,
            op,
            written,
            deadline: timeout.map(|timeout| now + timeout),
        });
        self.parked += 1;
    }

    /// Retry the operations parked on socket `handle`, in order, until one
    /// blocks.
    fn progress(&mut self, handle: i64, done: &mut Vec<Completion>) {
        let Some(mut socket) = self.sockets.remove(&handle) else {
            return;
        };
        match &mut socket {
            Socket::Listener(listener) => {
                while let Some(parked) = listener.accepts.front() {
                    let result = match listener.listener.accept() {
                        Ok((stream, _)) => self
                            .insert_stream(stream)
                            .map(IoResult::Handle)
                            .map_err(|err| format!("net.tcp_accept: accept failed: {err}")),
                        Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                        Err(err) => Err(format!("net.tcp_accept: accept failed: {err}")),
                    };
                    done.push((parked.task, result));
                    listener.accepts.pop_front();
                    self.parked -= 1;
                }
            }
            Socket::Stream(stream) => {
                for writes in [false, true] {
                    loop {
                        let queue = if writes {
                            &mut stream.writes
                        } else {
                            &mut stream.reads
                        };
                        let Some(mut parked) = queue.pop_front() else {
                            break;
                        };
                        match stream.attempt(&parked.op, &mut parked.written, &mut self.scratch) {
                            Some(result) => {
                                done.push((parked.task, result));
                                self.parked -= 1;
                            }
                            None => {
                                let queue = if writes {
                                    &mut stream.writes
                                } else {
                                    &mut stream.reads
                                };
                                queue.push_front(parked);
                                break;
                            }
                        }
                    }
                }
            }
        }
        self.sockets.insert(handle, socket);
    }

    /// Fail the parked operations whose time is up.
    fn expire(&mut self, now: Instant, done: &mut Vec<Completion>) {
        for socket in self.sockets.values_mut() {
            let queues: Vec<&mut VecDeque<Parked>> = match socket {
                Socket::Listener(listener) => vec![&mut listener.accepts],
                Socket::Stream(stream) => vec![&mut stream.reads, &mut stream.writes],
            };
            for queue in queues {
                // Operations behind one that waits wait as long; time each
                // from when it was parked.
                queue.retain(|parked| match parked.deadline {
                    Some(deadline) if deadline <= now => {
                        done.push((parked.task, Err(format!("{}: timed out", parked.op.name()))));
                        false
                    }
                    _ => true,
                });
            }
        }
        self.parked = self.count_parked();
    }

    fn count_parked(&self) -> usize {
        self.sockets
            .values()
            .map(|socket| match socket {
                Socket::Listener(listener) => listener.accepts.len(),
                Socket::Stream(stream) => stream.reads.len() + stream.writes.len(),
            })
            .sum()
    }

    fn next_deadline(&self) -> Option<Instant> {
        if self.parked == 0 {
            return None;
        }
        let parked = self.sockets.values().flat_map(|socket| -> Vec<&Parked> {
            match socket {
                Socket::Listener(listener) => listener.accepts.iter().collect(),
                Socket::Stream(stream) => stream.reads.iter().chain(&stream.writes).collect(),
            }
        });
        parked.filter_map(|parked| parked.deadline).min()
    }

    /// Remove socket `handle`, failing what is parked on it.
    fn close(&mut self, handle: i64, done: &mut Vec<Completion>) -> Option<Socket> {
        let mut socket = self.sockets.remove(&handle)?;
        let registry = self.poll.registry();
        let parked: Vec<Parked> = match &mut socket {
            Socket::Listener(listener) => {
                let _ = registry.deregister(&mut listener.listener);
                listener.accepts.drain(..).collect()
            }
            Socket::Stream(stream) => {
                let _ = registry.deregister(&mut stream.stream);
                stream
                    .reads
                    .drain(..)
                    .chain(stream.writes.drain(..))
                    .collect()
            }
        };
        for parked in parked {
            self.parked -= 1;
            done.push((
                parked.task,
                Err(format!("{}: the socket was closed", parked.op.name())),
            ));
        }
        Some(socket)
    }

    /// Forget the parked operation of `task`, which was cancelled.
    fn cancel(&mut self, task: TaskKey) {
        for socket in self.sockets.values_mut() {
            match socket {
                Socket::Listener(listener) => listener.accepts.retain(|p| p.task != task),
                Socket::Stream(stream) => {
                    stream.reads.retain(|p| p.task != task);
                    stream.writes.retain(|p| p.task != task);
                }
            }
        }
        self.parked = self.count_parked();
    }
}

impl Stream {
    /// Make what progress `op` can without blocking: its result once it is
    /// done, or `None` once the socket would block.
    fn attempt(
        &mut self,
        op: &SocketOp,
        written: &mut usize,
        scratch: &mut [u8],
    ) -> Option<Result<IoResult, String>> {
        let name = op.name();
        match op {
            SocketOp::Write(data) => {
                while *written < data.len() {
                    match self.stream.write(&data[*written..]) {
                        Ok(0) => {
                            return Some(Err(format!("{name}: write failed: connection closed")));
                        }
                        Ok(n) => *written += n,
                        Err(err) if err.kind() == ErrorKind::WouldBlock => return None,
                        Err(err) if err.kind() == ErrorKind::Interrupted => {}
                        Err(err) => return Some(Err(format!("{name}: write failed: {err}"))),
                    }
                }
                Some(Ok(IoResult::ByteCount(data.len())))
            }
            SocketOp::Accept => unreachable!("streams do not accept"),
            _ => loop {
                if let Some(result) = self.take(op) {
                    return Some(result);
                }
                match self.fill(scratch) {
                    Ok(true) => {}
                    Ok(false) => return None,
                    Err(err) => return Some(Err(format!("{name}: read failed: {err}"))),
                }
            },
        }
    }

    /// Read one chunk into the buffer: whether it read anything (or found
    /// the end of the stream), or `false` if the socket would block.
    fn fill(&mut self, scratch: &mut [u8]) -> io::Result<bool> {
        loop {
            match self.stream.read(scratch) {
                Ok(n) => {
                    self.buffer.extend_from_slice(&scratch[..n]);
                    if n == 0 {
                        self.eof = true;
                    }
                    return Ok(true);
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => {}
                Err(err) if err.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(err) => return Err(err),
            }
        }
    }

    /// The result of read operation `op` from the buffer, if it has what
    /// `op` needs (or the stream has ended).
    fn take(&mut self, op: &SocketOp) -> Option<Result<IoResult, String>> {
        match *op {
            SocketOp::Read(max) => {
                if self.buffer.is_empty() {
                    return self.eof.then_some(Ok(IoResult::Void));
                }
                let n = max.min(self.buffer.len());
                Some(Ok(IoResult::Bytes(self.buffer.drain(..n).collect())))
            }
            SocketOp::ReadLine => {
                let line = match self.buffer.iter().position(|&byte| byte == b'\n') {
                    Some(end) => {
                        let mut line: Vec<u8> = self.buffer.drain(..=end).collect();
                        line.pop();
                        line
                    }
                    None if self.eof && self.buffer.is_empty() => {
                        return Some(Ok(IoResult::Void));
                    }
                    None if self.eof => std::mem::take(&mut self.buffer),
                    None => return None,
                };
                let mut line = line;
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                Some(Ok(IoResult::Bytes(line)))
            }
            SocketOp::ReadRequest(max_body) => {
                super::http_take_request(&mut self.buffer, max_body, self.eof)
                    .map(|outcome| Ok(IoResult::HttpOutcome(super::http_outcome_to_io(outcome))))
            }
            SocketOp::Accept | SocketOp::Write(_) => unreachable!("not a read"),
        }
    }
}

// ----------------------------------------------------------------------
// The event loop, for the scheduler
// ----------------------------------------------------------------------

/// Start `op` on socket `handle` (see [`Started`]); an invalid handle is an
/// error.
pub fn start(handle: i64, op: SocketOp) -> WalrusResult<Started> {
    NET_TABLE.with(|net| net.borrow_mut().start(handle, op).map_err(generic))
}

/// Park an operation that [`start`] could not finish; it completes `task`.
pub fn park(pending: Pending, task: TaskKey) {
    NET_TABLE.with(|net| net.borrow_mut().park(pending, task));
}

/// Whether any operation is parked.
pub fn has_parked() -> bool {
    NET_TABLE.with(|net| net.borrow().parked > 0)
}

/// When the next parked operation times out.
pub fn next_deadline() -> Option<Instant> {
    NET_TABLE.with(|net| net.borrow().next_deadline())
}

/// The waker that interrupts [`poll`] from another thread.
pub fn waker() -> Arc<Waker> {
    NET_TABLE.with(|net| Arc::clone(&net.borrow().waker))
}

/// Forget the parked operation of a cancelled task.
pub fn cancel(task: TaskKey) {
    NET_TABLE.with(|net| net.borrow_mut().cancel(task));
}

/// Wait up to `timeout` (forever if `None`) for sockets to become ready or
/// for the waker, and return the operations that finished.
pub fn poll(timeout: Option<Duration>) -> Vec<Completion> {
    NET_TABLE.with(|net| {
        let net = &mut *net.borrow_mut();
        let mut done = Vec::new();
        if let Err(err) = net.poll.poll(&mut net.events, timeout)
            && err.kind() != ErrorKind::Interrupted
        {
            log::warn!("I/O poll failed: {err}");
        }
        let ready: Vec<i64> = net
            .events
            .iter()
            .map(|event| event.token())
            .filter(|&token| token != WAKER)
            .map(|token| token.0 as i64)
            .collect();
        for handle in ready {
            net.progress(handle, &mut done);
        }
        if net.parked > 0 {
            net.expire(Instant::now(), &mut done);
        }
        done
    })
}

// ----------------------------------------------------------------------
// Synchronous operations
// ----------------------------------------------------------------------

/// Bind a TCP listener and return a listener handle.
pub fn tcp_bind(host: &str, port: i64, _span: Span) -> WalrusResult<Value> {
    let port = ensure_valid_port(port, "tcp_bind")?;
    let addr = format!("{host}:{port}");
    let bound = std::net::TcpListener::bind(&addr).and_then(|listener| {
        listener.set_nonblocking(true)?;
        NET_TABLE.with(|net| {
            net.borrow_mut().insert(Socket::Listener(Listener {
                listener: TcpListener::from_std(listener),
                accepts: VecDeque::new(),
            }))
        })
    });
    match bound {
        Ok(handle) => Ok(Value::Int(handle)),
        Err(err) => Err(generic(format!(
            "net.tcp_bind: failed to bind '{addr}': {err}"
        ))),
    }
}

/// Run `f` on stream `handle`, for operation `op`.
fn with_stream<T>(
    handle: i64,
    op: &str,
    f: impl FnOnce(&mut Stream) -> io::Result<T>,
) -> WalrusResult<T> {
    NET_TABLE.with(|net| {
        let mut net = net.borrow_mut();
        let stream = net
            .stream(handle)
            .ok_or_else(|| generic(format!("net.{op}: invalid stream handle {handle}")))?;
        f(stream).map_err(|err| generic(format!("net.{op}: failed: {err}")))
    })
}

/// Return the bound local port for a listener handle.
pub fn tcp_local_port(listener_handle: i64, _span: Span) -> WalrusResult<i64> {
    NET_TABLE.with(|net| {
        let mut net = net.borrow_mut();
        let listener = net.listener(listener_handle).ok_or_else(|| {
            generic(format!(
                "net.tcp_local_port: invalid listener handle {listener_handle}"
            ))
        })?;
        let addr = listener.listener.local_addr().map_err(|err| {
            generic(format!(
                "net.tcp_local_port: failed to read local addr: {err}"
            ))
        })?;
        Ok(i64::from(addr.port()))
    })
}

pub fn tcp_peer_addr(stream_handle: i64, _span: Span) -> WalrusResult<String> {
    with_stream(stream_handle, "tcp_peer_addr", |stream| {
        stream.stream.peer_addr().map(|addr| addr.to_string())
    })
}

pub fn tcp_stream_local_addr(stream_handle: i64, _span: Span) -> WalrusResult<String> {
    with_stream(stream_handle, "tcp_stream_local_addr", |stream| {
        stream.stream.local_addr().map(|addr| addr.to_string())
    })
}

/// Reads parked from now on fail after `timeout_ms`.
pub fn tcp_set_read_timeout(
    stream_handle: i64,
    timeout_ms: Option<u64>,
    _span: Span,
) -> WalrusResult<()> {
    with_stream(stream_handle, "tcp_set_read_timeout", |stream| {
        stream.read_timeout = timeout_ms.map(Duration::from_millis);
        Ok(())
    })
}

/// Writes parked from now on fail after `timeout_ms`.
pub fn tcp_set_write_timeout(
    stream_handle: i64,
    timeout_ms: Option<u64>,
    _span: Span,
) -> WalrusResult<()> {
    with_stream(stream_handle, "tcp_set_write_timeout", |stream| {
        stream.write_timeout = timeout_ms.map(Duration::from_millis);
        Ok(())
    })
}

pub fn tcp_set_nodelay(stream_handle: i64, enabled: bool, _span: Span) -> WalrusResult<()> {
    with_stream(stream_handle, "tcp_set_nodelay", |stream| {
        stream.stream.set_nodelay(enabled)
    })
}

pub fn tcp_shutdown(stream_handle: i64, how: &str, _span: Span) -> WalrusResult<()> {
    let shutdown = match how {
        "read" => Shutdown::Read,
        "write" => Shutdown::Write,
        "both" => Shutdown::Both,
        _ => {
            return Err(generic(format!(
                "net.tcp_shutdown: invalid mode '{how}', expected 'read', 'write', or 'both'"
            )));
        }
    };
    with_stream(stream_handle, "tcp_shutdown", |stream| {
        stream.stream.shutdown(shutdown)
    })
}

/// Close a stream handle; returns the parked operations it failed.
pub fn tcp_close(stream_handle: i64, _span: Span) -> WalrusResult<Vec<Completion>> {
    close(stream_handle, false).ok_or_else(|| {
        generic(format!(
            "net.tcp_close: invalid stream handle {stream_handle}"
        ))
    })
}

/// Close a listener handle; returns the parked operations it failed.
pub fn tcp_close_listener(listener_handle: i64, _span: Span) -> WalrusResult<Vec<Completion>> {
    close(listener_handle, true).ok_or_else(|| {
        generic(format!(
            "net.tcp_close_listener: invalid listener handle {listener_handle}"
        ))
    })
}

fn close(handle: i64, listener: bool) -> Option<Vec<Completion>> {
    NET_TABLE.with(|net| {
        let mut net = net.borrow_mut();
        let is_listener = matches!(net.sockets.get(&handle)?, Socket::Listener(_));
        if is_listener != listener {
            return None;
        }
        let mut done = Vec::new();
        if let Some(Socket::Stream(stream)) = net.close(handle, &mut done) {
            let _ = stream.stream.shutdown(Shutdown::Both);
        }
        Some(done)
    })
}

/// Close a socket the VM no longer needs (an accepted stream nobody awaits).
pub fn close_quietly(handle: i64) {
    NET_TABLE.with(|net| {
        let mut done = Vec::new();
        net.borrow_mut().close(handle, &mut done);
    });
}

/// Take over a connected stream (from the blocking pool) and return its
/// handle.
pub fn store_tcp_stream(stream: std::net::TcpStream) -> io::Result<i64> {
    stream.set_nonblocking(true)?;
    NET_TABLE.with(|net| net.borrow_mut().insert_stream(TcpStream::from_std(stream)))
}
