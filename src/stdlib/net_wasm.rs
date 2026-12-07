//! `std/net` built for WebAssembly (the playground), where a page cannot
//! open sockets: the same interface as `net.rs`, with every socket
//! operation failing. Waiting for timers spins on the page's clock.

// The interface mirrors `net.rs`, and not all of it is used here.
#![allow(dead_code)]

use std::io;
use std::sync::Arc;
use std::time::Duration;

use crate::WalrusResult;
use crate::arenas::TaskKey;
use crate::error::WalrusError;
use crate::host::Instant;
use crate::span::Span;
use crate::value::{IoResult, Value};

fn unsupported(op: &str) -> Box<WalrusError> {
    Box::new(WalrusError::GenericError {
        message: format!("{op}: sockets are not available in the browser"),
    })
}

pub fn ensure_valid_port(port: i64, op: &str) -> WalrusResult<u16> {
    if !(0..=65535).contains(&port) {
        return Err(Box::new(WalrusError::GenericError {
            message: format!("net.{op}: invalid port {port} (expected 0..65535)"),
        }));
    }
    Ok(port as u16)
}

/// An asynchronous socket operation.
pub enum SocketOp {
    Accept,
    Read(usize),
    ReadLine,
    ReadRequest(usize),
    Write(Vec<u8>),
}

/// An operation that has finished: the task it completes and its result.
pub type Completion = (TaskKey, Result<IoResult, String>);

/// What starting an operation did.
pub enum Started {
    Done(Result<IoResult, String>),
    Blocked(Pending),
}

/// An operation to park; never made here.
pub struct Pending;

/// Wakes the event loop; there is nothing to wake here.
pub struct Waker;

impl Waker {
    pub fn wake(&self) -> io::Result<()> {
        Ok(())
    }
}

/// The sockets of a thread: none.
pub(super) struct NetState {
    waker: Arc<Waker>,
}

impl NetState {
    pub(super) fn new() -> Self {
        NetState {
            waker: Arc::new(Waker),
        }
    }
}

pub fn start(_handle: i64, op: SocketOp) -> WalrusResult<Started> {
    let name = match op {
        SocketOp::Accept => "net.tcp_accept",
        SocketOp::Read(_) => "net.tcp_read",
        SocketOp::ReadLine => "net.tcp_read_line",
        SocketOp::ReadRequest(_) => "http.read_request",
        SocketOp::Write(_) => "net.tcp_write",
    };
    Err(unsupported(name))
}

pub fn park(_pending: Pending, _task: TaskKey) {}

pub fn has_parked() -> bool {
    false
}

pub fn next_deadline() -> Option<Instant> {
    None
}

pub fn waker() -> Arc<Waker> {
    super::NET_TABLE.with(|net| Arc::clone(&net.borrow().waker))
}

pub fn cancel(_task: TaskKey) {}

/// Wait out `timeout`, as polling sockets would: there are none to report.
pub fn poll(timeout: Option<Duration>) -> Vec<Completion> {
    if let Some(timeout) = timeout {
        crate::host::sleep(timeout);
    }
    Vec::new()
}

pub fn tcp_bind(_host: &str, _port: i64, _span: Span) -> WalrusResult<Value> {
    Err(unsupported("net.tcp_bind"))
}

pub fn tcp_local_port(_listener_handle: i64, _span: Span) -> WalrusResult<i64> {
    Err(unsupported("net.tcp_local_port"))
}

pub fn tcp_peer_addr(_stream_handle: i64, _span: Span) -> WalrusResult<String> {
    Err(unsupported("net.tcp_peer_addr"))
}

pub fn tcp_stream_local_addr(_stream_handle: i64, _span: Span) -> WalrusResult<String> {
    Err(unsupported("net.tcp_stream_local_addr"))
}

pub fn tcp_set_read_timeout(
    _stream_handle: i64,
    _timeout_ms: Option<u64>,
    _span: Span,
) -> WalrusResult<()> {
    Err(unsupported("net.tcp_set_read_timeout"))
}

pub fn tcp_set_write_timeout(
    _stream_handle: i64,
    _timeout_ms: Option<u64>,
    _span: Span,
) -> WalrusResult<()> {
    Err(unsupported("net.tcp_set_write_timeout"))
}

pub fn tcp_set_nodelay(_stream_handle: i64, _enabled: bool, _span: Span) -> WalrusResult<()> {
    Err(unsupported("net.tcp_set_nodelay"))
}

pub fn tcp_shutdown(_stream_handle: i64, _how: &str, _span: Span) -> WalrusResult<()> {
    Err(unsupported("net.tcp_shutdown"))
}

pub fn tcp_close(_stream_handle: i64, _span: Span) -> WalrusResult<Vec<Completion>> {
    Err(unsupported("net.tcp_close"))
}

pub fn tcp_close_listener(_listener_handle: i64, _span: Span) -> WalrusResult<Vec<Completion>> {
    Err(unsupported("net.tcp_close_listener"))
}

pub fn close_quietly(_handle: i64) {}

pub fn store_tcp_stream(_stream: std::net::TcpStream) -> io::Result<i64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "sockets are not available in the browser",
    ))
}
