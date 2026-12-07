use crate::WalrusResult;
use crate::error::WalrusError;
use crate::function::NativeFunction;
use crate::span::Span;
use crate::stdlib::SocketOp;
use crate::value::Value;
use crate::vm::VM;

use super::{NativeSpec, define_native_spec};

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::NetTcpBind,
        "std/net",
        "tcp_bind",
        &["host", "port"],
        "Bind a TCP listener and return its handle.",
        native_net_tcp_bind,
    ),
    define_native_spec(
        NativeFunction::NetTcpAccept,
        "std/net",
        "tcp_accept",
        &["listener"],
        "Accept one incoming connection and return a stream handle.",
        native_net_tcp_accept,
    ),
    define_native_spec(
        NativeFunction::NetTcpConnect,
        "std/net",
        "tcp_connect",
        &["host", "port"],
        "Connect to a TCP host/port and return a stream handle.",
        native_net_tcp_connect,
    ),
    define_native_spec(
        NativeFunction::NetTcpLocalPort,
        "std/net",
        "tcp_local_port",
        &["listener"],
        "Return the listener's local bound port.",
        native_net_tcp_local_port,
    ),
    define_native_spec(
        NativeFunction::NetTcpPeerAddr,
        "std/net",
        "tcp_peer_addr",
        &["stream"],
        "Return the remote peer address for a connected stream.",
        native_net_tcp_peer_addr,
    ),
    define_native_spec(
        NativeFunction::NetTcpStreamLocalAddr,
        "std/net",
        "tcp_stream_local_addr",
        &["stream"],
        "Return the local socket address for a connected stream.",
        native_net_tcp_stream_local_addr,
    ),
    define_native_spec(
        NativeFunction::NetTcpSetReadTimeout,
        "std/net",
        "tcp_set_read_timeout",
        &["stream", "timeout_ms"],
        "Set the stream read timeout in milliseconds, or pass void to clear it.",
        native_net_tcp_set_read_timeout,
    ),
    define_native_spec(
        NativeFunction::NetTcpSetWriteTimeout,
        "std/net",
        "tcp_set_write_timeout",
        &["stream", "timeout_ms"],
        "Set the stream write timeout in milliseconds, or pass void to clear it.",
        native_net_tcp_set_write_timeout,
    ),
    define_native_spec(
        NativeFunction::NetTcpSetNodelay,
        "std/net",
        "tcp_set_nodelay",
        &["stream", "enabled"],
        "Enable or disable TCP_NODELAY on a connected stream.",
        native_net_tcp_set_nodelay,
    ),
    define_native_spec(
        NativeFunction::NetTcpShutdown,
        "std/net",
        "tcp_shutdown",
        &["stream", "how"],
        "Shutdown the read side, write side, or both sides of a TCP stream.",
        native_net_tcp_shutdown,
    ),
    define_native_spec(
        NativeFunction::NetTcpRead,
        "std/net",
        "tcp_read",
        &["stream", "max_bytes"],
        "Read up to max_bytes from a stream; returns void on EOF.",
        native_net_tcp_read,
    ),
    define_native_spec(
        NativeFunction::NetTcpReadLine,
        "std/net",
        "tcp_read_line",
        &["stream"],
        "Read one line from a stream; returns void on EOF.",
        native_net_tcp_read_line,
    ),
    define_native_spec(
        NativeFunction::NetTcpWrite,
        "std/net",
        "tcp_write",
        &["stream", "content"],
        "Write utf8 content to a stream and return bytes written.",
        native_net_tcp_write,
    ),
    define_native_spec(
        NativeFunction::NetTcpClose,
        "std/net",
        "tcp_close",
        &["stream"],
        "Close a TCP stream handle.",
        native_net_tcp_close,
    ),
    define_native_spec(
        NativeFunction::NetTcpCloseListener,
        "std/net",
        "tcp_close_listener",
        &["listener"],
        "Close a TCP listener handle.",
        native_net_tcp_close_listener,
    ),
];

fn native_net_tcp_bind(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let host = vm.value_to_string(args[0], span)?;
    let port = vm.value_to_int(args[1], span)?;
    crate::stdlib::tcp_bind(&host, port, span)
}

fn native_net_tcp_accept(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let listener = vm.value_to_int(args[0], span)?;
    vm.socket_io(listener, SocketOp::Accept)
}

fn native_net_tcp_connect(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let host = vm.value_to_string(args[0], span)?;
    let port = vm.value_to_int(args[1], span)?;
    crate::stdlib::ensure_valid_port(port, "tcp_connect")?;
    let addr = format!("{host}:{port}");
    Ok(
        vm.spawn_io(move || match std::net::TcpStream::connect(&addr) {
            Ok(stream) => Ok(crate::value::IoResult::Stream(stream)),
            Err(err) => Err(format!(
                "net.tcp_connect: failed to connect to '{addr}': {err}"
            )),
        }),
    )
}

fn native_net_tcp_local_port(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let listener = vm.value_to_int(args[0], span)?;
    Ok(Value::Int(crate::stdlib::tcp_local_port(listener, span)?))
}

fn native_net_tcp_peer_addr(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let addr = crate::stdlib::tcp_peer_addr(stream, span)?;
    Ok(vm
        .get_heap_mut()
        .push(crate::arenas::HeapValue::String(&addr)))
}

fn native_net_tcp_stream_local_addr(
    vm: &mut VM<'_>,
    args: &[Value],
    span: Span,
) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let addr = crate::stdlib::tcp_stream_local_addr(stream, span)?;
    Ok(vm
        .get_heap_mut()
        .push(crate::arenas::HeapValue::String(&addr)))
}

fn timeout_arg(vm: &VM<'_>, value: Value, span: Span, name: &str) -> WalrusResult<Option<u64>> {
    if matches!(value, Value::Void) {
        return Ok(None);
    }
    let timeout = vm.value_to_int(value, span)?;
    if timeout < 0 {
        return Err(Box::new(WalrusError::GenericError {
            message: format!("{name} must be >= 0 or void"),
        }));
    }
    Ok(Some(timeout as u64))
}

fn native_net_tcp_set_read_timeout(
    vm: &mut VM<'_>,
    args: &[Value],
    span: Span,
) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let timeout_ms = timeout_arg(vm, args[1], span, "net.tcp_set_read_timeout")?;
    crate::stdlib::tcp_set_read_timeout(stream, timeout_ms, span)?;
    Ok(Value::Void)
}

fn native_net_tcp_set_write_timeout(
    vm: &mut VM<'_>,
    args: &[Value],
    span: Span,
) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let timeout_ms = timeout_arg(vm, args[1], span, "net.tcp_set_write_timeout")?;
    crate::stdlib::tcp_set_write_timeout(stream, timeout_ms, span)?;
    Ok(Value::Void)
}

fn native_net_tcp_set_nodelay(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let enabled = match args[1] {
        Value::Bool(enabled) => enabled.get(),
        other => {
            return Err(Box::new(WalrusError::TypeMismatch {
                expected: "bool".to_string(),
                found: other.get_type().to_string(),
                context: vm.source_ref().error_context(span),
            }));
        }
    };
    crate::stdlib::tcp_set_nodelay(stream, enabled, span)?;
    Ok(Value::Void)
}

fn native_net_tcp_shutdown(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let how = vm.value_to_string(args[1], span)?;
    crate::stdlib::tcp_shutdown(stream, &how, span)?;
    Ok(Value::Void)
}

fn native_net_tcp_read(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let max_bytes = vm.value_to_int(args[1], span)?;
    if max_bytes <= 0 {
        return Err(Box::new(WalrusError::GenericError {
            message: format!("net.tcp_read: max_bytes must be > 0, got {max_bytes}"),
        }));
    }
    vm.socket_io(stream, SocketOp::Read(max_bytes as usize))
}

fn native_net_tcp_read_line(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    vm.socket_io(stream, SocketOp::ReadLine)
}

fn native_net_tcp_write(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let content = vm.value_to_string(args[1], span)?;
    vm.socket_io(stream, SocketOp::Write(content.into_bytes()))
}

fn native_net_tcp_close(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let stream = vm.value_to_int(args[0], span)?;
    let failed = crate::stdlib::tcp_close(stream, span)?;
    vm.finish_socket_ops(failed)?;
    Ok(Value::Void)
}

fn native_net_tcp_close_listener(
    vm: &mut VM<'_>,
    args: &[Value],
    span: Span,
) -> WalrusResult<Value> {
    let listener = vm.value_to_int(args[0], span)?;
    let failed = crate::stdlib::tcp_close_listener(listener, span)?;
    vm.finish_socket_ops(failed)?;
    Ok(Value::Void)
}
