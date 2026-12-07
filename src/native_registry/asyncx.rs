use crate::WalrusResult;
use crate::arenas::{HeapValue, TaskKey};
use crate::function::NativeFunction;
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;

use super::helpers::{
    non_negative_millis, task_key_from_value, type_mismatch_error, value_sequence,
    value_sequence_or_void,
};
use super::{NativeSpec, define_native_spec};

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::AsyncSpawn,
        "std/async",
        "spawn",
        &["callable", "args"],
        "Schedule a task from a function+args (or pass through an existing task).",
        native_async_spawn,
    ),
    define_native_spec(
        NativeFunction::AsyncSleep,
        "std/async",
        "sleep",
        &["ms"],
        "Return a task that resolves after the requested delay in milliseconds.",
        native_async_sleep,
    ),
    define_native_spec(
        NativeFunction::AsyncTimeout,
        "std/async",
        "timeout",
        &["task", "ms"],
        "Wrap a task and fail it if it does not complete before the timeout.",
        native_async_timeout,
    ),
    define_native_spec(
        NativeFunction::AsyncGather,
        "std/async",
        "gather",
        &["tasks"],
        "Return a task that resolves to a list of results once all tasks complete.",
        native_async_gather,
    ),
    define_native_spec(
        NativeFunction::AsyncRace,
        "std/async",
        "race",
        &["tasks"],
        "Return a task that resolves to the first completed result from a list of tasks.",
        native_async_race,
    ),
    define_native_spec(
        NativeFunction::AsyncAllSettled,
        "std/async",
        "all_settled",
        &["tasks"],
        "Return a task that resolves to a list of {status, value/error} dicts once all tasks settle.",
        native_async_all_settled,
    ),
    define_native_spec(
        NativeFunction::AsyncChannel,
        "std/async",
        "channel",
        &[],
        "Create a channel and return [sender, receiver] for task-to-task communication.",
        native_async_channel,
    ),
    define_native_spec(
        NativeFunction::AsyncSend,
        "std/async",
        "send",
        &["sender", "value"],
        "Send a value into a channel. Returns true on success, false if receiver is closed.",
        native_async_send,
    ),
    define_native_spec(
        NativeFunction::AsyncRecv,
        "std/async",
        "recv",
        &["receiver"],
        "Return a task that resolves to the next value from a channel.",
        native_async_recv,
    ),
    define_native_spec(
        NativeFunction::AsyncClose,
        "std/async",
        "close",
        &["endpoint"],
        "Close a channel sender or receiver. Pending receivers resolve to void and future sends return false.",
        native_async_close,
    ),
    define_native_spec(
        NativeFunction::AsyncStatus,
        "std/async",
        "status",
        &["task"],
        "Return the status of a task as a string: pending, ready, failed, or cancelled.",
        native_async_status,
    ),
    define_native_spec(
        NativeFunction::AsyncCancel,
        "std/async",
        "cancel",
        &["task"],
        "Request cancellation for a task. Returns true when cancellation was applied.",
        native_async_cancel,
    ),
    define_native_spec(
        NativeFunction::AsyncCancelled,
        "std/async",
        "cancelled",
        &["task"],
        "Return true if a task is in the cancelled state.",
        native_async_cancelled,
    ),
    define_native_spec(
        NativeFunction::AsyncYield,
        "std/async",
        "yield",
        &[],
        "Give other queued tasks a turn to run, then resume.",
        native_async_yield,
    ),
];

fn native_async_spawn(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let call_args = value_sequence_or_void(vm, args[1], span)?;
    vm.spawn_task_from_callable(args[0], call_args, span)
}

fn native_async_sleep(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let delay_ms = non_negative_millis(vm, args[0], span, "sleep milliseconds")?;
    Ok(vm.create_sleep_task(delay_ms))
}

fn native_async_timeout(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let task_key = task_key_from_value(vm, args[0], span)?;
    let timeout_ms = non_negative_millis(vm, args[1], span, "timeout milliseconds")?;
    Ok(vm.create_timeout_task(task_key, timeout_ms))
}

/// The tasks in a list or tuple of tasks.
fn task_list(vm: &VM<'_>, value: Value, span: Span) -> WalrusResult<Vec<TaskKey>> {
    value_sequence(vm, value, span)?
        .into_iter()
        .map(|item| task_key_from_value(vm, item, span))
        .collect()
}

fn native_async_gather(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let tasks = task_list(vm, args[0], span)?;
    Ok(vm.create_gather_task(tasks))
}

fn native_async_race(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let tasks = task_list(vm, args[0], span)?;
    Ok(vm.create_race_task(tasks))
}

fn native_async_all_settled(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let tasks = task_list(vm, args[0], span)?;
    Ok(vm.create_all_settled_task(tasks))
}

fn native_async_channel(vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    let (sender, receiver) = vm.get_heap_mut().create_channel();
    Ok(vm
        .get_heap_mut()
        .push(HeapValue::List(vec![sender, receiver])))
}

fn native_async_send(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let Value::Sender(channel) = args[0] else {
        return Err(type_mismatch_error(vm, "channel sender", args[0], span));
    };
    Ok(Value::bool(
        vm.get_heap_mut().channel_send(channel, args[1])?,
    ))
}

fn native_async_recv(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let Value::Receiver(channel) = args[0] else {
        return Err(type_mismatch_error(vm, "channel receiver", args[0], span));
    };
    vm.channel_recv(channel)
}

fn native_async_close(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let (Value::Sender(channel) | Value::Receiver(channel)) = args[0] else {
        return Err(type_mismatch_error(vm, "channel endpoint", args[0], span));
    };
    vm.get_heap_mut().channel_close(channel)?;
    Ok(Value::bool(true))
}

fn native_async_status(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let task_key = task_key_from_value(vm, args[0], span)?;
    let status = vm.task_status_string(task_key)?;
    Ok(vm.get_heap_mut().push(HeapValue::String(status)))
}

fn native_async_cancel(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let task_key = task_key_from_value(vm, args[0], span)?;
    Ok(Value::bool(vm.cancel_task(task_key)?))
}

fn native_async_cancelled(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let task_key = task_key_from_value(vm, args[0], span)?;
    Ok(Value::bool(vm.task_is_cancelled(task_key)?))
}

fn native_async_yield(vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    vm.run_queued_tasks()?;
    Ok(Value::Void)
}
