//! `std/process`: running other programs.

use std::process::{Command, Output};

use rustc_hash::FxHashMap;

use crate::WalrusResult;
use crate::arenas::HeapValue;
use crate::error::WalrusError;
use crate::function::NativeFunction;
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;

use super::helpers::{heap_string, insert_key_value, value_sequence};
use super::{NativeSpec, define_native_spec};

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::ProcessRun,
        "std/process",
        "run",
        &["program", "args"],
        "Run a program with a list of arguments and wait for it: {status, stdout, stderr}. status is void if a signal ended it.",
        native_run,
    ),
    define_native_spec(
        NativeFunction::ProcessShell,
        "std/process",
        "shell",
        &["command"],
        "Run a command line with the system shell (sh, or cmd on Windows) and wait for it: {status, stdout, stderr}.",
        native_shell,
    ),
    define_native_spec(
        NativeFunction::ProcessPid,
        "std/process",
        "pid",
        &[],
        "The id of this process.",
        native_pid,
    ),
];

fn finish(vm: &mut VM<'_>, what: &str, output: std::io::Result<Output>) -> WalrusResult<Value> {
    let output = output.map_err(|err| {
        Box::new(WalrusError::GenericError {
            message: format!("process: cannot run {what}: {err}"),
        })
    })?;
    let status = output
        .status
        .code()
        .map_or(Value::Void, |code| Value::Int(i64::from(code)));
    let stdout = heap_string(vm, &String::from_utf8_lossy(&output.stdout));
    let stderr = heap_string(vm, &String::from_utf8_lossy(&output.stderr));
    let mut dict = FxHashMap::default();
    insert_key_value(vm, &mut dict, "status", status);
    insert_key_value(vm, &mut dict, "stdout", stdout);
    insert_key_value(vm, &mut dict, "stderr", stderr);
    Ok(vm.get_heap_mut().push(HeapValue::Dict(dict)))
}

fn native_run(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let program = vm.value_to_string(args[0], span)?;
    let mut arguments = Vec::new();
    for arg in value_sequence(vm, args[1], span)? {
        arguments.push(vm.value_to_string(arg, span)?);
    }
    let output = Command::new(&program).args(&arguments).output();
    finish(vm, &program, output)
}

fn native_shell(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let command = vm.value_to_string(args[0], span)?;
    let output = if cfg!(windows) {
        Command::new("cmd").args(["/C", &command]).output()
    } else {
        Command::new("sh").args(["-c", &command]).output()
    };
    finish(vm, &command, output)
}

fn native_pid(_vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    Ok(Value::Int(i64::from(std::process::id())))
}
