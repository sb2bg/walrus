//! The REPL, driven through stdin.

use std::io::Write;
use std::process::{Command, Stdio};

/// Feed `input` to `walrus` with no script and return what it printed,
/// without the prompts.
fn repl(input: &str) -> (String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_walrus"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("walrus starts");
    child
        .stdin
        .take()
        .expect("stdin is piped")
        .write_all(input.as_bytes())
        .expect("input is written");
    let output = child.wait_with_output().expect("walrus finishes");
    assert!(output.status.success(), "the REPL exits cleanly");
    let stdout = String::from_utf8_lossy(&output.stdout)
        .replace("... ", "")
        .replace("> ", "");
    (stdout, String::from_utf8_lossy(&output.stderr).into_owned())
}

#[test]
fn definitions_persist_between_inputs() {
    let (out, err) = repl(
        "let x = 2;\nfn sq : n {\n    return n * n;\n}\nsq(x)\nx += 1;\nprintln(sq(x));\ncore.type(x)\n",
    );
    assert_eq!(out, "4\n9\nint\n");
    assert_eq!(err, "");
}

#[test]
fn final_semicolon_is_optional() {
    let (out, _) = repl("[1, 2].map(: v { return v * 10; })\nlet y = 1 +\n  2\ny * 10\n");
    assert_eq!(out, "[10, 20]\n30\n");
}

#[test]
fn errors_do_not_end_the_session() {
    let (out, err) = repl("nope(1)\nimport \"std/regex\";\nregex.is_match(\"a\", \"cat\")\n");
    assert_eq!(out, "true\n");
    assert!(err.contains("nope"), "{err}");
}

#[test]
fn exit_command_stops_reading() {
    let (out, _) = repl("1\n.exit\n2\n");
    assert_eq!(out, "1\n");
}
