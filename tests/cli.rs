//! The `walrus` command line.

use std::process::Command;

fn walrus(args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_walrus"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("walrus runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn arguments_after_the_script_go_to_the_script() {
    let script = "tests/fixtures/modules/print_args.walrus";
    assert_eq!(walrus(&[script]), format!("[{script}]\n"));
    assert_eq!(
        walrus(&["--no-jit", script, "x", "--no-jit", "-v"]),
        format!("[{script}, x, --no-jit, -v]\n")
    );
}
