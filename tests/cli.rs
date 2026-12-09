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

/// A directory of its own under the system's temporary directory, removed
/// when dropped.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("walrus-cli-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_built_program_runs_without_its_sources() {
    let dir = TempDir::new("build");
    let program = dir.0.join(if cfg!(windows) { "app.exe" } else { "app" });
    let built = walrus(&[
        "build",
        "tests/bundle/app/main.walrus",
        "-o",
        program.to_str().unwrap(),
    ]);
    assert!(
        built.starts_with(&format!("Built {} (4 files, ", program.display())),
        "{built}"
    );

    // Run from elsewhere, where none of the program's files are.
    let output = Command::new(&program)
        .args(["one", "two words", "--no-jit"])
        .current_dir(&dir.0)
        .output()
        .expect("the built program runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        [
            "hello, 4 arguments!",
            "hello, again!",
            "from a package",
            "one",
            "two words",
            "--no-jit",
        ]
    );
}

#[test]
fn a_built_program_names_its_files_in_errors() {
    let dir = TempDir::new("errors");
    std::fs::create_dir_all(dir.0.join("game/src")).unwrap();
    std::fs::write(
        dir.0.join("game/src/main.walrus"),
        "import \"helper\";\nhelper.fail();\n",
    )
    .unwrap();
    std::fs::write(
        dir.0.join("game/src/helper.walrus"),
        "fn fail : {\n    throw \"no\";\n}\n",
    )
    .unwrap();
    let build = || {
        Command::new(env!("CARGO_BIN_EXE_walrus"))
            .args(["build", "src/main.walrus"])
            .current_dir(dir.0.join("game"))
            .output()
            .unwrap()
    };

    // Named after the directory of its main.walrus, which is in the way
    // (except on Windows, where the program is src.exe).
    let output = build();
    if cfg!(windows) {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    } else {
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("which is a directory"), "{stderr}");
    }

    // From where there is no `src` in the way.
    let output = Command::new(env!("CARGO_BIN_EXE_walrus"))
        .args(["build", "game/src/main.walrus"])
        .current_dir(&dir.0)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::remove_dir_all(dir.0.join("game")).unwrap();

    let program = dir.0.join(if cfg!(windows) { "src.exe" } else { "src" });
    let output = Command::new(&program).output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("helper.walrus:2:"), "{stderr}");
}

#[test]
fn building_fails_on_a_missing_import_or_a_compile_error() {
    let dir = TempDir::new("failures");
    let check = |source: &str, expected: &str| {
        std::fs::write(dir.0.join("main.walrus"), source).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_walrus"))
            .args(["build", "main.walrus"])
            .current_dir(&dir.0)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{stderr}");
        assert!(!dir.0.join("main").exists() && !dir.0.join("main.exe").exists());
    };
    check("fn f : {\n    import \"missing\";\n}\n", "missing.walrus");
    check("println(undefined_name);\n", "undefined_name");
}
