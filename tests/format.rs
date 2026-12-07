//! `walrus fmt` on every program in the repository: it must keep each
//! program's meaning (checked by `format_checked`), and formatting twice
//! must change nothing more.

use std::fs;
use std::path::{Path, PathBuf};

use walrus::format::{format_checked, format_source};

fn walrus_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("directory is readable") {
        let path = entry.expect("entry is readable").path();
        if path.is_dir() {
            walrus_files(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "walrus") {
            files.push(path);
        }
    }
}

#[test]
fn formatting_keeps_meaning_and_is_idempotent() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in [
        "examples",
        "benchmarks",
        "tests/fixtures/pass",
        "src/stdlib",
    ] {
        walrus_files(&root.join(dir), &mut files);
    }
    assert!(files.len() > 100, "found {} files", files.len());
    for file in files {
        let source = fs::read_to_string(&file).expect("file is readable");
        let name = file.to_string_lossy();
        let formatted =
            format_checked(&source, &name).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(format_source(&formatted), formatted, "{name} is not stable");
    }
}
