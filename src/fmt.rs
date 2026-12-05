//! `walrus fmt`: format files in place, or check that they are formatted.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use walrus::format::format_checked;

pub fn run(paths: Vec<PathBuf>, check: bool) -> ExitCode {
    let paths = if paths.is_empty() {
        vec![PathBuf::from(".")]
    } else {
        paths
    };
    let mut files = Vec::new();
    let mut failed = false;
    for path in &paths {
        if let Err(err) = collect(path, &mut files) {
            eprintln!("{}: {err}", path.display());
            failed = true;
        }
    }

    let mut unformatted = 0;
    for file in &files {
        let source = match fs::read_to_string(file) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("{}: {err}", file.display());
                failed = true;
                continue;
            }
        };
        let formatted = match format_checked(&source, &file.to_string_lossy()) {
            Ok(formatted) => formatted,
            Err(err) => {
                eprintln!();
                err.write_cli(std::io::stderr().lock())
                    .unwrap_or_else(|_| eprintln!("{err}"));
                failed = true;
                continue;
            }
        };
        if formatted == source {
            continue;
        }
        unformatted += 1;
        if check {
            println!("{}", file.display());
        } else if let Err(err) = fs::write(file, formatted) {
            eprintln!("{}: {err}", file.display());
            failed = true;
        }
    }

    if check && unformatted > 0 {
        eprintln!("{unformatted} file(s) need formatting; run `walrus fmt` to fix them");
        failed = true;
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Add `path` if it is a file, or the `.walrus` files under it (skipping
/// hidden directories and `target`) if it is a directory.
fn collect(path: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if !path.is_dir() {
        fs::metadata(path)?;
        files.push(path.to_path_buf());
        return Ok(());
    }
    let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if !name.starts_with('.') && name != "target" {
                collect(&path, files)?;
            }
        } else if path.extension().is_some_and(|ext| ext == "walrus") {
            files.push(path);
        }
    }
    Ok(())
}
