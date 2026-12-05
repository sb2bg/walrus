//! `std/fs` (the file system) and `std/path` (path strings).

use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::WalrusResult;
use crate::arenas::HeapValue;
use crate::error::WalrusError;
use crate::function::NativeFunction;
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;

use super::helpers::{heap_string, value_sequence};
use super::{NativeSpec, define_native_spec};

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::FsListDir,
        "std/fs",
        "list_dir",
        &["path"],
        "The names of the entries of a directory, sorted.",
        native_list_dir,
    ),
    define_native_spec(
        NativeFunction::FsMkdir,
        "std/fs",
        "mkdir",
        &["path"],
        "Create a directory and any missing parents; no error if it exists.",
        native_mkdir,
    ),
    define_native_spec(
        NativeFunction::FsRemove,
        "std/fs",
        "remove",
        &["path"],
        "Remove a file or an empty directory.",
        native_remove,
    ),
    define_native_spec(
        NativeFunction::FsRename,
        "std/fs",
        "rename",
        &["from", "to"],
        "Move or rename a file or directory.",
        native_rename,
    ),
    define_native_spec(
        NativeFunction::FsCopy,
        "std/fs",
        "copy",
        &["from", "to"],
        "Copy a file, returning the number of bytes copied.",
        native_copy,
    ),
    define_native_spec(
        NativeFunction::FsExists,
        "std/fs",
        "exists",
        &["path"],
        "Whether anything exists at the path.",
        native_exists,
    ),
    define_native_spec(
        NativeFunction::FsIsFile,
        "std/fs",
        "is_file",
        &["path"],
        "Whether the path is a file.",
        native_is_file,
    ),
    define_native_spec(
        NativeFunction::FsIsDir,
        "std/fs",
        "is_dir",
        &["path"],
        "Whether the path is a directory.",
        native_is_dir,
    ),
    define_native_spec(
        NativeFunction::FsSize,
        "std/fs",
        "size",
        &["path"],
        "The size of a file in bytes.",
        native_size,
    ),
    define_native_spec(
        NativeFunction::FsModified,
        "std/fs",
        "modified",
        &["path"],
        "When a file was last changed, in seconds since the Unix epoch.",
        native_modified,
    ),
    define_native_spec(
        NativeFunction::PathJoin,
        "std/path",
        "join",
        &["parts"],
        "Join a list of path parts with the platform's separator.",
        native_path_join,
    ),
    define_native_spec(
        NativeFunction::PathBasename,
        "std/path",
        "basename",
        &["path"],
        "The last part of a path (`void` if none).",
        native_basename,
    ),
    define_native_spec(
        NativeFunction::PathDirname,
        "std/path",
        "dirname",
        &["path"],
        "The path without its last part (`void` if none).",
        native_dirname,
    ),
    define_native_spec(
        NativeFunction::PathExtension,
        "std/path",
        "extension",
        &["path"],
        "The extension of the last part, without the dot (`void` if none).",
        native_extension,
    ),
    define_native_spec(
        NativeFunction::PathStem,
        "std/path",
        "stem",
        &["path"],
        "The last part without its extension (`void` if none).",
        native_stem,
    ),
    define_native_spec(
        NativeFunction::PathNormalize,
        "std/path",
        "normalize",
        &["path"],
        "Remove `.` parts and resolve `..` where possible, without touching the file system.",
        native_normalize,
    ),
    define_native_spec(
        NativeFunction::PathAbsolute,
        "std/path",
        "absolute",
        &["path"],
        "The path made absolute against the working directory, normalized.",
        native_absolute,
    ),
    define_native_spec(
        NativeFunction::PathIsAbsolute,
        "std/path",
        "is_absolute",
        &["path"],
        "Whether the path is absolute.",
        native_is_absolute,
    ),
];

fn io_error(action: &str, path: &str, err: std::io::Error) -> Box<WalrusError> {
    Box::new(WalrusError::GenericError {
        message: format!("{action} '{path}': {err}"),
    })
}

fn optional_string(vm: &mut VM<'_>, text: Option<&str>) -> Value {
    match text {
        Some(text) => heap_string(vm, text),
        None => Value::Void,
    }
}

fn native_list_dir(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let mut names = Vec::new();
    let entries = fs::read_dir(&path).map_err(|err| io_error("fs.list_dir", &path, err))?;
    for entry in entries {
        let entry = entry.map_err(|err| io_error("fs.list_dir", &path, err))?;
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    names.sort();
    let names = names.iter().map(|name| heap_string(vm, name)).collect();
    Ok(vm.get_heap_mut().push(HeapValue::List(names)))
}

fn native_mkdir(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    fs::create_dir_all(&path).map_err(|err| io_error("fs.mkdir", &path, err))?;
    Ok(Value::Void)
}

fn native_remove(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let removed = if Path::new(&path).is_dir() {
        fs::remove_dir(&path)
    } else {
        fs::remove_file(&path)
    };
    removed.map_err(|err| io_error("fs.remove", &path, err))?;
    Ok(Value::Void)
}

fn native_rename(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let from = vm.value_to_string(args[0], span)?;
    let to = vm.value_to_string(args[1], span)?;
    fs::rename(&from, &to).map_err(|err| io_error("fs.rename", &from, err))?;
    Ok(Value::Void)
}

fn native_copy(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let from = vm.value_to_string(args[0], span)?;
    let to = vm.value_to_string(args[1], span)?;
    let bytes = fs::copy(&from, &to).map_err(|err| io_error("fs.copy", &from, err))?;
    Ok(Value::Int(bytes as i64))
}

fn native_exists(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    Ok(Value::bool(Path::new(&path).exists()))
}

fn native_is_file(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    Ok(Value::bool(Path::new(&path).is_file()))
}

fn native_is_dir(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    Ok(Value::bool(Path::new(&path).is_dir()))
}

fn native_size(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let metadata = fs::metadata(&path).map_err(|err| io_error("fs.size", &path, err))?;
    Ok(Value::Int(metadata.len() as i64))
}

fn native_modified(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let modified = fs::metadata(&path)
        .and_then(|metadata| metadata.modified())
        .map_err(|err| io_error("fs.modified", &path, err))?;
    let seconds = match modified.duration_since(std::time::UNIX_EPOCH) {
        Ok(since) => since.as_secs_f64(),
        Err(before) => -before.duration().as_secs_f64(),
    };
    Ok(Value::float(seconds))
}

fn native_path_join(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let mut joined = PathBuf::new();
    for part in value_sequence(vm, args[0], span)? {
        joined.push(vm.value_to_string(part, span)?);
    }
    Ok(heap_string(vm, &joined.to_string_lossy()))
}

fn native_basename(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let name = Path::new(&path)
        .file_name()
        .map(|name| name.to_string_lossy());
    Ok(optional_string(vm, name.as_deref()))
}

fn native_dirname(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let parent = Path::new(&path)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(|parent| parent.to_string_lossy());
    Ok(optional_string(vm, parent.as_deref()))
}

fn native_extension(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let extension = Path::new(&path)
        .extension()
        .map(|ext| ext.to_string_lossy());
    Ok(optional_string(vm, extension.as_deref()))
}

fn native_stem(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let stem = Path::new(&path)
        .file_stem()
        .map(|stem| stem.to_string_lossy());
    Ok(optional_string(vm, stem.as_deref()))
}

/// `path` without `.` parts, and with each `..` removing the part before it
/// where there is one.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    let mut depth = 0usize;
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir if depth > 0 => {
                out.pop();
                depth -= 1;
            }
            Component::ParentDir if out.has_root() => {}
            Component::ParentDir => out.push(".."),
            Component::Normal(part) => {
                out.push(part);
                depth += 1;
            }
            Component::RootDir | Component::Prefix(_) => out.push(component.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

fn native_normalize(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    Ok(heap_string(
        vm,
        &normalize(Path::new(&path)).to_string_lossy(),
    ))
}

fn native_absolute(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    let absolute =
        std::path::absolute(&path).map_err(|err| io_error("path.absolute", &path, err))?;
    Ok(heap_string(vm, &normalize(&absolute).to_string_lossy()))
}

fn native_is_absolute(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let path = vm.value_to_string(args[0], span)?;
    Ok(Value::bool(Path::new(&path).is_absolute()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_normalize() {
        let n = |p: &str| normalize(Path::new(p)).to_string_lossy().into_owned();
        assert_eq!(n("a/./b/../c"), "a/c");
        assert_eq!(n("../a/.."), "..");
        assert_eq!(n("/../a"), "/a");
        assert_eq!(n("a/.."), ".");
        assert_eq!(n("./"), ".");
    }
}
