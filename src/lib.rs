//! The Walrus programming language: parser, bytecode compiler, VM and runtime.
//!
//! The `walrus` binary is a thin command-line front end over [`program`].

use lalrpop_util::lalrpop_mod;

mod arena;
mod arenas;
mod ast;
pub mod error;
pub mod format;
mod function;
mod gc;
mod iter;
pub mod jit;
pub mod lsp_support;
mod lsp_types;
mod native_registry;
pub mod package;
pub mod program;
mod range;
mod source_ref;
pub mod span;
mod stdlib;
mod string_table;
mod structs;
mod value;
pub mod vm;

/// Set what `sys.args()` returns: the script's path, then its arguments.
pub fn set_script_args(args: Vec<String>) {
    stdlib::set_script_args(args);
}

/// Errors are boxed: they are rare, and a small `Err` keeps every fallible
/// call on the hot path cheap to return.
pub type WalrusResult<T> = Result<T, Box<error::WalrusError>>;

lalrpop_mod!(#[allow(clippy::all, unused_imports)] pub grammar);
