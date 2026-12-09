//! The Walrus programming language: parser, bytecode compiler, VM and runtime.
//!
//! The `walrus` binary is a thin command-line front end over [`program`].

use lalrpop_util::lalrpop_mod;

mod arena;
mod arenas;
mod ast;
pub mod bundle;
pub mod error;
pub mod format;
mod function;
mod gc;
mod host;
mod iter;
pub mod jit;
pub mod lsp_hover;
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

/// Seed the random numbers of a WebAssembly build, which has no operating
/// system to ask for entropy.
#[cfg(target_arch = "wasm32")]
pub fn set_random_seed(seed: u64) {
    stdlib::set_random_seed(seed);
}

/// Errors are boxed: they are rare, and a small `Err` keeps every fallible
/// call on the hot path cheap to return.
pub type WalrusResult<T> = Result<T, Box<error::WalrusError>>;

lalrpop_mod!(#[allow(clippy::all, unused_imports)] pub grammar);
