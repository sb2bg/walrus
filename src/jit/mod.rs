//! Profiling and JIT compilation.
//!
//! - [`hotspot`] counts loop iterations and calls to find hot code.
//! - [`types`] records the operand types seen at instructions.
//! - [`compiler`] (with the `jit` feature) compiles hot integer range loops
//!   to native code with Cranelift.

#[cfg(feature = "jit")]
pub mod compiler;
pub mod hotspot;
pub mod types;

#[cfg(feature = "jit")]
pub use compiler::{CompiledLoop, JitCompiler, JitError, JitResult, JitStats};
pub use hotspot::{CodeLocation, HotSpotDetector, HotSpotKind, HotSpotStats};
pub use types::{TypeFeedback, TypeProfile, WalrusType};
