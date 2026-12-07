//! Profiling and JIT compilation.
//!
//! - [`hotspot`] counts loop iterations and calls to find hot code.
//! - [`types`] records the operand types seen at instructions.
//! - With the `jit` feature, hot functions are compiled to native code with
//!   Cranelift: [`analysis`] infers types, [`codegen`] generates the code
//!   on the [`worker`] thread, and [`native`] defines how native code and
//!   the interpreter hand control to each other.

#[cfg(feature = "jit")]
pub mod analysis;
#[cfg(feature = "jit")]
pub mod codegen;
pub mod hotspot;
#[cfg(feature = "jit")]
pub mod inline;
#[cfg(feature = "jit")]
pub mod native;
pub mod types;
#[cfg(feature = "jit")]
pub mod worker;

pub use hotspot::{CodeLocation, HotSpotDetector, HotSpotKind, HotSpotStats};
#[cfg(feature = "jit")]
pub use native::JitStats;
pub use types::{TypeFeedback, TypeProfile, WalrusType};
