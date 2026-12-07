//! What a running program needs from where it runs: somewhere to write its
//! output, a clock, sleeping and exiting.
//!
//! Natively these are the process's standard output, the operating system's
//! clocks and `std::process::exit`. Built for WebAssembly (the playground),
//! the page provides them as imports from the `env` module:
//!
//! - `walrus_output(ptr, len)`: UTF-8 text the program printed;
//! - `walrus_now_ms() -> f64`: a monotonic clock in milliseconds;
//! - `walrus_epoch_ms() -> f64`: milliseconds since the Unix epoch;
//! - `walrus_exit(code)`: the program called `sys.exit`, which must not
//!   return (the page throws, abandoning the instance).

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::io::Write;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    pub use std::time::Instant;

    pub fn write_output(text: &str) {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(text.as_bytes());
    }

    pub fn flush_output() {
        let _ = std::io::stdout().flush();
    }

    pub fn since_epoch() -> Duration {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
    }

    pub fn sleep(duration: Duration) {
        std::thread::sleep(duration);
    }

    pub fn exit(code: i32) -> ! {
        std::process::exit(code)
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use std::ops::{Add, Sub};
    use std::time::Duration;

    #[link(wasm_import_module = "env")]
    unsafe extern "C" {
        fn walrus_output(ptr: *const u8, len: usize);
        fn walrus_now_ms() -> f64;
        fn walrus_epoch_ms() -> f64;
        fn walrus_exit(code: i32);
    }

    pub fn write_output(text: &str) {
        // SAFETY: the page reads `len` bytes at `ptr` before returning.
        unsafe { walrus_output(text.as_ptr(), text.len()) };
    }

    pub fn flush_output() {}

    pub fn since_epoch() -> Duration {
        // SAFETY: an import without arguments.
        Duration::from_secs_f64(unsafe { walrus_epoch_ms() }.max(0.0) / 1000.0)
    }

    /// The page's clock has no way to block, and a worker may as well spin.
    pub fn sleep(duration: Duration) {
        let end = Instant::now() + duration;
        while Instant::now() < end {}
    }

    pub fn exit(code: i32) -> ! {
        // SAFETY: an import that does not return.
        unsafe { walrus_exit(code) };
        unreachable!("walrus_exit returned")
    }

    /// A point on the page's monotonic clock, standing in for
    /// `std::time::Instant`, which WebAssembly lacks.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Instant(Duration);

    impl Instant {
        pub fn now() -> Self {
            // SAFETY: an import without arguments.
            let ms = unsafe { walrus_now_ms() };
            Instant(Duration::from_secs_f64(ms.max(0.0) / 1000.0))
        }

        pub fn elapsed(&self) -> Duration {
            Instant::now().saturating_duration_since(*self)
        }

        pub fn saturating_duration_since(&self, earlier: Instant) -> Duration {
            self.0.saturating_sub(earlier.0)
        }
    }

    impl Add<Duration> for Instant {
        type Output = Instant;

        fn add(self, duration: Duration) -> Instant {
            Instant(self.0 + duration)
        }
    }

    impl Sub<Instant> for Instant {
        type Output = Duration;

        fn sub(self, earlier: Instant) -> Duration {
            self.saturating_duration_since(earlier)
        }
    }
}

pub use imp::*;
