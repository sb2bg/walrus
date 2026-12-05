//! The compiler thread.
//!
//! Compiling takes milliseconds, so hot code is compiled on a thread of its
//! own while the interpreter keeps running it, as JavaScript engines do. A
//! [`Job`] carries everything the compiler reads, copied; the result comes
//! back on the job's reply channel, and the thread that sent the job
//! installs it (see `vm::jit_support`). The compiler owns the executable
//! memory, which lives as long as the process.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

use super::analysis::Analysis;
use super::codegen::{CodeImage, Compiled, Compiler};
use super::native::{Helper, HelperFn};

/// A code unit to compile.
pub struct Job {
    /// Identifies the job to whoever sent it.
    pub id: u64,
    pub code: CodeImage,
    pub analysis: Analysis,
    pub helpers: fn(Helper) -> HelperFn,
    pub arity: usize,
    /// The address of the code's call caches, which its native code embeds.
    pub caches: usize,
    pub reply: Sender<Finished>,
}

/// The result of a [`Job`].
pub struct Finished {
    pub id: u64,
    pub result: Result<Compiled, String>,
    /// How long compiling took.
    pub took: Duration,
}

/// How many jobs the compiler thread has finished, for any thread: a cheap
/// way to tell whether a reply channel may have something new.
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// The number of jobs finished so far (see [`FINISHED`]).
pub fn finished_count() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// Queue `job` for the compiler thread, starting it if need be.
pub fn submit(job: Job) {
    static QUEUE: OnceLock<Sender<Job>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (sender, jobs) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("walrus-jit".into())
            .spawn(move || {
                let mut compiler = Compiler::new();
                for job in jobs {
                    let started = Instant::now();
                    let result = match &mut compiler {
                        Ok(compiler) => compiler.compile(
                            &job.code,
                            &job.analysis,
                            job.helpers,
                            job.arity,
                            job.caches,
                        ),
                        Err(err) => Err(err.clone()),
                    };
                    // The sender may have finished meanwhile; then nobody
                    // needs the code.
                    let _ = job.reply.send(Finished {
                        id: job.id,
                        result,
                        took: started.elapsed(),
                    });
                    FINISHED.fetch_add(1, Ordering::Release);
                }
            })
            .expect("cannot start the JIT compiler thread");
        sender
    });
    let reply = job.reply.clone();
    let id = job.id;
    if let Err(mpsc::SendError(_)) = queue.send(job) {
        // The compiler thread is gone (it panicked): report the job failed.
        let _ = reply.send(Finished {
            id,
            result: Err("the compiler thread stopped".into()),
            took: Duration::ZERO,
        });
        FINISHED.fetch_add(1, Ordering::Release);
    }
}
