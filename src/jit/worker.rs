//! The compiler threads.
//!
//! Compiling takes milliseconds, so hot code is compiled on threads of their
//! own while the interpreter keeps running it, as JavaScript engines do. A
//! [`Job`] carries everything the compiler reads, copied; the result comes
//! back on the job's reply channel, and the thread that sent the job
//! installs it (see `vm::jit_support`). Several threads take jobs from one
//! queue, so code units that become hot together are compiled together,
//! and their results may arrive in any order. Each thread's compiler owns
//! the executable memory of the code it compiled, which lives as long as
//! the process.

use std::any::Any;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::analysis::Analysis;
use super::codegen::{CacheAddresses, CodeImage, Compiled, Compiler};
use super::inline::Inlinee;
use super::native::{Helper, HelperFn};

/// A code unit to compile.
pub struct Job {
    /// Identifies the job to whoever sent it.
    pub id: u64,
    pub code: CodeImage,
    pub analysis: Analysis,
    pub helpers: fn(Helper) -> HelperFn,
    pub arity: usize,
    pub caches: CacheAddresses,
    /// Functions to inline at its call sites.
    pub inline: Vec<Inlinee>,
    pub reply: Sender<Finished>,
}

/// The result of a [`Job`].
pub struct Finished {
    pub id: u64,
    pub result: Result<Compiled, String>,
    /// How long compiling took.
    pub took: Duration,
}

/// How many jobs the compiler threads have finished, for any thread: a
/// cheap way to tell whether a reply channel may have something new.
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// The number of jobs finished so far (see [`FINISHED`]).
pub fn finished_count() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// Queue `job` for the compiler threads, starting them if need be.
pub fn submit(job: Job) {
    static QUEUE: OnceLock<Sender<Job>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (sender, jobs) = mpsc::channel::<Job>();
        let jobs = Arc::new(Mutex::new(jobs));
        for index in 0..compiler_threads() {
            let jobs = Arc::clone(&jobs);
            let spawned = std::thread::Builder::new()
                .name("walrus-jit".into())
                .spawn(move || compile_jobs(&jobs));
            // One compiler thread is enough to go on with.
            if index == 0 {
                spawned.expect("cannot start the JIT compiler thread");
            }
        }
        sender
    });
    let reply = job.reply.clone();
    let id = job.id;
    if let Err(mpsc::SendError(_)) = queue.send(job) {
        // Every compiler thread is gone (they panicked): report the job failed.
        let _ = reply.send(Finished {
            id,
            result: Err("the compiler threads stopped".into()),
            took: Duration::ZERO,
        });
        FINISHED.fetch_add(1, Ordering::Release);
    }
}

/// A compiler thread: compile jobs from `jobs` until every sender is gone.
fn compile_jobs(jobs: &Mutex<Receiver<Job>>) {
    let mut compiler = Compiler::new();
    loop {
        // Hold the lock only to take a job.
        let next = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(mut job) = next else {
            return;
        };
        let started = Instant::now();
        let result = match &mut compiler {
            Ok(current) => {
                // A bug in the compiler must not stop the program, which
                // waits for the reply: report the job failed and start over
                // with a fresh compiler.
                let attempt = panic::catch_unwind(AssertUnwindSafe(|| {
                    current.compile(
                        &job.code,
                        &job.analysis,
                        job.helpers,
                        job.arity,
                        job.caches,
                        std::mem::take(&mut job.inline),
                    )
                }));
                attempt.unwrap_or_else(|cause| {
                    compiler = Compiler::new();
                    Err(format!("the compiler failed: {}", panic_message(&*cause)))
                })
            }
            Err(err) => Err(err.clone()),
        };
        // The sender may have finished meanwhile; then nobody needs the code.
        let _ = job.reply.send(Finished {
            id: job.id,
            result,
            took: started.elapsed(),
        });
        FINISHED.fetch_add(1, Ordering::Release);
    }
}

/// How many threads compile: one per core the interpreter leaves free, up
/// to four.
fn compiler_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |cores| cores.get())
        .saturating_sub(1)
        .clamp(1, 4)
}

/// The message a panic carried.
fn panic_message(cause: &(dyn Any + Send)) -> &str {
    cause
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| cause.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("panic")
}
