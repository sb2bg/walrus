//! Threads that run blocking I/O for the VM's async tasks: file I/O and
//! connecting (which resolves host names). Sockets otherwise go through the
//! event loop (`stdlib::net`), which a finished job wakes.
//!
//! A job blocks its thread until its I/O completes, and one job may wait on
//! another (a connect on the listener another task accepts from), so a fixed
//! number of threads could deadlock. The pool starts a thread whenever a job
//! arrives and none is idle, up to `MAX_WORKERS`, and a thread that stays
//! idle for `IDLE_TIMEOUT` exits. Built for WebAssembly, which has no
//! threads, a job runs as soon as it is submitted.

use std::sync::{Arc, mpsc};

use crate::stdlib::Waker;
use crate::value::IoResult;

#[cfg(not(target_arch = "wasm32"))]
mod pool {
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::thread;
    use std::time::Duration;

    use once_cell::sync::Lazy;

    use super::{IoResult, Waker};

    /// The most threads blocked in I/O at once; jobs beyond that wait.
    const MAX_WORKERS: usize = 512;
    /// How long a thread waits for another job before exiting.
    const IDLE_TIMEOUT: Duration = Duration::from_secs(10);

    type IoJob = Box<dyn FnOnce() + Send + 'static>;

    #[derive(Default)]
    struct State {
        jobs: VecDeque<IoJob>,
        /// Threads alive, and those of them waiting for a job.
        workers: usize,
        idle: usize,
    }

    #[derive(Default)]
    struct BlockingIoPool {
        state: Mutex<State>,
        job_ready: Condvar,
    }

    impl BlockingIoPool {
        fn submit<F>(
            &'static self,
            work: F,
            wakeup: Arc<Waker>,
        ) -> mpsc::Receiver<Result<IoResult, String>>
        where
            F: FnOnce() -> Result<IoResult, String> + Send + 'static,
        {
            let (result_tx, result_rx) = mpsc::channel();
            let job: IoJob = Box::new(move || {
                let result = work();
                let _ = result_tx.send(result);
                let _ = wakeup.wake();
            });

            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.jobs.push_back(job);
            if state.idle >= state.jobs.len() {
                self.job_ready.notify_one();
            } else if state.workers < MAX_WORKERS {
                state.workers += 1;
                drop(state);
                let started = thread::Builder::new()
                    .name("walrus-io".into())
                    .spawn(move || self.work());
                if started.is_err() {
                    // Out of threads: the job waits for a running one.
                    self.state.lock().unwrap_or_else(|e| e.into_inner()).workers -= 1;
                }
            }
            result_rx
        }

        /// A worker thread: run jobs until none comes for a while.
        fn work(&self) {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.jobs.pop_front() {
                    drop(state);
                    job();
                    state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                state.idle += 1;
                let (next, timeout) = self
                    .job_ready
                    .wait_timeout(state, IDLE_TIMEOUT)
                    .unwrap_or_else(|e| e.into_inner());
                state = next;
                state.idle -= 1;
                if timeout.timed_out() && state.jobs.is_empty() {
                    state.workers -= 1;
                    return;
                }
            }
        }
    }

    static BLOCKING_IO_POOL: Lazy<BlockingIoPool> = Lazy::new(BlockingIoPool::default);

    pub(super) fn submit_io<F>(
        work: F,
        wakeup: Arc<Waker>,
    ) -> mpsc::Receiver<Result<IoResult, String>>
    where
        F: FnOnce() -> Result<IoResult, String> + Send + 'static,
    {
        BLOCKING_IO_POOL.submit(work, wakeup)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn submit_io<F>(work: F, wakeup: Arc<Waker>) -> mpsc::Receiver<Result<IoResult, String>>
where
    F: FnOnce() -> Result<IoResult, String> + Send + 'static,
{
    pool::submit_io(work, wakeup)
}

/// WebAssembly has no threads: the job runs now, and its result is waiting
/// when the scheduler looks.
#[cfg(target_arch = "wasm32")]
pub(crate) fn submit_io<F>(work: F, _wakeup: Arc<Waker>) -> mpsc::Receiver<Result<IoResult, String>>
where
    F: FnOnce() -> Result<IoResult, String> + Send + 'static,
{
    let (result_tx, result_rx) = mpsc::channel();
    let _ = result_tx.send(work());
    result_rx
}
