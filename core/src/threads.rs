//! The threads that operations run on.
//!
//! Operations use every CPU the process is allowed, which respects a limit
//! set by a scheduler or a container. [`set_threads`] lowers the number. The
//! result of an operation is the same at any number of threads.

use std::sync::{Arc, RwLock};

use rayon::{ThreadPool, ThreadPoolBuilder};

/// The pool that operations run in, once one has been made.
static POOL: RwLock<Option<Arc<ThreadPool>>> = RwLock::new(None);

/// The name of the environment variable that sets the number of threads at the start.
const VARIABLE: &str = "SNKIT_THREADS";

fn build(threads: usize) -> Arc<ThreadPool> {
    // zero is every CPU the process is allowed
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|index| format!("snkit-{index}"))
        .build();
    Arc::new(pool.expect("threads can be started"))
}

fn pool() -> Arc<ThreadPool> {
    if let Some(pool) = POOL.read().expect("the pool is not poisoned").as_ref() {
        return pool.clone();
    }
    let mut held = POOL.write().expect("the pool is not poisoned");
    held.get_or_insert_with(|| {
        let asked = std::env::var(VARIABLE).ok().and_then(|value| value.parse().ok());
        build(asked.unwrap_or(0))
    })
    .clone()
}

/// Set how many threads operations run on. Zero is every CPU the process is
/// allowed, which is where it starts unless the environment variable
/// `SNKIT_THREADS` gives a number.
pub fn set_threads(threads: usize) {
    *POOL.write().expect("the pool is not poisoned") = Some(build(threads));
}

/// How many threads operations run on.
pub fn threads() -> usize {
    pool().current_num_threads()
}

/// Run an operation on the threads.
pub(crate) fn run<R: Send>(operation: impl FnOnce() -> R + Send) -> R {
    pool().install(operation)
}
