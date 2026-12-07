use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;

use rand::SeedableRng;
use rand::rngs::StdRng;

mod http;
mod io;
mod math;
mod net;
mod sys;

pub use http::*;
pub use io::*;
pub use math::*;
use net::NetState;
pub use net::*;
pub use sys::*;

/// The source of a standard library module written in Walrus, if `name`
/// is one: it is compiled and run when imported, like a file module.
pub fn walrus_module(name: &str) -> Option<&'static str> {
    match name {
        "std/test" => Some(include_str!("test.walrus")),
        _ => None,
    }
}

thread_local! {
    static FILE_TABLE: RefCell<FileTable> = RefCell::new(FileTable::new());
    static NET_TABLE: RefCell<NetState> = RefCell::new(NetState::new());
    static RNG_STATE: RefCell<StdRng> = RefCell::new(new_rng());
}

struct FileEntry {
    file: File,
}

struct FileTable {
    files: HashMap<i64, FileEntry>,
    next_handle: i64,
}

fn new_rng() -> StdRng {
    StdRng::from_os_rng()
}

impl FileTable {
    fn new() -> Self {
        Self {
            files: HashMap::new(),
            next_handle: 1,
        }
    }

    fn insert(&mut self, file: File) -> i64 {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.files.insert(handle, FileEntry { file });
        handle
    }

    fn get_mut(&mut self, handle: i64) -> Option<&mut FileEntry> {
        self.files.get_mut(&handle)
    }

    fn remove(&mut self, handle: i64) -> Option<FileEntry> {
        self.files.remove(&handle)
    }
}
