//! Walrus for the browser playground: the interpreter, and the language
//! server's analysis, compiled to WebAssembly.
//!
//! The page passes text in with [`alloc`] and reads results (JSON, or text)
//! from [`result_ptr`] and [`result_len`]. Offsets in results are UTF-16
//! code units, as JavaScript strings count them. A run's output, and the
//! clock, go through the imports `walrus::host` declares; a panic is
//! reported through `walrus_panic` before the instance traps.

mod highlight;

use std::cell::RefCell;

use serde_json::json;
use walrus::lsp_support::analyze;

thread_local! {
    static RESULT: RefCell<String> = const { RefCell::new(String::new()) };
}

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn walrus_panic(ptr: *const u8, len: usize);
}

/// Report panics to the page, which otherwise sees only a trap.
#[unsafe(no_mangle)]
pub extern "C" fn init() {
    std::panic::set_hook(Box::new(|info| {
        let message = info.to_string();
        // SAFETY: the page reads `len` bytes at `ptr` before returning.
        unsafe { walrus_panic(message.as_ptr(), message.len()) };
    }));
}

/// Memory for `len` bytes of input, freed by the call that takes it.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(len.max(1));
    let ptr = buffer.as_mut_ptr();
    std::mem::forget(buffer);
    ptr
}

/// Take the `len` bytes of UTF-8 at `ptr`, from [`alloc`].
///
/// # Safety
///
/// `ptr` must come from `alloc(len)`, hold `len` initialized bytes, and not
/// be used again.
unsafe fn take_input(ptr: *mut u8, len: usize) -> String {
    // SAFETY: as the caller promises.
    let bytes = unsafe { Vec::from_raw_parts(ptr, len, len.max(1)) };
    String::from_utf8(bytes).unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into())
}

fn set_result(text: String) -> usize {
    RESULT.with(|result| {
        *result.borrow_mut() = text;
        result.borrow().len()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn result_ptr() -> *const u8 {
    RESULT.with(|result| result.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn result_len() -> usize {
    RESULT.with(|result| result.borrow().len())
}

/// Byte offsets of a text to UTF-16 offsets.
struct Utf16 {
    offsets: Vec<u32>,
}

impl Utf16 {
    fn new(text: &str) -> Self {
        let mut offsets = vec![0; text.len() + 1];
        let mut units = 0;
        for (index, ch) in text.char_indices() {
            for offset in &mut offsets[index..index + ch.len_utf8()] {
                *offset = units;
            }
            units += ch.len_utf16() as u32;
        }
        offsets[text.len()] = units;
        Utf16 { offsets }
    }

    fn at(&self, byte: usize) -> u32 {
        self.offsets[byte.min(self.offsets.len() - 1)]
    }

    fn to_byte(&self, unit: u32) -> usize {
        self.offsets.partition_point(|&offset| offset < unit)
    }
}

/// Run the program; its output goes to `walrus_output` as it prints.
/// Returns 0 if it finished and 1 if it failed, with the result a JSON
/// object `{"report", "start", "end"}`: the error as the command line shows
/// it (with ANSI colours), and the source range it is about, if any.
///
/// # Safety
///
/// `ptr` and `len` as for [`take_input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn run(ptr: *mut u8, len: usize, seed: u32) -> u32 {
    // SAFETY: as the caller promises.
    let source = unsafe { take_input(ptr, len) };
    walrus::set_random_seed(u64::from(seed));
    match walrus::program::run_source("main.walrus", &source) {
        Ok(_) => {
            set_result(String::new());
            0
        }
        Err(err) => {
            let mut report = Vec::new();
            let _ = err.write_cli(&mut report);
            let utf16 = Utf16::new(&source);
            let span = err
                .diagnostic()
                .and_then(|diagnostic| diagnostic.primary_span());
            set_result(
                json!({
                    "report": String::from_utf8_lossy(&report),
                    "start": span.map(|(start, _)| utf16.at(start)),
                    "end": span.map(|(_, end)| utf16.at(end)),
                })
                .to_string(),
            );
            1
        }
    }
}

/// Analyse the program as the language server does. The result is JSON:
/// `{"tokens": [[start, end, class], ...], "diagnostics": [{"start",
/// "end", "message"}, ...]}`.
///
/// # Safety
///
/// `ptr` and `len` as for [`take_input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn analyze_source(ptr: *mut u8, len: usize) -> usize {
    // SAFETY: as the caller promises.
    let source = unsafe { take_input(ptr, len) };
    let utf16 = Utf16::new(&source);
    let analysis = analyze(&source);

    let tokens: Vec<_> = highlight::highlight(&source, &analysis)
        .iter()
        .map(|token| json!([utf16.at(token.start), utf16.at(token.end), token.class]))
        .collect();

    let mut diagnostics: Vec<_> = analysis
        .diagnostics
        .iter()
        .map(|diagnostic| {
            json!({
                "start": utf16.at(diagnostic.span.0),
                "end": utf16.at(diagnostic.span.1),
                "message": diagnostic.message,
            })
        })
        .collect();
    // Errors the compiler finds, such as a name that is not defined.
    if diagnostics.is_empty()
        && let Err(err) = walrus::program::check_source("main.walrus", &source)
    {
        let span = err
            .diagnostic()
            .and_then(|diagnostic| diagnostic.primary_span())
            .unwrap_or((0, 0));
        diagnostics.push(json!({
            "start": utf16.at(span.0),
            "end": utf16.at(span.1),
            "message": err.to_string(),
        }));
    }

    set_result(json!({ "tokens": tokens, "diagnostics": diagnostics }).to_string())
}

/// What the language server shows when hovering at UTF-16 `offset`: JSON
/// `{"markdown", "start", "end"}`, or an empty result.
///
/// # Safety
///
/// `ptr` and `len` as for [`take_input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hover(ptr: *mut u8, len: usize, offset: u32) -> usize {
    // SAFETY: as the caller promises.
    let source = unsafe { take_input(ptr, len) };
    let utf16 = Utf16::new(&source);
    let analysis = analyze(&source);
    let text = walrus::lsp_hover::hover(&source, &analysis, utf16.to_byte(offset))
        .map(|(markdown, span)| {
            json!({
                "markdown": markdown,
                "start": utf16.at(span.0),
                "end": utf16.at(span.1),
            })
            .to_string()
        })
        .unwrap_or_default();
    set_result(text)
}

/// Format the program as `walrus fmt` does. Returns 0 with the formatted
/// text as the result, or 1 with the error.
///
/// # Safety
///
/// `ptr` and `len` as for [`take_input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn format(ptr: *mut u8, len: usize) -> u32 {
    // SAFETY: as the caller promises.
    let source = unsafe { take_input(ptr, len) };
    match walrus::format::format_checked(&source, "main.walrus") {
        Ok(formatted) => {
            set_result(formatted);
            0
        }
        Err(err) => {
            set_result(err.to_string());
            1
        }
    }
}
