//! `std/term`: the terminal, for interactive programs such as games: raw
//! keyboard input without waiting for Enter, the window's size, and writing
//! a whole frame at once.
//!
//! In raw mode the terminal is also asked for the kitty keyboard protocol,
//! which reports key releases as well as presses. Terminals without it
//! ignore the request and report presses only (repeating while a key is
//! held). The terminal is put back as it was when raw mode ends or the
//! program exits.

use std::io::Write;

use crate::WalrusResult;
use crate::arenas::HeapValue;
use crate::error::WalrusError;
use crate::function::NativeFunction;
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;

use super::helpers::heap_string;
use super::{NativeSpec, define_native_spec};

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::TermRaw,
        "std/term",
        "raw",
        &["on"],
        "Turn raw mode on or off: keys arrive one at a time without echo, and Ctrl-C is a key like any other. Returns whether the input is a terminal.",
        native_raw,
    ),
    define_native_spec(
        NativeFunction::TermKeys,
        "std/term",
        "keys",
        &[],
        "The keys pressed since the last call, without waiting: a list of names such as \"a\", \"A\", \"up\", \"enter\", \"space\", \"esc\" or \"ctrl-c\". A release, where the terminal reports one, is the name after \"release:\".",
        native_keys,
    ),
    define_native_spec(
        NativeFunction::TermSize,
        "std/term",
        "size",
        &[],
        "The terminal's size as [columns, rows] (80x24 if it is not a terminal).",
        native_size,
    ),
    define_native_spec(
        NativeFunction::TermWrite,
        "std/term",
        "write",
        &["text"],
        "Write text to standard output at once, without a newline, and flush it.",
        native_write,
    ),
];

fn native_raw(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let on = match args[0] {
        Value::Bool(on) => on.get(),
        other => {
            return Err(Box::new(WalrusError::TypeMismatch {
                expected: "bool".to_string(),
                found: other.get_type().to_string(),
                context: vm.source_ref().error_context(span),
            }));
        }
    };
    Ok(Value::bool(platform::set_raw(on)))
}

fn native_keys(vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    let bytes = platform::read_available();
    let keys: Vec<Value> = parse_keys(&bytes)
        .iter()
        .map(|key| heap_string(vm, key))
        .collect();
    Ok(vm.get_heap_mut().push(HeapValue::List(keys)))
}

fn native_size(vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    let (columns, rows) = platform::size().unwrap_or((80, 24));
    Ok(vm
        .get_heap_mut()
        .push(HeapValue::List(vec![Value::Int(columns), Value::Int(rows)])))
}

fn native_write(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let text = vm.value_to_string(args[0], span)?;
    let mut out = std::io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(|err| {
            Box::new(WalrusError::RuntimeError {
                message: format!("term.write: {err}"),
                context: vm.source_ref().error_context(span),
            })
        })?;
    Ok(Value::Void)
}

/// The name of a key from its code: a character, or a named key.
fn key_name(code: u32) -> Option<String> {
    Some(match code {
        9 => "tab".into(),
        13 | 10 => "enter".into(),
        27 => "esc".into(),
        32 => "space".into(),
        8 | 127 => "backspace".into(),
        1..=26 => format!("ctrl-{}", char::from(b'a' + code as u8 - 1)),
        _ => char::from_u32(code)?.to_string(),
    })
}

/// The name of the key a CSI sequence ending in `last` (`A` for up, ...)
/// names, for the keys the legacy and kitty protocols share.
fn csi_key(last: u8) -> Option<&'static str> {
    Some(match last {
        b'A' => "up",
        b'B' => "down",
        b'C' => "right",
        b'D' => "left",
        b'H' => "home",
        b'F' => "end",
        _ => return None,
    })
}

/// Parse terminal input into key names (see `keys`).
pub(crate) fn parse_keys(bytes: &[u8]) -> Vec<String> {
    let mut keys = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let byte = bytes[i];
        if byte == 0x1b && bytes.get(i + 1).is_some_and(|&b| b == b'[' || b == b'O') {
            // An escape sequence: parameters, then a final byte.
            let start = i + 2;
            let mut end = start;
            while end < bytes.len() && !(0x40..=0x7e).contains(&bytes[end]) {
                end += 1;
            }
            if end >= bytes.len() {
                break;
            }
            let params = std::str::from_utf8(&bytes[start..end]).unwrap_or("");
            if let Some(key) = csi(params, bytes[end]) {
                keys.push(key);
            }
            i = end + 1;
            continue;
        }
        if byte == 0x1b {
            keys.push("esc".into());
            i += 1;
            continue;
        }
        // A character, possibly several bytes of UTF-8.
        let len = match byte {
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf7 => 4,
            _ => 1,
        };
        let end = (i + len).min(bytes.len());
        if let Some(c) = std::str::from_utf8(&bytes[i..end])
            .ok()
            .and_then(|s| s.chars().next())
            && let Some(name) = key_name(c as u32)
        {
            keys.push(name);
        }
        i = end;
    }
    keys
}

/// A key from a CSI sequence: legacy arrows (`ESC [ A`), or the kitty
/// protocol's `ESC [ code ; modifiers : event u` and
/// `ESC [ 1 ; modifiers : event A`, where event 3 is a release.
fn csi(params: &str, last: u8) -> Option<String> {
    let mut fields = params.split(';');
    let code = fields.next().unwrap_or("");
    let modifiers = fields.next().unwrap_or("1");
    let mut parts = modifiers.split(':');
    let mods: u32 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(1);
    let released = parts.next() == Some("3");
    let ctrl = mods.saturating_sub(1) & 4 != 0;
    let shift = mods.saturating_sub(1) & 1 != 0;
    let name = match last {
        b'u' => {
            let code: u32 = code.split(':').next()?.parse().ok()?;
            match char::from_u32(code) {
                Some(c) if ctrl && c.is_ascii_alphabetic() => {
                    format!("ctrl-{}", c.to_ascii_lowercase())
                }
                Some(c) if shift && c.is_ascii_alphabetic() => c.to_ascii_uppercase().to_string(),
                _ => key_name(code)?,
            }
        }
        // Modifier keys and others the kitty protocol numbers.
        b'~' => match code {
            "3" => "delete".into(),
            "5" => "pageup".into(),
            "6" => "pagedown".into(),
            _ => return None,
        },
        _ => csi_key(last)?.into(),
    };
    Some(if released {
        format!("release:{name}")
    } else {
        name
    })
}

#[cfg(unix)]
mod platform {
    use std::sync::Mutex;

    /// The terminal's settings before raw mode, to put back.
    static SAVED: Mutex<Option<libc::termios>> = Mutex::new(None);

    /// Ask for key releases (kitty keyboard protocol: disambiguate, report
    /// event types, report all keys as escape codes), and stop asking.
    const PUSH_KEYS: &[u8] = b"\x1b[>11u";
    const POP_KEYS: &[u8] = b"\x1b[<u";

    fn write_out(bytes: &[u8]) {
        // SAFETY: writing a valid buffer to standard output.
        unsafe {
            libc::write(1, bytes.as_ptr().cast(), bytes.len());
        }
    }

    extern "C" fn restore_at_exit() {
        restore();
    }

    fn restore() {
        let saved = SAVED.lock().map(|mut saved| saved.take()).ok().flatten();
        if let Some(original) = saved {
            write_out(POP_KEYS);
            // SAFETY: restoring settings read from the same descriptor.
            unsafe {
                libc::tcsetattr(0, libc::TCSAFLUSH, &original);
            }
        }
    }

    pub fn set_raw(on: bool) -> bool {
        // SAFETY: querying a descriptor.
        if unsafe { libc::isatty(0) } == 0 {
            return false;
        }
        if !on {
            restore();
            return true;
        }
        let Ok(mut saved) = SAVED.lock() else {
            return false;
        };
        if saved.is_some() {
            return true;
        }
        // SAFETY: `termios` is plain data that `tcgetattr` fills in.
        let mut original: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(0, &mut original) } != 0 {
            return false;
        }
        let mut raw = original;
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::ISIG | libc::IEXTEN);
        raw.c_iflag &= !(libc::IXON | libc::ICRNL | libc::BRKINT | libc::INPCK | libc::ISTRIP);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;
        // SAFETY: as above.
        if unsafe { libc::tcsetattr(0, libc::TCSAFLUSH, &raw) } != 0 {
            return false;
        }
        *saved = Some(original);
        drop(saved);
        static REGISTERED: std::sync::Once = std::sync::Once::new();
        REGISTERED.call_once(|| {
            // SAFETY: registering a function with no preconditions.
            unsafe {
                libc::atexit(restore_at_exit);
            }
        });
        write_out(PUSH_KEYS);
        true
    }

    /// Whatever standard input has ready, without waiting.
    pub fn read_available() -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut buffer = [0u8; 1024];
        loop {
            let mut poll = libc::pollfd {
                fd: 0,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: polling one valid `pollfd` without waiting.
            let ready = unsafe { libc::poll(&mut poll, 1, 0) };
            if ready <= 0 || poll.revents & libc::POLLIN == 0 {
                break;
            }
            // SAFETY: reading into a buffer of the given length.
            let read = unsafe { libc::read(0, buffer.as_mut_ptr().cast(), buffer.len()) };
            if read <= 0 {
                break;
            }
            bytes.extend_from_slice(&buffer[..read as usize]);
        }
        bytes
    }

    pub fn size() -> Option<(i64, i64)> {
        // SAFETY: `winsize` is plain data that `ioctl` fills in.
        let mut size: libc::winsize = unsafe { std::mem::zeroed() };
        let ok = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut size) } == 0;
        (ok && size.ws_col > 0).then(|| (i64::from(size.ws_col), i64::from(size.ws_row)))
    }
}

#[cfg(not(unix))]
mod platform {
    pub fn set_raw(_on: bool) -> bool {
        false
    }

    pub fn read_available() -> Vec<u8> {
        Vec::new()
    }

    pub fn size() -> Option<(i64, i64)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::parse_keys;

    #[test]
    fn parses_legacy_keys() {
        assert_eq!(
            parse_keys(b"a\x1b[A\x1bOB\r \x7f\x03\x1b"),
            [
                "a",
                "up",
                "down",
                "enter",
                "space",
                "backspace",
                "ctrl-c",
                "esc"
            ]
        );
        assert_eq!(parse_keys("é".as_bytes()), ["é"]);
    }

    #[test]
    fn parses_kitty_keys() {
        assert_eq!(
            parse_keys(b"\x1b[97u\x1b[97;1:2u\x1b[97;1:3u\x1b[1;1:3A\x1b[13u\x1b[99;5u\x1b[122;2u"),
            ["a", "a", "release:a", "release:up", "enter", "ctrl-c", "Z"]
        );
    }
}
