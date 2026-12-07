//! `std/regex`: regular expressions (the `regex` crate's syntax).
//!
//! Patterns are compiled once and kept (up to [`CACHE_LIMIT`] of them), so
//! calling a function with the same pattern in a loop is cheap. Positions
//! count characters, as string indexing does.

use std::cell::RefCell;

use regex::{Captures, Regex};
use rustc_hash::FxHashMap;

use crate::WalrusResult;
use crate::arenas::HeapValue;
use crate::error::WalrusError;
use crate::function::NativeFunction;
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;

use super::helpers::{heap_string, insert_key_value};
use super::{NativeSpec, define_native_spec};

/// The most compiled patterns kept.
const CACHE_LIMIT: usize = 256;

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::RegexIsMatch,
        "std/regex",
        "is_match",
        &["pattern", "text"],
        "Whether the pattern matches anywhere in the text.",
        native_is_match,
    ),
    define_native_spec(
        NativeFunction::RegexFind,
        "std/regex",
        "find",
        &["pattern", "text"],
        "The first match: {text, start, end, groups}, or void. groups holds the capture groups (void for one that did not take part).",
        native_find,
    ),
    define_native_spec(
        NativeFunction::RegexFindAll,
        "std/regex",
        "find_all",
        &["pattern", "text"],
        "Every match, as a list of {text, start, end, groups}.",
        native_find_all,
    ),
    define_native_spec(
        NativeFunction::RegexReplace,
        "std/regex",
        "replace",
        &["pattern", "text", "replacement"],
        "Replace every match; $1 or ${name} in the replacement stand for groups.",
        native_replace,
    ),
    define_native_spec(
        NativeFunction::RegexSplit,
        "std/regex",
        "split",
        &["pattern", "text"],
        "The parts of the text between matches.",
        native_split,
    ),
    define_native_spec(
        NativeFunction::RegexEscape,
        "std/regex",
        "escape",
        &["text"],
        "The text with every special character escaped, to match it literally.",
        native_escape,
    ),
];

thread_local! {
    static COMPILED: RefCell<FxHashMap<String, Regex>> = RefCell::new(FxHashMap::default());
}

fn compile(pattern: &str) -> WalrusResult<Regex> {
    COMPILED.with(|cache| {
        if let Some(regex) = cache.borrow().get(pattern) {
            return Ok(regex.clone());
        }
        let regex = Regex::new(pattern).map_err(|err| {
            Box::new(WalrusError::GenericError {
                message: format!("regex: invalid pattern: {err}"),
            })
        })?;
        let mut cache = cache.borrow_mut();
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(pattern.to_string(), regex.clone());
        Ok(regex)
    })
}

fn pattern_and_text(vm: &VM<'_>, args: &[Value], span: Span) -> WalrusResult<(Regex, String)> {
    let pattern = vm.value_to_string(args[0], span)?;
    let text = vm.value_to_string(args[1], span)?;
    Ok((compile(&pattern)?, text))
}

/// Converts byte offsets into `text` to character offsets, moving forward.
struct CharOffsets<'t> {
    text: &'t str,
    byte: usize,
    chars: usize,
}

impl CharOffsets<'_> {
    fn at(&mut self, byte: usize) -> i64 {
        if byte < self.byte {
            self.byte = 0;
            self.chars = 0;
        }
        self.chars += self.text[self.byte..byte].chars().count();
        self.byte = byte;
        self.chars as i64
    }
}

fn match_value(vm: &mut VM<'_>, captures: &Captures<'_>, offsets: &mut CharOffsets<'_>) -> Value {
    let whole = captures.get(0).expect("group 0 is the match");
    let groups: Vec<Value> = captures
        .iter()
        .skip(1)
        .map(|group| group.map_or(Value::Void, |group| heap_string(vm, group.as_str())))
        .collect();
    let groups = vm.get_heap_mut().push(HeapValue::List(groups));
    let text = heap_string(vm, whole.as_str());
    let start = Value::Int(offsets.at(whole.start()));
    let end = Value::Int(offsets.at(whole.end()));
    let mut dict = FxHashMap::default();
    insert_key_value(vm, &mut dict, "text", text);
    insert_key_value(vm, &mut dict, "start", start);
    insert_key_value(vm, &mut dict, "end", end);
    insert_key_value(vm, &mut dict, "groups", groups);
    vm.get_heap_mut().push(HeapValue::Dict(dict))
}

fn native_is_match(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let (regex, text) = pattern_and_text(vm, args, span)?;
    Ok(Value::bool(regex.is_match(&text)))
}

fn native_find(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let (regex, text) = pattern_and_text(vm, args, span)?;
    let mut offsets = CharOffsets {
        text: &text,
        byte: 0,
        chars: 0,
    };
    Ok(match regex.captures(&text) {
        Some(captures) => match_value(vm, &captures, &mut offsets),
        None => Value::Void,
    })
}

fn native_find_all(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let (regex, text) = pattern_and_text(vm, args, span)?;
    let mut offsets = CharOffsets {
        text: &text,
        byte: 0,
        chars: 0,
    };
    let matches = regex
        .captures_iter(&text)
        .map(|captures| match_value(vm, &captures, &mut offsets))
        .collect();
    Ok(vm.get_heap_mut().push(HeapValue::List(matches)))
}

fn native_replace(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let (regex, text) = pattern_and_text(vm, args, span)?;
    let replacement = vm.value_to_string(args[2], span)?;
    let replaced = regex.replace_all(&text, replacement.as_str());
    Ok(heap_string(vm, &replaced))
}

fn native_split(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let (regex, text) = pattern_and_text(vm, args, span)?;
    let parts = regex
        .split(&text)
        .map(|part| heap_string(vm, part))
        .collect();
    Ok(vm.get_heap_mut().push(HeapValue::List(parts)))
}

fn native_escape(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let text = vm.value_to_string(args[0], span)?;
    Ok(heap_string(vm, &regex::escape(&text)))
}
