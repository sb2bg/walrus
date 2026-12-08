//! Built-in methods for Walrus types.
//!
//! The methods of lists, strings and dicts that run no program code are
//! here, in Rust. Each `dispatch_*_method` returns `None` for a name it does
//! not know; the VM then looks for the method among those written in Walrus
//! (`methods.walrus`, for methods that take a function, such as `map`). To
//! add a method, add an arm to the `dispatch_*_method` for its type:
//!
//! ```ignore
//! "clear" => {
//!     check_arity("clear", 0, args.len(), span, source_ref)?;
//!     heap.get_mut_list(key)?.clear();
//!     Value::Void
//! }
//! ```

use std::cmp::Ordering;

use rustc_hash::FxHashMap;

use crate::WalrusResult;
use crate::arenas::{DictKey, HeapValue, ListKey, StringKey, ValueHolder};
use crate::error::WalrusError;
use crate::source_ref::SourceRef;
use crate::span::Span;
use crate::value::Value;

/// Methods written in Walrus, which take functions: one module, run the
/// first time one of them is called. A function `list_map` is the method
/// `map` of lists.
pub const WALRUS_METHODS: &str = include_str!("methods.walrus");

/// The prefix of the functions in [`WALRUS_METHODS`] for a receiver.
pub fn walrus_method_prefix(receiver: Value) -> Option<&'static str> {
    match receiver {
        Value::List(_) => Some("list_"),
        Value::String(_) => Some("string_"),
        Value::Dict(_) => Some("dict_"),
        _ => None,
    }
}

/// Check that the correct number of arguments were passed to a method.
fn check_arity(
    method: &str,
    expected: usize,
    got: usize,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<()> {
    if got != expected {
        Err(Box::new(WalrusError::InvalidArgCount {
            name: method.to_string(),
            expected,
            got,
            context: source_ref.error_context(span),
        }))
    } else {
        Ok(())
    }
}

/// Check that between `min` and `max` arguments were passed.
fn check_arity_range(
    method: &str,
    (min, max): (usize, usize),
    got: usize,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<()> {
    if got < min {
        check_arity(method, min, got, span, source_ref)
    } else if got > max {
        check_arity(method, max, got, span, source_ref)
    } else {
        Ok(())
    }
}

fn check_dict_key(key: Value, span: Span, source_ref: &SourceRef<'_>) -> WalrusResult<()> {
    if key.is_hashable_key() {
        Ok(())
    } else {
        Err(Box::new(WalrusError::UnhashableKey {
            type_name: key.get_type().to_string(),
            context: source_ref.error_context(span),
        }))
    }
}

fn type_error(
    expected: &str,
    found: Value,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> Box<WalrusError> {
    Box::new(WalrusError::TypeMismatch {
        expected: expected.to_string(),
        found: found.get_type().to_string(),
        context: source_ref.error_context(span),
    })
}

fn error(message: String) -> Box<WalrusError> {
    Box::new(WalrusError::GenericError { message })
}

/// The string argument at `index`, or a type error.
fn string_arg<'h>(
    heap: &'h ValueHolder,
    args: &[Value],
    index: usize,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<&'h str> {
    match args[index] {
        Value::String(sym) => heap.get_string(sym),
        other => Err(type_error("string", other, span, source_ref)),
    }
}

/// The int argument at `index`, or a type error.
fn int_arg(
    args: &[Value],
    index: usize,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<i64> {
    match args[index] {
        Value::Int(value) => Ok(value),
        other => Err(type_error("int", other, span, source_ref)),
    }
}

/// The elements of a list or tuple argument.
fn sequence_arg<'h>(
    heap: &'h ValueHolder,
    value: Value,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<&'h [Value]> {
    match value {
        Value::List(key) => Ok(heap.get_list(key)?),
        Value::Tuple(key) => Ok(heap.get_tuple(key)?),
        other => Err(type_error("list or tuple", other, span, source_ref)),
    }
}

/// `index` counted from the end if negative, or `None` if out of
/// `0..len` (`0..=len` when `end_ok`).
fn position(index: i64, len: usize, end_ok: bool) -> Option<usize> {
    let len = len as i64;
    let index = if index < 0 { index + len } else { index };
    let limit = if end_ok { len } else { len - 1 };
    (0..=limit).contains(&index).then_some(index as usize)
}

fn out_of_bounds(
    index: i64,
    len: usize,
    span: Span,
    source_ref: &SourceRef<'_>,
) -> Box<WalrusError> {
    Box::new(WalrusError::IndexOutOfBounds {
        index,
        len,
        index_span: None,
        context: source_ref.error_context(span),
    })
}

/// The `start..end` range of a sequence of `len` elements that `slice`
/// arguments select: negative indices count from the end, and both are
/// clamped to the sequence, as in Python.
fn slice_range(start: i64, end: Option<i64>, len: usize) -> std::ops::Range<usize> {
    let clamp = |index: i64| {
        let index = if index < 0 { index + len as i64 } else { index };
        index.clamp(0, len as i64) as usize
    };
    let start = clamp(start);
    let end = end.map_or(len, clamp);
    start..end.max(start)
}

/// How two values order: numbers by value, strings by their text, bools,
/// and lists or tuples element by element. Anything else does not order.
pub fn compare_values(heap: &ValueHolder, a: Value, b: Value) -> WalrusResult<Ordering> {
    compare_at_depth(heap, a, b, 0)
}

fn compare_at_depth(
    heap: &ValueHolder,
    a: Value,
    b: Value,
    depth: usize,
) -> WalrusResult<Ordering> {
    const MAX_DEPTH: usize = 1_000;
    let ordering = match (a, b) {
        (Value::Int(a), Value::Int(b)) => Some(a.cmp(&b)),
        (Value::Int(a), Value::Float(b)) => (a as f64).partial_cmp(&b.get()),
        (Value::Float(a), Value::Int(b)) => a.get().partial_cmp(&(b as f64)),
        (Value::Float(a), Value::Float(b)) => a.get().partial_cmp(&b.get()),
        (Value::String(a), Value::String(b)) => Some(heap.get_string(a)?.cmp(heap.get_string(b)?)),
        (Value::Bool(a), Value::Bool(b)) => Some(a.get().cmp(&b.get())),
        (Value::List(_) | Value::Tuple(_), Value::List(_) | Value::Tuple(_))
            if std::mem::discriminant(&a) == std::mem::discriminant(&b) =>
        {
            if depth >= MAX_DEPTH {
                return Err(error("Cannot compare values nested this deeply".into()));
            }
            let items = |value| match value {
                Value::List(key) => heap.get_list(key).map(Vec::as_slice),
                Value::Tuple(key) => heap.get_tuple(key).map(Vec::as_slice),
                _ => unreachable!("matched above"),
            };
            let (left, right) = (items(a)?, items(b)?);
            for (&x, &y) in left.iter().zip(right) {
                let ordering = compare_at_depth(heap, x, y, depth + 1)?;
                if ordering.is_ne() {
                    return Ok(ordering);
                }
            }
            Some(left.len().cmp(&right.len()))
        }
        _ => None,
    };
    ordering.ok_or_else(|| {
        error(format!(
            "Cannot order {} and {}",
            a.get_type(),
            b.get_type()
        ))
    })
}

/// Sort `items` in place by `keys` (the items themselves if `None`),
/// stably, failing if two keys do not order.
fn sort_values(
    heap: &ValueHolder,
    items: &mut [Value],
    keys: Option<&[Value]>,
) -> WalrusResult<()> {
    // Keys all of one kind compare without going through `compare_values`:
    // ints directly, strings by their text, found once rather than at every
    // comparison.
    let all = |test: fn(&Value) -> bool| keys.unwrap_or(items).iter().all(test);
    if all(|key| matches!(key, Value::Int(_))) {
        let int = |value: &Value| match *value {
            Value::Int(n) => n,
            _ => unreachable!("checked above"),
        };
        match keys {
            // Equal ints are indistinguishable: stability does not matter.
            None => items.sort_unstable_by_key(int),
            Some(keys) => {
                let mut pairs: Vec<(i64, Value)> =
                    keys.iter().map(int).zip(items.iter().copied()).collect();
                pairs.sort_by_key(|&(key, _)| key);
                for (slot, (_, item)) in items.iter_mut().zip(pairs) {
                    *slot = item;
                }
            }
        }
        return Ok(());
    }
    if all(|key| matches!(key, Value::String(_))) {
        // Each key's first eight bytes, big-endian and padded with zeros,
        // order keys as their text does as far as they go: most
        // comparisons need nothing else.
        let mut pairs = Vec::with_capacity(items.len());
        for (&key, &item) in keys.unwrap_or(items).iter().zip(items.iter()) {
            let Value::String(text) = key else {
                unreachable!("checked above");
            };
            let text = heap.get_string(text)?;
            let mut prefix = [0u8; 8];
            let len = text.len().min(8);
            prefix[..len].copy_from_slice(&text.as_bytes()[..len]);
            pairs.push(((u64::from_be_bytes(prefix), text), item));
        }
        let order = |a: &(u64, &str), b: &(u64, &str)| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1));
        match keys {
            // Equal strings are one value: stability does not matter.
            None => pairs.sort_unstable_by(|a, b| order(&a.0, &b.0)),
            Some(_) => pairs.sort_by(|a, b| order(&a.0, &b.0)),
        }
        for (slot, (_, item)) in items.iter_mut().zip(pairs) {
            *slot = item;
        }
        return Ok(());
    }
    let mut failure = None;
    let mut compare = |a: Value, b: Value| {
        compare_values(heap, a, b).unwrap_or_else(|err| {
            failure.get_or_insert(err);
            Ordering::Equal
        })
    };
    match keys {
        None => items.sort_by(|&a, &b| compare(a, b)),
        Some(keys) => {
            let mut pairs: Vec<(Value, Value)> =
                keys.iter().copied().zip(items.iter().copied()).collect();
            pairs.sort_by(|&(a, _), &(b, _)| compare(a, b));
            for (slot, (_, item)) in items.iter_mut().zip(pairs) {
                *slot = item;
            }
        }
    }
    failure.map_or(Ok(()), Err)
}

/// The smallest (`want` is `Less`) or largest element; `void` if none.
fn extreme(heap: &ValueHolder, items: &[Value], want: Ordering) -> WalrusResult<Value> {
    let mut best: Option<Value> = None;
    for &item in items {
        best = Some(match best {
            Some(current) if compare_values(heap, item, current)? != want => current,
            _ => item,
        });
    }
    Ok(best.unwrap_or(Value::Void))
}

fn sum(items: &[Value]) -> WalrusResult<Value> {
    let mut total = Value::Int(0);
    for &item in items {
        total = match (total, item) {
            (Value::Int(a), Value::Int(b)) => a
                .checked_add(b)
                .map(Value::Int)
                .ok_or_else(|| error("Integer overflow in sum()".into()))?,
            (Value::Int(a), Value::Float(b)) => Value::float(a as f64 + b.get()),
            (Value::Float(a), Value::Int(b)) => Value::float(a.get() + b as f64),
            (Value::Float(a), Value::Float(b)) => Value::float(a.get() + b.get()),
            (_, other) => {
                return Err(error(format!(
                    "sum() needs numbers, found {}",
                    other.get_type()
                )));
            }
        };
    }
    Ok(total)
}

/// Dispatch a method call on a list. `None` if lists have no built-in
/// method of that name.
pub fn dispatch_list_method(
    heap: &mut ValueHolder,
    key: ListKey,
    method_sym: StringKey,
    args: &[Value],
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<Option<Value>> {
    let method = heap.get_string(method_sym)?;
    let arity = |expected| check_arity(method, expected, args.len(), span, source_ref);

    let value = match method {
        "push" => {
            arity(1)?;
            heap.list_push(key, args[0])?;
            Value::Void
        }
        "pop" => {
            arity(0)?;
            heap.get_mut_list(key)?.pop().ok_or_else(|| {
                Box::new(WalrusError::EmptyListPop {
                    context: source_ref.error_context(span),
                })
            })?
        }
        "len" => {
            arity(0)?;
            Value::Int(heap.get_list(key)?.len() as i64)
        }
        "is_empty" => {
            arity(0)?;
            Value::bool(heap.get_list(key)?.is_empty())
        }
        "clear" => {
            arity(0)?;
            heap.get_mut_list(key)?.clear();
            Value::Void
        }
        "reverse" => {
            arity(0)?;
            heap.get_mut_list(key)?.reverse();
            Value::Void
        }
        "contains" => {
            arity(1)?;
            Value::bool(index_of(heap, heap.get_list(key)?, args[0])?.is_some())
        }
        "index_of" => {
            arity(1)?;
            let found = index_of(heap, heap.get_list(key)?, args[0])?;
            Value::Int(found.map_or(-1, |index| index as i64))
        }
        "count" => {
            arity(1)?;
            let mut count = 0;
            for &item in heap.get_list(key)? {
                if heap.values_equal(item, args[0])? {
                    count += 1;
                }
            }
            Value::Int(count)
        }
        "insert" => {
            arity(2)?;
            let index = int_arg(args, 0, span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            let len = list.len();
            let at = position(index, len, true)
                .ok_or_else(|| out_of_bounds(index, len, span, source_ref))?;
            list.insert(at, args[1]);
            Value::Void
        }
        "remove" => {
            arity(1)?;
            let index = int_arg(args, 0, span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            let len = list.len();
            let at = position(index, len, false)
                .ok_or_else(|| out_of_bounds(index, len, span, source_ref))?;
            list.remove(at)
        }
        "first" | "last" => {
            arity(0)?;
            let list = heap.get_list(key)?;
            let item = if method == "first" {
                list.first()
            } else {
                list.last()
            };
            item.copied().unwrap_or(Value::Void)
        }
        "slice" => {
            check_arity_range(method, (1, 2), args.len(), span, source_ref)?;
            let start = int_arg(args, 0, span, source_ref)?;
            let end = if args.len() == 2 {
                Some(int_arg(args, 1, span, source_ref)?)
            } else {
                None
            };
            let list = heap.get_list(key)?;
            let items = list[slice_range(start, end, list.len())].to_vec();
            heap.push(HeapValue::List(items))
        }
        "copy" => {
            arity(0)?;
            let items = heap.get_list(key)?.clone();
            heap.push(HeapValue::List(items))
        }
        "extend" => {
            arity(1)?;
            // Append straight from the other sequence: take this list out
            // of the heap while reading it.
            let mut items = std::mem::take(heap.get_mut_list(key)?);
            let before = items.capacity();
            let appended = match args[0] {
                Value::List(other) if other == key => {
                    items.extend_from_within(..);
                    Ok(())
                }
                other => sequence_arg(heap, other, span, source_ref)
                    .map(|more| items.extend_from_slice(more)),
            };
            let after = items.capacity();
            *heap.get_mut_list(key)? = items;
            appended?;
            heap.record_list_growth(before, after);
            Value::Void
        }
        "join" => {
            arity(1)?;
            let separator = string_arg(heap, args, 0, span, source_ref)?;
            let mut joined = String::new();
            for (index, &item) in heap.get_list(key)?.iter().enumerate() {
                if index > 0 {
                    joined.push_str(separator);
                }
                heap.write_str(&mut joined, item)?;
            }
            heap.push(HeapValue::String(&joined))
        }
        "min" | "max" => {
            arity(0)?;
            let want = if method == "min" {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            extreme(heap, heap.get_list(key)?, want)?
        }
        "sum" => {
            arity(0)?;
            sum(heap.get_list(key)?)?
        }
        "sort" => {
            arity(0)?;
            let mut items = std::mem::take(heap.get_mut_list(key)?);
            let sorted = sort_values(heap, &mut items, None);
            *heap.get_mut_list(key)? = items;
            sorted?;
            Value::Void
        }
        "sorted" => {
            arity(0)?;
            let mut items = heap.get_list(key)?.clone();
            sort_values(heap, &mut items, None)?;
            heap.push(HeapValue::List(items))
        }
        "sort_by_keys" => {
            arity(1)?;
            let keys = sequence_arg(heap, args[0], span, source_ref)?;
            if keys.len() != heap.get_list(key)?.len() {
                return Err(error("sort_by_keys() needs one key per element".into()));
            }
            let keys = keys.to_vec();
            let mut items = std::mem::take(heap.get_mut_list(key)?);
            let sorted = sort_values(heap, &mut items, Some(&keys));
            *heap.get_mut_list(key)? = items;
            sorted?;
            Value::Void
        }
        "enumerate" => {
            arity(0)?;
            let items = heap.get_list(key)?.clone();
            let pairs = items
                .into_iter()
                .enumerate()
                .map(|(index, item)| heap.push(HeapValue::Tuple(&[Value::Int(index as i64), item])))
                .collect();
            heap.push(HeapValue::List(pairs))
        }
        "zip" => {
            arity(1)?;
            let other = sequence_arg(heap, args[0], span, source_ref)?.to_vec();
            let items = heap.get_list(key)?.clone();
            let pairs = items
                .into_iter()
                .zip(other)
                .map(|(a, b)| heap.push(HeapValue::Tuple(&[a, b])))
                .collect();
            heap.push(HeapValue::List(pairs))
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

fn index_of(heap: &ValueHolder, items: &[Value], wanted: Value) -> WalrusResult<Option<usize>> {
    for (index, &item) in items.iter().enumerate() {
        if heap.values_equal(item, wanted)? {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

/// Pad `text` to `width` characters with `fill` on the left or right.
fn pad(text: &str, width: i64, fill: &str, left: bool) -> WalrusResult<String> {
    let mut fill_chars = fill.chars();
    let (Some(fill), None) = (fill_chars.next(), fill_chars.next()) else {
        return Err(error(
            "The fill of pad_left() or pad_right() must be one character".into(),
        ));
    };
    let missing = (width.max(0) as usize).saturating_sub(text.chars().count());
    let padding: String = std::iter::repeat_n(fill, missing).collect();
    Ok(if left {
        padding + text
    } else {
        text.to_string() + &padding
    })
}

/// Dispatch a method call on a string. `None` if strings have no built-in
/// method of that name.
/// The byte range of `part`, a slice of `text`, within `text`.
fn subslice_range(text: &str, part: &str) -> std::ops::Range<usize> {
    let start = part.as_ptr() as usize - text.as_ptr() as usize;
    start..start + part.len()
}

/// `text` as a `char`, if it is one ASCII character: searching for a
/// `char` uses `memchr`, much faster than searching for a `&str`.
fn single_char(text: &str) -> Option<char> {
    match text.as_bytes() {
        &[byte] if byte.is_ascii() => Some(char::from(byte)),
        _ => None,
    }
}

/// A list of the parts of the string `key` at `ranges`.
fn substrings(
    heap: &mut ValueHolder,
    key: StringKey,
    ranges: Vec<std::ops::Range<usize>>,
) -> WalrusResult<Value> {
    let mut parts = Vec::with_capacity(ranges.len());
    for range in ranges {
        parts.push(Value::String(heap.intern_substring(key, range)?));
    }
    Ok(heap.push(HeapValue::List(parts)))
}

pub fn dispatch_string_method(
    heap: &mut ValueHolder,
    key: StringKey,
    method_sym: StringKey,
    args: &[Value],
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<Option<Value>> {
    let method = heap.get_string(method_sym)?;
    let arity = |expected| check_arity(method, expected, args.len(), span, source_ref);
    let (text, chars) = heap.get_string_chars(key)?;

    let value = match method {
        "len" => {
            arity(0)?;
            Value::Int(chars as i64)
        }
        "is_empty" => {
            arity(0)?;
            Value::bool(text.is_empty())
        }
        "upper" | "lower" | "trim" | "trim_start" | "trim_end" => {
            arity(0)?;
            let result = match method {
                "upper" => text.to_uppercase(),
                "lower" => text.to_lowercase(),
                "trim" => text.trim().to_string(),
                "trim_start" => text.trim_start().to_string(),
                _ => text.trim_end().to_string(),
            };
            heap.push(HeapValue::String(&result))
        }
        "split" => {
            arity(1)?;
            let delimiter = string_arg(heap, args, 0, span, source_ref)?;
            // A one-character delimiter is found with `memchr`.
            let ranges: Vec<_> = match single_char(delimiter) {
                Some(delimiter) => text
                    .split(delimiter)
                    .map(|part| subslice_range(text, part))
                    .collect(),
                None => text
                    .split(delimiter)
                    .map(|part| subslice_range(text, part))
                    .collect(),
            };
            substrings(heap, key, ranges)?
        }
        "lines" => {
            arity(0)?;
            let ranges: Vec<_> = text
                .lines()
                .map(|part| subslice_range(text, part))
                .collect();
            substrings(heap, key, ranges)?
        }
        "chars" => {
            arity(0)?;
            let ranges: Vec<_> = text
                .char_indices()
                .map(|(start, c)| start..start + c.len_utf8())
                .collect();
            substrings(heap, key, ranges)?
        }
        "starts_with" | "ends_with" | "contains" => {
            arity(1)?;
            let other = string_arg(heap, args, 0, span, source_ref)?;
            Value::bool(match method {
                "starts_with" => text.starts_with(other),
                "ends_with" => text.ends_with(other),
                _ => match single_char(other) {
                    Some(other) => text.contains(other),
                    None => text.contains(other),
                },
            })
        }
        "find" => {
            arity(1)?;
            let needle = string_arg(heap, args, 0, span, source_ref)?;
            // A character index, as indexing a string counts characters.
            let found = match single_char(needle) {
                Some(needle) => text.find(needle),
                None => text.find(needle),
            };
            let found = found.map(|byte| {
                if chars == text.len() {
                    byte as i64
                } else {
                    text[..byte].chars().count() as i64
                }
            });
            Value::Int(found.unwrap_or(-1))
        }
        "replace" => {
            arity(2)?;
            let from = string_arg(heap, args, 0, span, source_ref)?;
            let to = string_arg(heap, args, 1, span, source_ref)?;
            let replaced = match single_char(from) {
                Some(from) => text.replace(from, to),
                None => text.replace(from, to),
            };
            heap.push(HeapValue::String(&replaced))
        }
        "repeat" => {
            arity(1)?;
            let count = int_arg(args, 0, span, source_ref)?;
            let count = usize::try_from(count)
                .map_err(|_| error("repeat() needs a count of at least 0".into()))?;
            if text.len().saturating_mul(count) > isize::MAX as usize / 2 {
                return Err(error("repeat() would make a string too large".into()));
            }
            let repeated = text.repeat(count);
            heap.push(HeapValue::String(&repeated))
        }
        "pad_left" | "pad_right" => {
            check_arity_range(method, (1, 2), args.len(), span, source_ref)?;
            let width = int_arg(args, 0, span, source_ref)?;
            let fill = if args.len() == 2 {
                string_arg(heap, args, 1, span, source_ref)?
            } else {
                " "
            };
            let padded = pad(text, width, fill, method == "pad_left")?;
            heap.push(HeapValue::String(&padded))
        }
        "slice" => {
            check_arity_range(method, (1, 2), args.len(), span, source_ref)?;
            let start = int_arg(args, 0, span, source_ref)?;
            let end = if args.len() == 2 {
                Some(int_arg(args, 1, span, source_ref)?)
            } else {
                None
            };
            let bytes = super::ops::char_range(text, chars, slice_range(start, end, chars));
            Value::String(heap.intern_substring(key, bytes)?)
        }
        "to_int" => {
            arity(0)?;
            let trimmed = text.trim();
            let parsed = trimmed
                .parse::<i64>()
                .map_err(|_| error(format!("Cannot convert '{trimmed}' to an int")))?;
            Value::Int(parsed)
        }
        "to_float" => {
            arity(0)?;
            let trimmed = text.trim();
            let parsed = trimmed
                .parse::<f64>()
                .map_err(|_| error(format!("Cannot convert '{trimmed}' to a float")))?;
            Value::float(parsed)
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

/// Dispatch a method call on a dict. `None` if dicts have no built-in
/// method of that name.
pub fn dispatch_dict_method(
    heap: &mut ValueHolder,
    key: DictKey,
    method_sym: StringKey,
    args: &[Value],
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<Option<Value>> {
    let method = heap.get_string(method_sym)?;
    let arity = |expected| check_arity(method, expected, args.len(), span, source_ref);

    let value = match method {
        "len" => {
            arity(0)?;
            Value::Int(heap.get_dict(key)?.len() as i64)
        }
        "is_empty" => {
            arity(0)?;
            Value::bool(heap.get_dict(key)?.is_empty())
        }
        "keys" => {
            arity(0)?;
            let keys = heap.get_dict(key)?.keys().copied().collect();
            heap.push(HeapValue::List(keys))
        }
        "values" => {
            arity(0)?;
            let values = heap.get_dict(key)?.values().copied().collect();
            heap.push(HeapValue::List(values))
        }
        "items" => {
            arity(0)?;
            let entries: Vec<(Value, Value)> =
                heap.get_dict(key)?.iter().map(|(&k, &v)| (k, v)).collect();
            let items = entries
                .into_iter()
                .map(|(k, v)| heap.push(HeapValue::Tuple(&[k, v])))
                .collect();
            heap.push(HeapValue::List(items))
        }
        "contains" => {
            arity(1)?;
            check_dict_key(args[0], span, source_ref)?;
            Value::bool(heap.get_dict(key)?.contains_key(&args[0]))
        }
        "get" => {
            check_arity_range(method, (1, 2), args.len(), span, source_ref)?;
            check_dict_key(args[0], span, source_ref)?;
            let default = args.get(1).copied().unwrap_or(Value::Void);
            heap.get_dict(key)?
                .get(&args[0])
                .copied()
                .unwrap_or(default)
        }
        "get_or_set" => {
            arity(2)?;
            check_dict_key(args[0], span, source_ref)?;
            *heap.get_mut_dict(key)?.entry(args[0]).or_insert(args[1])
        }
        "set" => {
            arity(2)?;
            check_dict_key(args[0], span, source_ref)?;
            heap.dict_insert(key, args[0], args[1])?;
            Value::Void
        }
        "merge" | "update" => {
            arity(1)?;
            let Value::Dict(other) = args[0] else {
                return Err(type_error("dict", args[0], span, source_ref));
            };
            let entries: Vec<(Value, Value)> = heap
                .get_dict(other)?
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            if method == "update" {
                heap.get_mut_dict(key)?.extend(entries);
                Value::Void
            } else {
                let mut merged: FxHashMap<Value, Value> = heap.get_dict(key)?.clone();
                merged.extend(entries);
                heap.push(HeapValue::Dict(merged))
            }
        }
        "copy" => {
            arity(0)?;
            let copy = heap.get_dict(key)?.clone();
            heap.push(HeapValue::Dict(copy))
        }
        "clear" => {
            arity(0)?;
            heap.get_mut_dict(key)?.clear();
            Value::Void
        }
        "remove" => {
            arity(1)?;
            check_dict_key(args[0], span, source_ref)?;
            heap.get_mut_dict(key)?
                .remove(&args[0])
                .unwrap_or(Value::Void)
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_clamp_and_count_from_the_end() {
        assert_eq!(slice_range(1, Some(3), 5), 1..3);
        assert_eq!(slice_range(-2, None, 5), 3..5);
        assert_eq!(slice_range(-10, Some(100), 5), 0..5);
        assert_eq!(slice_range(4, Some(2), 5), 4..4);
    }

    #[test]
    fn positions_count_from_the_end() {
        assert_eq!(position(-1, 3, false), Some(2));
        assert_eq!(position(3, 3, false), None);
        assert_eq!(position(3, 3, true), Some(3));
        assert_eq!(position(-4, 3, true), None);
    }

    #[test]
    fn values_order() {
        let mut heap = ValueHolder::new();
        let a = heap.push(HeapValue::String("apple"));
        let b = heap.push(HeapValue::String("banana"));
        assert_eq!(compare_values(&heap, a, b).unwrap(), Ordering::Less);
        assert_eq!(
            compare_values(&heap, Value::Int(2), Value::float(1.5)).unwrap(),
            Ordering::Greater
        );
        let short = heap.push(HeapValue::List(vec![Value::Int(1)]));
        let long = heap.push(HeapValue::List(vec![Value::Int(1), Value::Int(0)]));
        assert_eq!(compare_values(&heap, short, long).unwrap(), Ordering::Less);
        assert!(compare_values(&heap, a, Value::Int(1)).is_err());
    }
}
