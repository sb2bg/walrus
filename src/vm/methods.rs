//! Built-in methods for Walrus types.
//!
//! This module defines methods that can be called on built-in types like lists,
//! strings, and dicts. To add a new method:
//!
//! 1. Add the method to the appropriate `dispatch_*_method` function
//! 2. Implement the method logic
//!
//! Example: Adding a `clear` method to lists:
//! ```ignore
//! "clear" => {
//!     check_arity("clear", 0, args.len(), span, source_ref)?;
//!     list.clear();
//!     Ok(Value::Void)
//! }
//! ```

use crate::WalrusResult;
use crate::arenas::{DictKey, HeapValue, ListKey, StringKey, ValueHolder};
use crate::error::WalrusError;
use crate::source_ref::SourceRef;
use crate::span::Span;
use crate::value::Value;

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
        other => Err(Box::new(WalrusError::TypeMismatch {
            expected: "string".to_string(),
            found: other.get_type().to_string(),
            context: source_ref.error_context(span),
        })),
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
        other => Err(Box::new(WalrusError::TypeMismatch {
            expected: "int".to_string(),
            found: other.get_type().to_string(),
            context: source_ref.error_context(span),
        })),
    }
}

/// Dispatch a method call on a list.
pub fn dispatch_list_method(
    heap: &mut ValueHolder,
    key: ListKey,
    method_sym: StringKey,
    args: &[Value],
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<Value> {
    let method = heap.get_string(method_sym)?;

    match method {
        "push" => {
            check_arity("push", 1, args.len(), span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            list.push(args[0]);
            Ok(Value::Void)
        }
        "pop" => {
            check_arity("pop", 0, args.len(), span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            list.pop().ok_or_else(|| {
                Box::new(WalrusError::EmptyListPop {
                    context: source_ref.error_context(span),
                })
            })
        }
        "len" => {
            check_arity("len", 0, args.len(), span, source_ref)?;
            let list = heap.get_list(key)?;
            Ok(Value::Int(list.len() as i64))
        }
        "clear" => {
            check_arity("clear", 0, args.len(), span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            list.clear();
            Ok(Value::Void)
        }
        "reverse" => {
            check_arity("reverse", 0, args.len(), span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            list.reverse();
            Ok(Value::Void)
        }
        "contains" => {
            check_arity("contains", 1, args.len(), span, source_ref)?;
            for &value in heap.get_list(key)? {
                if heap.values_equal(value, args[0])? {
                    return Ok(Value::bool(true));
                }
            }
            Ok(Value::bool(false))
        }
        "insert" => {
            check_arity("insert", 2, args.len(), span, source_ref)?;
            let index = int_arg(args, 0, span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            let len = list.len() as i64;
            let index = if index < 0 { len + index } else { index };
            if index < 0 || index > len {
                return Err(Box::new(WalrusError::IndexOutOfBounds {
                    index,
                    len: len as usize,
                    index_span: None,
                    context: source_ref.error_context(span),
                }));
            }
            list.insert(index as usize, args[1]);
            Ok(Value::Void)
        }
        "remove" => {
            check_arity("remove", 1, args.len(), span, source_ref)?;
            let index = int_arg(args, 0, span, source_ref)?;
            let list = heap.get_mut_list(key)?;
            let len = list.len() as i64;
            let index = if index < 0 { len + index } else { index };
            if index < 0 || index >= len {
                return Err(Box::new(WalrusError::IndexOutOfBounds {
                    index,
                    len: len as usize,
                    index_span: None,
                    context: source_ref.error_context(span),
                }));
            }
            let removed = list.remove(index as usize);
            Ok(removed)
        }
        _ => Err(Box::new(WalrusError::MethodNotFound {
            type_name: "list".to_string(),
            method: method.to_string(),
            context: source_ref.error_context(span),
        })),
    }
}

/// Dispatch a method call on a string.
pub fn dispatch_string_method(
    heap: &mut ValueHolder,
    key: StringKey,
    method_sym: StringKey,
    args: &[Value],
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<Value> {
    let method = heap.get_string(method_sym)?;

    match method {
        "len" => {
            check_arity("len", 0, args.len(), span, source_ref)?;
            let s = heap.get_string(key)?;
            Ok(Value::Int(s.chars().count() as i64))
        }
        "upper" => {
            check_arity("upper", 0, args.len(), span, source_ref)?;
            let s = heap.get_string(key)?;
            let upper = s.to_uppercase();
            Ok(heap.push(HeapValue::String(&upper)))
        }
        "lower" => {
            check_arity("lower", 0, args.len(), span, source_ref)?;
            let s = heap.get_string(key)?;
            let lower = s.to_lowercase();
            Ok(heap.push(HeapValue::String(&lower)))
        }
        "trim" => {
            check_arity("trim", 0, args.len(), span, source_ref)?;
            let s = heap.get_string(key)?;
            let trimmed = s.trim().to_string();
            Ok(heap.push(HeapValue::String(&trimmed)))
        }
        "split" => {
            check_arity("split", 1, args.len(), span, source_ref)?;
            let delimiter = string_arg(heap, args, 0, span, source_ref)?;
            let parts: Vec<String> = heap
                .get_string(key)?
                .split(delimiter)
                .map(str::to_string)
                .collect();
            let part_values: Vec<Value> = parts
                .iter()
                .map(|part| heap.push(HeapValue::String(part)))
                .collect();
            Ok(heap.push(HeapValue::List(part_values)))
        }
        "starts_with" => {
            check_arity("starts_with", 1, args.len(), span, source_ref)?;
            let prefix = string_arg(heap, args, 0, span, source_ref)?;
            let s = heap.get_string(key)?;
            Ok(Value::bool(s.starts_with(prefix)))
        }
        "ends_with" => {
            check_arity("ends_with", 1, args.len(), span, source_ref)?;
            let suffix = string_arg(heap, args, 0, span, source_ref)?;
            let s = heap.get_string(key)?;
            Ok(Value::bool(s.ends_with(suffix)))
        }
        "contains" => {
            check_arity("contains", 1, args.len(), span, source_ref)?;
            let needle = string_arg(heap, args, 0, span, source_ref)?;
            let s = heap.get_string(key)?;
            Ok(Value::bool(s.contains(needle)))
        }
        "replace" => {
            check_arity("replace", 2, args.len(), span, source_ref)?;
            let from = string_arg(heap, args, 0, span, source_ref)?;
            let to = string_arg(heap, args, 1, span, source_ref)?;
            let s = heap.get_string(key)?;
            let replaced = s.replace(from, to);
            Ok(heap.push(HeapValue::String(&replaced)))
        }
        _ => Err(Box::new(WalrusError::MethodNotFound {
            type_name: "string".to_string(),
            method: method.to_string(),
            context: source_ref.error_context(span),
        })),
    }
}

/// Dispatch a method call on a dict.
pub fn dispatch_dict_method(
    heap: &mut ValueHolder,
    key: DictKey,
    method_sym: StringKey,
    args: &[Value],
    span: Span,
    source_ref: &SourceRef<'_>,
) -> WalrusResult<Value> {
    let method = heap.get_string(method_sym)?;

    match method {
        "len" => {
            check_arity("len", 0, args.len(), span, source_ref)?;
            let dict = heap.get_dict(key)?;
            Ok(Value::Int(dict.len() as i64))
        }
        "keys" => {
            check_arity("keys", 0, args.len(), span, source_ref)?;
            let dict = heap.get_dict(key)?;
            let keys: Vec<Value> = dict.keys().copied().collect();
            Ok(heap.push(HeapValue::List(keys)))
        }
        "values" => {
            check_arity("values", 0, args.len(), span, source_ref)?;
            let dict = heap.get_dict(key)?;
            let values: Vec<Value> = dict.values().copied().collect();
            Ok(heap.push(HeapValue::List(values)))
        }
        "contains" => {
            check_arity("contains", 1, args.len(), span, source_ref)?;
            check_dict_key(args[0], span, source_ref)?;
            let dict = heap.get_dict(key)?;
            let found = dict.contains_key(&args[0]);
            Ok(Value::bool(found))
        }
        "get" => {
            check_arity("get", 2, args.len(), span, source_ref)?;
            check_dict_key(args[0], span, source_ref)?;
            let dict = heap.get_dict(key)?;
            match dict.get(&args[0]) {
                Some(value) => Ok(*value),
                None => Ok(args[1]), // Return default
            }
        }
        "clear" => {
            check_arity("clear", 0, args.len(), span, source_ref)?;
            let dict = heap.get_mut_dict(key)?;
            dict.clear();
            Ok(Value::Void)
        }
        "remove" => {
            check_arity("remove", 1, args.len(), span, source_ref)?;
            check_dict_key(args[0], span, source_ref)?;
            let dict = heap.get_mut_dict(key)?;
            match dict.remove(&args[0]) {
                Some(value) => Ok(value),
                None => Ok(Value::Void),
            }
        }
        _ => Err(Box::new(WalrusError::MethodNotFound {
            type_name: "dict".to_string(),
            method: method.to_string(),
            context: source_ref.error_context(span),
        })),
    }
}
