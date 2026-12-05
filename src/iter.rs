//! Iterator state stored on the heap.
//!
//! Iterators only hold positions and keys. Advancing one needs read access to
//! the collection it walks, which the heap provides in
//! [`ValueHolder::iter_next`](crate::arenas::ValueHolder::iter_next).

use rustc_hash::FxHashMap;

use crate::arenas::{DictKey, ListKey, StringKey, TupleKey};
use crate::range::RangeValue;
use crate::value::Value;

#[derive(Debug, Clone)]
pub enum ValueIter {
    Range(RangeIter),
    Collection(CollectionIter),
    Dict(DictIter),
    Str(StrIter),
}

impl ValueIter {
    /// The heap value this iterator keeps alive, if any.
    pub fn referenced_value(&self) -> Option<Value> {
        match self {
            ValueIter::Range(_) => None,
            ValueIter::Collection(iter) => Some(iter.source_value()),
            ValueIter::Dict(iter) => Some(Value::Dict(iter.dict)),
            ValueIter::Str(iter) => Some(Value::String(iter.string)),
        }
    }

    /// Keys captured by a dict iterator, which must also stay alive.
    pub fn captured_keys(&self) -> &[Value] {
        match self {
            ValueIter::Dict(iter) => &iter.keys,
            _ => &[],
        }
    }
}

#[derive(Debug, Clone)]
pub struct RangeIter {
    next: i64,
    end: i64,
}

impl RangeIter {
    pub fn new(range: RangeValue) -> Self {
        Self {
            next: range.start,
            end: range.end,
        }
    }

    pub fn next(&mut self) -> Option<i64> {
        if self.next >= self.end {
            return None;
        }
        let value = self.next;
        self.next += 1;
        Some(value)
    }
}

#[derive(Debug, Clone)]
pub struct StrIter {
    pub(crate) string: StringKey,
    byte_index: usize,
}

impl StrIter {
    pub fn new(string: StringKey) -> Self {
        Self {
            string,
            byte_index: 0,
        }
    }

    /// Advance over `text`, the contents of the iterated string.
    pub fn next_char(&mut self, text: &str) -> Option<char> {
        let ch = text.get(self.byte_index..)?.chars().next()?;
        self.byte_index += ch.len_utf8();
        Some(ch)
    }
}

/// Iterates a snapshot of a dictionary's keys, yielding `(key, value)` pairs
/// for keys that are still present when reached.
#[derive(Debug, Clone)]
pub struct DictIter {
    pub(crate) dict: DictKey,
    keys: Vec<Value>,
    index: usize,
}

impl DictIter {
    pub fn new(dict_key: DictKey, dict: &FxHashMap<Value, Value>) -> Self {
        Self {
            dict: dict_key,
            keys: dict.keys().copied().collect(),
            index: 0,
        }
    }

    pub fn next_entry(&mut self, dict: &FxHashMap<Value, Value>) -> Option<(Value, Value)> {
        while let Some(&key) = self.keys.get(self.index) {
            self.index += 1;
            if let Some(&value) = dict.get(&key) {
                return Some((key, value));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy)]
pub enum CollectionSource {
    List(ListKey),
    Tuple(TupleKey),
}

#[derive(Debug, Clone)]
pub struct CollectionIter {
    pub(crate) source: CollectionSource,
    index: usize,
}

impl CollectionIter {
    pub fn from_list(list: ListKey) -> Self {
        Self {
            source: CollectionSource::List(list),
            index: 0,
        }
    }

    pub fn from_tuple(tuple: TupleKey) -> Self {
        Self {
            source: CollectionSource::Tuple(tuple),
            index: 0,
        }
    }

    pub fn source_value(&self) -> Value {
        match self.source {
            CollectionSource::List(key) => Value::List(key),
            CollectionSource::Tuple(key) => Value::Tuple(key),
        }
    }

    /// Advance over `items`, the current contents of the iterated collection.
    pub fn next(&mut self, items: &[Value]) -> Option<Value> {
        let value = items.get(self.index).copied()?;
        self.index += 1;
        Some(value)
    }
}
