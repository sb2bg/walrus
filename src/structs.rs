use std::rc::Rc;

use crate::arenas::{StringKey, StructDefKey};
use crate::function::WalrusFunction;
use crate::value::Value;

/// A small map keyed by interned name, searched linearly. Structs have few
/// methods and fields, and comparing a few one-word keys is faster than
/// hashing one, and the map takes a fraction of a hash table's memory.
#[derive(Debug, Clone)]
pub struct NameMap<V> {
    entries: Vec<(StringKey, V)>,
}

impl<V> Default for NameMap<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<V> NameMap<V> {
    #[inline]
    pub fn get(&self, name: StringKey) -> Option<&V> {
        self.entries
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value)
    }

    pub fn insert(&mut self, name: StringKey, value: V) {
        match self.entries.iter_mut().find(|(key, _)| *key == name) {
            Some((_, slot)) => *slot = value,
            None => self.entries.push((name, value)),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Entries in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (StringKey, &V)> {
        self.entries.iter().map(|(key, value)| (*key, value))
    }
}

/// A struct definition (the "type"). Methods are keyed by interned name so
/// method dispatch never allocates or hashes string contents.
#[derive(Debug, Clone)]
pub struct StructDefinition {
    name: Rc<str>,
    methods: NameMap<WalrusFunction>,
}

impl StructDefinition {
    pub fn new(name: impl Into<Rc<str>>) -> Self {
        Self {
            name: name.into(),
            methods: NameMap::default(),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shared_name(&self) -> Rc<str> {
        Rc::clone(&self.name)
    }

    pub fn add_method(&mut self, name: StringKey, function: WalrusFunction) {
        self.methods.insert(name, function);
    }

    pub fn get_method(&self, name: StringKey) -> Option<&WalrusFunction> {
        self.methods.get(name)
    }

    pub fn methods(&self) -> &NameMap<WalrusFunction> {
        &self.methods
    }
}

/// An instance of a struct. Fields are keyed by interned name.
#[derive(Debug, Clone)]
pub struct StructInstance {
    struct_def: StructDefKey,
    fields: NameMap<Value>,
}

impl StructInstance {
    pub fn new(struct_def: StructDefKey) -> Self {
        Self {
            struct_def,
            fields: NameMap::default(),
        }
    }

    pub fn struct_def(&self) -> StructDefKey {
        self.struct_def
    }

    pub fn set_field(&mut self, name: StringKey, value: Value) {
        self.fields.insert(name, value);
    }

    pub fn get_field(&self, name: StringKey) -> Option<Value> {
        self.fields.get(name).copied()
    }

    pub fn fields(&self) -> &NameMap<Value> {
        &self.fields
    }
}
