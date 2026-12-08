use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::arenas::{StringKey, StructDefKey};
use crate::function::WalrusFunction;
use crate::value::Value;

/// A small map keyed by interned name, searched linearly. Structs have few
/// methods and fields, and comparing a few one-word keys is faster than
/// hashing one, and the map takes a fraction of a hash table's memory.
#[derive(Debug, Clone)]
pub struct NameMap<V> {
    entries: Vec<Named<V>>,
}

/// An entry of a [`NameMap`].
#[derive(Debug, Clone)]
struct Named<V> {
    name: StringKey,
    value: V,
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
            .find(|entry| entry.name == name)
            .map(|entry| &entry.value)
    }

    pub fn insert(&mut self, name: StringKey, value: V) {
        match self.entries.iter_mut().find(|entry| entry.name == name) {
            Some(entry) => entry.value = value,
            None => self.entries.push(Named { name, value }),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Entries in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (StringKey, &V)> {
        self.entries.iter().map(|entry| (entry.name, &entry.value))
    }
}

/// A struct definition (the "type"). Methods are keyed by interned name so
/// method dispatch never allocates or hashes string contents.
#[derive(Debug, Clone)]
pub struct StructDefinition {
    name: Rc<str>,
    methods: NameMap<WalrusFunction>,
    /// The name of the `init` method, if it has one, so that construction
    /// finds it without looking the name up.
    init: Option<StringKey>,
    /// The declared fields of a struct whose `init` only sets them from its
    /// arguments, in order: construction sets them without running it.
    field_init: Option<Rc<[StringKey]>>,
    /// The shape of instances made from `field_init`, once one has been.
    init_shape: Cell<Option<&'static Shape>>,
    /// The most fields native code has seen an instance gain, so that new
    /// instances start with room for them (see `StructInstance::with_capacity`).
    field_hint: Cell<u32>,
}

impl StructDefinition {
    pub fn new(name: impl Into<Rc<str>>) -> Self {
        Self {
            name: name.into(),
            methods: NameMap::default(),
            init: None,
            field_init: None,
            init_shape: Cell::new(None),
            field_hint: Cell::new(0),
        }
    }

    /// How many fields new instances should have room for.
    pub fn field_hint(&self) -> usize {
        self.field_hint.get() as usize
    }

    /// Note that an instance has `count` fields.
    pub fn note_field_count(&self, count: usize) {
        let count = count.min(MAX_SHAPE_FIELDS) as u32;
        if count > self.field_hint.get() {
            self.field_hint.set(count);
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

    /// Make method `name` the one construction runs.
    pub fn set_init(&mut self, name: StringKey) {
        self.init = Some(name);
    }

    /// The name of the method construction runs, if any.
    pub fn init_name(&self) -> Option<StringKey> {
        self.init
    }

    /// The method construction runs, if any.
    /// Note that `init` only sets the fields `names` from its arguments.
    pub fn set_field_init(&mut self, names: Rc<[StringKey]>) {
        self.field_init = Some(names);
        self.init_shape.set(None);
    }

    /// How many fields an instance made from `count` arguments should have
    /// room for, if `field_init` takes that many (see [`Self::construct`]).
    #[inline]
    pub fn init_capacity(&self, count: usize) -> Option<usize> {
        let names = self.field_init.as_deref()?;
        (names.len() == count).then(|| self.field_hint().max(count))
    }

    /// A new instance of this definition, `key`, with its `field_init`
    /// fields set to `values`, kept in `buffer` (empty), or `None` if the
    /// counts differ. Instances made so all have the same shape: after the
    /// first, it is reused rather than found field by field.
    #[inline]
    pub fn construct(
        &self,
        key: StructDefKey,
        values: &[Value],
        mut buffer: Vec<Value>,
    ) -> Option<StructInstance> {
        let names = self.field_init.as_deref()?;
        if names.len() != values.len() {
            return None;
        }
        if let Some(shape) = self.init_shape.get() {
            buffer.extend_from_slice(values);
            return Some(StructInstance {
                struct_def: key,
                shape,
                values: buffer,
                names: None,
            });
        }
        let mut instance = StructInstance {
            values: buffer,
            ..StructInstance::new(key)
        };
        for (&name, &value) in names.iter().zip(values) {
            instance.set_field(name, value);
        }
        // Reuse the shape only if each name took a slot of its own, in order.
        if instance.names.is_none() && instance.values.len() == names.len() {
            self.init_shape.set(Some(instance.shape));
        }
        Some(instance)
    }

    /// The fields construction sets from its arguments, when `init` does
    /// nothing else.
    pub fn field_init(&self) -> Option<&[StringKey]> {
        self.field_init.as_deref()
    }

    pub fn init(&self) -> Option<&WalrusFunction> {
        self.init.and_then(|name| self.methods.get(name))
    }

    pub fn get_method(&self, name: StringKey) -> Option<&WalrusFunction> {
        self.methods.get(name)
    }

    pub fn methods(&self) -> &NameMap<WalrusFunction> {
        &self.methods
    }
}

// ----------------------------------------------------------------------
// Shapes
// ----------------------------------------------------------------------

/// The most fields an instance has before it stops sharing shapes.
const MAX_SHAPE_FIELDS: usize = 64;
/// The most shapes a thread makes; instances that would need more keep
/// their field names themselves.
const MAX_SHAPES: usize = 1 << 16;

/// The layout of struct instances that gained the same fields in the same
/// order (a "hidden class"): the names of their fields, by slot.
///
/// Shapes form a tree from the empty shape: adding field `x` to an instance
/// moves it to the child of its shape for `x`, so instances built alike share
/// one shape, and a field access can remember the slot it found for a shape.
/// Shapes live as long as the thread (they are leaked), so a remembered
/// shape is never a different shape at the same address.
#[derive(Debug)]
#[repr(C)]
pub struct Shape {
    names: Vec<StringKey>,
    transitions: RefCell<Vec<(StringKey, &'static Shape)>>,
}

thread_local! {
    static EMPTY_SHAPE: &'static Shape = Shape::make(Vec::new());
    /// The shape of instances that keep their own field names. It has no
    /// names, so a remembered slot never matches it.
    static DICTIONARY_SHAPE: &'static Shape = Shape::make(Vec::new());
    static SHAPE_COUNT: Cell<usize> = const { Cell::new(0) };
}

impl Shape {
    fn make(names: Vec<StringKey>) -> &'static Shape {
        SHAPE_COUNT.with(|count| count.set(count.get() + 1));
        Box::leak(Box::new(Shape {
            names,
            transitions: RefCell::new(Vec::new()),
        }))
    }

    fn empty() -> &'static Shape {
        EMPTY_SHAPE.with(|shape| *shape)
    }

    fn dictionary() -> &'static Shape {
        DICTIONARY_SHAPE.with(|shape| *shape)
    }

    #[inline]
    fn slot(&self, name: StringKey) -> Option<usize> {
        self.names.iter().position(|&field| field == name)
    }

    /// This shape with field `name` added, or `None` if there would be too
    /// many fields or shapes.
    fn with_field(&'static self, name: StringKey) -> Option<&'static Shape> {
        let existing = self
            .transitions
            .borrow()
            .iter()
            .find(|(field, _)| *field == name)
            .map(|&(_, shape)| shape);
        if existing.is_some() {
            return existing;
        }
        if self.names.len() >= MAX_SHAPE_FIELDS || SHAPE_COUNT.with(Cell::get) >= MAX_SHAPES {
            return None;
        }
        let mut names = Vec::with_capacity(self.names.len() + 1);
        names.extend_from_slice(&self.names);
        names.push(name);
        let shape = Shape::make(names);
        self.transitions.borrow_mut().push((name, shape));
        Some(shape)
    }
}

/// An instance of a struct: its definition, its shape, and its field values
/// by slot.
#[derive(Debug, Clone)]
#[repr(C)]
pub struct StructInstance {
    struct_def: StructDefKey,
    shape: &'static Shape,
    values: Vec<Value>,
    /// The field names, for an instance in dictionary mode (see
    /// [`MAX_SHAPES`]); its shape is then the dictionary shape. Boxed so
    /// that an instance with a shape pays one word for it, not three.
    #[allow(clippy::box_collection)]
    names: Option<Box<Vec<StringKey>>>,
}

impl StructInstance {
    pub fn new(struct_def: StructDefKey) -> Self {
        Self {
            struct_def,
            shape: Shape::empty(),
            values: Vec::new(),
            names: None,
        }
    }

    /// An instance with room for `fields` fields before it reallocates.
    pub fn with_capacity(struct_def: StructDefKey, fields: usize) -> Self {
        Self {
            values: Vec::with_capacity(fields),
            ..Self::new(struct_def)
        }
    }

    /// The field values, by slot, for reuse once the instance is gone.
    pub fn into_values(self) -> Vec<Value> {
        self.values
    }

    pub fn struct_def(&self) -> StructDefKey {
        self.struct_def
    }

    /// The address of the instance's shape, which identifies it, or `None`
    /// for an instance that keeps its own field names.
    pub fn shape_address(&self) -> Option<usize> {
        match self.names {
            Some(_) => None,
            None => Some(std::ptr::from_ref(self.shape) as usize),
        }
    }

    fn names(&self) -> &[StringKey] {
        match &self.names {
            Some(names) => names,
            None => &self.shape.names,
        }
    }

    #[inline]
    fn slot(&self, name: StringKey) -> Option<usize> {
        match &self.names {
            Some(names) => names.iter().position(|&field| field == name),
            None => self.shape.slot(name),
        }
    }

    pub fn set_field(&mut self, name: StringKey, value: Value) {
        if let Some(slot) = self.slot(name) {
            self.values[slot] = value;
            return;
        }
        match &mut self.names {
            Some(names) => names.push(name),
            None => match self.shape.with_field(name) {
                Some(shape) => self.shape = shape,
                None => {
                    let mut names = self.shape.names.clone();
                    names.push(name);
                    self.names = Some(Box::new(names));
                    self.shape = Shape::dictionary();
                }
            },
        }
        self.values.push(value);
    }

    #[inline]
    pub fn get_field(&self, name: StringKey) -> Option<Value> {
        self.slot(name).map(|slot| self.values[slot])
    }

    pub fn field_count(&self) -> usize {
        self.values.len()
    }

    /// The fields in the order they were added.
    pub fn fields(&self) -> impl Iterator<Item = (StringKey, &Value)> {
        self.names().iter().copied().zip(&self.values)
    }
}

/// Where native code finds an instance's definition, shape and fields.
#[cfg(feature = "jit")]
pub mod layout {
    use super::{Shape, StructInstance};
    use std::mem::offset_of;

    /// The `StructDefKey` of an instance.
    pub const DEFINITION: i32 = offset_of!(StructInstance, struct_def) as i32;
    /// The `&Shape` of an instance.
    pub const SHAPE: i32 = offset_of!(StructInstance, shape) as i32;
    /// The `Vec<Value>` of an instance's field values, by slot.
    pub const VALUES: i32 = offset_of!(StructInstance, values) as i32;
    /// The `Vec<StringKey>` of a shape's field names, by slot.
    pub const SHAPE_NAMES: i32 = offset_of!(Shape, names) as i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::ArenaKey;

    fn name(index: u32) -> StringKey {
        StringKey::from_parts(index, 1)
    }

    #[test]
    fn instances_built_alike_share_a_shape() {
        let mut a = StructInstance::new(StructDefKey::default());
        let mut b = StructInstance::new(StructDefKey::default());
        for instance in [&mut a, &mut b] {
            instance.set_field(name(1), Value::Int(1));
            instance.set_field(name(2), Value::Int(2));
        }
        assert!(std::ptr::eq(a.shape, b.shape));
        b.set_field(name(1), Value::Int(5));
        assert!(std::ptr::eq(a.shape, b.shape));
        assert_eq!(b.get_field(name(1)), Some(Value::Int(5)));

        let mut c = StructInstance::new(StructDefKey::default());
        c.set_field(name(2), Value::Int(2));
        c.set_field(name(1), Value::Int(1));
        assert!(!std::ptr::eq(a.shape, c.shape));
        assert_eq!(c.get_field(name(1)), Some(Value::Int(1)));
    }

    #[test]
    fn many_fields_switch_to_dictionary_mode() {
        let mut instance = StructInstance::new(StructDefKey::default());
        for index in 0..(MAX_SHAPE_FIELDS as u32 + 5) {
            instance.set_field(name(index + 1), Value::Int(i64::from(index)));
        }
        assert!(std::ptr::eq(instance.shape, Shape::dictionary()));
        assert_eq!(instance.field_count(), MAX_SHAPE_FIELDS + 5);
        assert_eq!(instance.get_field(name(3)), Some(Value::Int(2)));
        assert_eq!(
            instance.get_field(name(MAX_SHAPE_FIELDS as u32 + 3)),
            Some(Value::Int(66))
        );
        let names: Vec<StringKey> = instance.fields().map(|(name, _)| name).collect();
        assert_eq!(names.len(), MAX_SHAPE_FIELDS + 5);
        assert_eq!(names[0], name(1));
    }
}
