//! Where operators call struct methods, for the language server.
//!
//! A struct can define `+ - * / %` for itself (`fn + : self, other`), so
//! `a + b` may run a method instead of adding numbers. Walrus is dynamically
//! typed, so which `+` is which is only certain at run time; this module
//! infers enough types to tell an editor which operators call a method,
//! which may, and which are plain arithmetic.
//!
//! The inference is a small flow-insensitive analysis run to a fixpoint over
//! the whole file:
//!
//! - every variable has one type, the join of everything assigned to it in
//!   its function (or at the top level);
//! - a parameter's type joins the arguments of every call that reaches it:
//!   calls of global functions, constructors (`Vec(1, 2, 3)` sets the
//!   declared fields), and methods, whose struct is the receiver's or, for
//!   a receiver of unknown type, the one struct defining a method of that
//!   name;
//! - a field's type joins what constructors and `self.field = ...` store;
//! - a function's type is the join of what it returns.
//!
//! Types it cannot tell stay unknown, and an operator whose left operand
//! is unknown is reported as one that *may* call a method, when some struct
//! defines it.

use std::collections::HashMap;
use std::rc::Rc;

use crate::ast::{FStringPart, Node, NodeKind};
use crate::span::Span;
use crate::vm::opcode::Opcode;

/// What an operator in the source calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperatorTarget {
    /// The method of this struct: its left operand is one.
    Method {
        struct_name: String,
        definition: Span,
    },
    /// One of these structs' methods if its left operand (whose type is
    /// not known) is an instance of one, and arithmetic otherwise.
    Possible(Vec<(String, Span)>),
}

/// An operator (`+`, or `+=`) that calls, or may call, a struct's method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorUse {
    /// The operator itself in the source.
    pub span: Span,
    /// The operator's method name (`+` for both `+` and `+=`).
    pub symbol: String,
    pub target: OperatorTarget,
}

/// The operators of `program` (whose source is `source`) that call or may
/// call a struct's method.
pub fn operator_uses(program: &Node, source: &str) -> Vec<OperatorUse> {
    let mut inference = Inference::new(source);
    inference.collect(program, None, None);
    // Types only grow, through a lattice of small height, so this ends;
    // the bound only guards against a mistake.
    for _ in 0..64 {
        inference.changed = false;
        inference.infer(program, None);
        if !inference.changed {
            break;
        }
    }
    inference.recording = true;
    inference.infer(program, None);
    inference.uses
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ty {
    /// Nothing known yet (or `void`, which an operator rejects anyway).
    Bottom,
    Number,
    Str,
    Bool,
    Range,
    List(Box<Ty>),
    /// An instance of the named struct.
    Instance(Rc<str>),
    /// The named struct itself.
    Struct(Rc<str>),
    Function(usize),
    /// An imported module, by path.
    Module(Rc<str>),
    /// A value of a type no struct operator applies to (dicts, tuples, ...).
    Other,
    Unknown,
}

impl Ty {
    fn join(&self, other: &Ty) -> Ty {
        match (self, other) {
            (Ty::Bottom, other) | (other, Ty::Bottom) => other.clone(),
            (a, b) if a == b => a.clone(),
            (Ty::List(a), Ty::List(b)) => Ty::List(Box::new(a.join(b))).capped(),
            _ => Ty::Unknown,
        }
    }

    /// The type, with lists nested deeper than a few levels forgotten, so
    /// that `list.push(list)` cannot grow a type forever.
    fn capped(self) -> Ty {
        fn depth(ty: &Ty) -> usize {
            match ty {
                Ty::List(element) => 1 + depth(element),
                _ => 0,
            }
        }
        if depth(&self) > 4 { Ty::Unknown } else { self }
    }

    /// The type of the values a `for` loop over this takes.
    fn element(&self) -> Ty {
        match self {
            Ty::Range => Ty::Number,
            Ty::List(element) => (**element).clone(),
            Ty::Str => Ty::Str,
            _ => Ty::Unknown,
        }
    }
}

#[derive(Debug)]
struct Function {
    params: Vec<String>,
    /// Its parameters and variables.
    locals: HashMap<String, Ty>,
    returns: Ty,
    /// The function it is defined in, whose variables it can read.
    parent: Option<usize>,
}

#[derive(Debug, Default)]
struct StructInfo {
    /// Declared fields, set in order by the constructor's arguments.
    fields: Vec<String>,
    field_types: HashMap<String, Ty>,
    methods: HashMap<String, usize>,
    /// Where each operator method's operator is, in its `fn` header.
    operators: HashMap<String, Span>,
}

struct Inference<'s> {
    source: &'s str,
    functions: Vec<Function>,
    /// The function each function-defining node starts, by address.
    function_of_node: HashMap<*const Node, usize>,
    structs: HashMap<Rc<str>, StructInfo>,
    globals: HashMap<String, Ty>,
    changed: bool,
    recording: bool,
    uses: Vec<OperatorUse>,
}

impl<'s> Inference<'s> {
    fn new(source: &'s str) -> Self {
        Self {
            source,
            functions: Vec::new(),
            function_of_node: HashMap::new(),
            structs: HashMap::new(),
            globals: HashMap::new(),
            changed: false,
            recording: false,
            uses: Vec::new(),
        }
    }

    // ------------------------------------------------------------------
    // Declarations
    // ------------------------------------------------------------------

    /// Find the functions and structs, with `owner` the struct whose
    /// methods are being collected.
    fn collect(&mut self, node: &Node, parent: Option<usize>, owner: Option<&Rc<str>>) {
        match node.kind() {
            NodeKind::FunctionDefinition(name, params, body)
            | NodeKind::AsyncFunctionDefinition(name, params, body) => {
                let id = self.add_function(node, params, parent, None);
                if parent.is_none() {
                    self.globals.insert(name.clone(), Ty::Function(id));
                }
                self.collect(body, Some(id), None);
            }
            NodeKind::AnonFunctionDefinition(params, body)
            | NodeKind::AsyncAnonFunctionDefinition(params, body) => {
                let id = self.add_function(node, params, parent, None);
                self.collect(body, Some(id), None);
            }
            NodeKind::StructDefinition(name, fields, members) => {
                let name: Rc<str> = Rc::from(name.as_str());
                self.structs.entry(Rc::clone(&name)).or_default().fields = fields.clone();
                if parent.is_none() {
                    self.globals
                        .insert(name.to_string(), Ty::Struct(Rc::clone(&name)));
                }
                for member in members {
                    self.collect(member, parent, Some(&name));
                }
            }
            NodeKind::StructFunctionDefinition(method, params, body) => {
                let Some(owner) = owner else { return };
                let id = self.add_function(node, params, parent, Some(owner));
                let info = self.structs.entry(Rc::clone(owner)).or_default();
                info.methods.insert(method.clone(), id);
                if !method.starts_with(|c: char| c == '_' || c.is_alphanumeric()) {
                    let span = operator_in_header(self.source, *node.span(), method);
                    info.operators.insert(method.clone(), span);
                }
                // The fields are variables in `init` (see the compiler).
                if method == "init" {
                    let fields = info.fields.clone();
                    let locals = &mut self.functions[id].locals;
                    for field in fields {
                        locals.entry(field).or_insert(Ty::Bottom);
                    }
                }
                self.collect(body, Some(id), None);
            }
            _ => self.each_child(node, |this, child| this.collect(child, parent, owner)),
        }
    }

    fn add_function(
        &mut self,
        node: &Node,
        params: &[String],
        parent: Option<usize>,
        owner: Option<&Rc<str>>,
    ) -> usize {
        let id = self.functions.len();
        let mut locals: HashMap<String, Ty> = params
            .iter()
            .map(|param| (param.clone(), Ty::Bottom))
            .collect();
        if let (Some(owner), Some(first)) = (owner, params.first())
            && first == "self"
        {
            locals.insert(first.clone(), Ty::Instance(Rc::clone(owner)));
        }
        self.functions.push(Function {
            params: params.to_vec(),
            locals,
            returns: Ty::Bottom,
            parent,
        });
        self.function_of_node.insert(node as *const Node, id);
        id
    }

    /// Run `f` on each child node of `node` that `infer` would visit.
    fn each_child(&mut self, node: &Node, mut f: impl FnMut(&mut Self, &Node)) {
        match node.kind() {
            NodeKind::Program(nodes)
            | NodeKind::Statements(nodes)
            | NodeKind::UnscopedStatements(nodes)
            | NodeKind::Block(nodes)
            | NodeKind::List(nodes)
            | NodeKind::Tuple(nodes) => nodes.iter().for_each(|node| f(self, node)),
            NodeKind::Dict(pairs) => {
                for (key, value) in pairs {
                    f(self, key);
                    f(self, value);
                }
            }
            NodeKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(expr) = part {
                        f(self, expr);
                    }
                }
            }
            NodeKind::BinOp(a, _, b)
            | NodeKind::Index(a, b)
            | NodeKind::While(a, b)
            | NodeKind::For(_, a, b)
            | NodeKind::Try(a, _, b) => {
                f(self, a);
                f(self, b);
            }
            NodeKind::IndexAssign(a, b, c)
            | NodeKind::IndexUpdate(a, b, _, c)
            | NodeKind::Ternary(a, b, c) => {
                f(self, a);
                f(self, b);
                f(self, c);
            }
            NodeKind::If(condition, then, otherwise) => {
                f(self, condition);
                f(self, then);
                if let Some(otherwise) = otherwise {
                    f(self, otherwise);
                }
            }
            NodeKind::Match(subject, arms, _) => {
                f(self, subject);
                for (patterns, body) in arms {
                    for pattern in patterns {
                        if !is_wildcard(pattern) {
                            f(self, pattern);
                        }
                    }
                    f(self, body);
                }
            }
            NodeKind::Range(start, end) => {
                if let Some(start) = start {
                    f(self, start);
                }
                f(self, end);
            }
            NodeKind::FunctionCall(callee, args) => {
                f(self, callee);
                args.iter().for_each(|arg| f(self, arg));
            }
            NodeKind::UnaryOp(_, a)
            | NodeKind::Assign(_, a)
            | NodeKind::Reassign(_, a, _)
            | NodeKind::MemberAccess(a, _)
            | NodeKind::Return(a)
            | NodeKind::ExpressionStatement(a)
            | NodeKind::Print(a)
            | NodeKind::Println(a)
            | NodeKind::Throw(a)
            | NodeKind::Await(a) => f(self, a),
            NodeKind::MemberUpdate(a, _, _, b) => {
                f(self, a);
                f(self, b);
            }
            NodeKind::FunctionDefinition(_, _, body)
            | NodeKind::AsyncFunctionDefinition(_, _, body)
            | NodeKind::AnonFunctionDefinition(_, body)
            | NodeKind::AsyncAnonFunctionDefinition(_, body)
            | NodeKind::StructFunctionDefinition(_, _, body) => f(self, body),
            NodeKind::StructDefinition(_, _, members) => {
                members.iter().for_each(|member| f(self, member))
            }
            NodeKind::Int(_)
            | NodeKind::Float(_)
            | NodeKind::String(_)
            | NodeKind::Bool(_)
            | NodeKind::Ident(_)
            | NodeKind::PackageImport(_, _)
            | NodeKind::ModuleImport(_, _)
            | NodeKind::Break
            | NodeKind::Continue
            | NodeKind::Void => {}
        }
    }

    // ------------------------------------------------------------------
    // Variables
    // ------------------------------------------------------------------

    /// The type of variable `name` read in function `scope`.
    fn variable(&self, name: &str, scope: Option<usize>) -> Ty {
        let mut current = scope;
        while let Some(id) = current {
            let function = &self.functions[id];
            if let Some(ty) = function.locals.get(name) {
                return ty.clone();
            }
            current = function.parent;
        }
        self.globals.get(name).cloned().unwrap_or(Ty::Unknown)
    }

    /// Join `ty` into the variable `name` (a new one with `define`) in
    /// function `scope`.
    fn assign(&mut self, name: &str, ty: Ty, scope: Option<usize>, define: bool) {
        let mut current = scope;
        if !define {
            // The innermost function that has it, or the top level.
            while let Some(id) = current {
                if self.functions[id].locals.contains_key(name) {
                    break;
                }
                current = self.functions[id].parent;
            }
            if current.is_none() && !self.globals.contains_key(name) {
                current = scope;
            }
        }
        let slot = match current {
            Some(id) => self.functions[id]
                .locals
                .entry(name.to_string())
                .or_insert(Ty::Bottom),
            None => self.globals.entry(name.to_string()).or_insert(Ty::Bottom),
        };
        let joined = slot.join(&ty);
        if *slot != joined {
            *slot = joined;
            self.changed = true;
        }
    }

    fn join_into(slot: &mut Ty, ty: &Ty, changed: &mut bool) {
        let joined = slot.join(ty);
        if *slot != joined {
            *slot = joined;
            *changed = true;
        }
    }

    fn set_field(&mut self, owner: &Rc<str>, field: &str, ty: &Ty) {
        if let Some(info) = self.structs.get_mut(owner) {
            let slot = info
                .field_types
                .entry(field.to_string())
                .or_insert(Ty::Bottom);
            Self::join_into(slot, ty, &mut self.changed);
        }
    }

    /// Bind the arguments of a call to `function`'s parameters, starting at
    /// parameter `first`, and give its result.
    fn call(&mut self, function: usize, args: &[Ty], first: usize) -> Ty {
        for (param, arg) in self.functions[function]
            .params
            .clone()
            .iter()
            .skip(first)
            .zip(args)
        {
            let slot = self.functions[function]
                .locals
                .entry(param.clone())
                .or_insert(Ty::Bottom);
            Self::join_into(slot, arg, &mut self.changed);
        }
        self.functions[function].returns.clone()
    }

    fn method(&self, owner: &str, name: &str) -> Option<usize> {
        self.structs.get(owner)?.methods.get(name).copied()
    }

    /// The one struct defining a method `name`, if exactly one does.
    fn only_struct_with(&self, name: &str) -> Option<Rc<str>> {
        let mut owners = self
            .structs
            .iter()
            .filter(|(_, info)| info.methods.contains_key(name))
            .map(|(owner, _)| owner);
        match (owners.next(), owners.next()) {
            (Some(owner), None) => Some(Rc::clone(owner)),
            _ => None,
        }
    }

    // ------------------------------------------------------------------
    // Inference
    // ------------------------------------------------------------------

    /// The type of `node`, run in function `scope`, recording what it
    /// assigns and calls (statements are `Bottom`).
    fn infer(&mut self, node: &Node, scope: Option<usize>) -> Ty {
        match node.kind() {
            NodeKind::Int(_) | NodeKind::Float(_) => Ty::Number,
            NodeKind::String(_) | NodeKind::FString(_) => {
                self.each_child(node, |this, child| {
                    this.infer(child, scope);
                });
                Ty::Str
            }
            NodeKind::Bool(_) => Ty::Bool,
            NodeKind::Void => Ty::Bottom,
            NodeKind::List(items) => {
                let mut element = Ty::Bottom;
                for item in items {
                    element = element.join(&self.infer(item, scope));
                }
                Ty::List(Box::new(element)).capped()
            }
            NodeKind::Tuple(_) | NodeKind::Dict(_) => {
                self.each_child(node, |this, child| {
                    this.infer(child, scope);
                });
                Ty::Other
            }
            NodeKind::Range(_, _) => {
                self.each_child(node, |this, child| {
                    this.infer(child, scope);
                });
                Ty::Range
            }
            NodeKind::Ident(name) => self.variable(name, scope),
            NodeKind::BinOp(left, op, right) => {
                let a = self.infer(left, scope);
                let b = self.infer(right, scope);
                let gap = (left.span().1, right.span().0);
                self.binary(*op, &a, &b, gap)
            }
            NodeKind::UnaryOp(op, operand) => {
                let ty = self.infer(operand, scope);
                match (op, ty) {
                    (Opcode::Not, _) => Ty::Bool,
                    (Opcode::BitNot, _) => Ty::Number,
                    (_, ty @ (Ty::Number | Ty::Bottom)) => ty,
                    _ => Ty::Unknown,
                }
            }
            NodeKind::Ternary(then, condition, otherwise) => {
                self.infer(condition, scope);
                let a = self.infer(then, scope);
                a.join(&self.infer(otherwise, scope))
            }
            NodeKind::Index(object, index) => {
                let object = self.infer(object, scope);
                self.infer(index, scope);
                match object {
                    Ty::List(element) => *element,
                    Ty::Str => Ty::Str,
                    _ => Ty::Unknown,
                }
            }
            NodeKind::MemberAccess(object, member) => {
                let object = self.infer(object, scope);
                self.member(&object, member)
            }
            NodeKind::FunctionCall(callee, args) => self.function_call(callee, args, scope),
            NodeKind::Await(inner) => {
                self.infer(inner, scope);
                Ty::Unknown
            }

            // Functions run in their own scope.
            NodeKind::FunctionDefinition(_, _, body)
            | NodeKind::AsyncFunctionDefinition(_, _, body)
            | NodeKind::AnonFunctionDefinition(_, body)
            | NodeKind::AsyncAnonFunctionDefinition(_, body)
            | NodeKind::StructFunctionDefinition(_, _, body) => {
                let id = self.function_of_node.get(&(node as *const Node)).copied();
                if id.is_some() {
                    self.infer(body, id);
                }
                id.map_or(Ty::Unknown, Ty::Function)
            }

            // Statements.
            NodeKind::Assign(name, value) => {
                let ty = self.infer(value, scope);
                self.assign(name, ty, scope, true);
                Ty::Bottom
            }
            NodeKind::Reassign(name, value, op) => {
                let ty = self.infer(value, scope);
                let ty = if *op == Opcode::Equal {
                    ty
                } else {
                    let current = self.variable(name.value(), scope);
                    let gap = (name.span().1, value.span().0);
                    self.binary(*op, &current, &ty, gap)
                };
                self.assign(name.value(), ty, scope, false);
                Ty::Bottom
            }
            NodeKind::IndexAssign(object, index, value) => {
                let object = self.infer(object, scope);
                self.infer(index, scope);
                let value = self.infer(value, scope);
                if let (Ty::Instance(owner), NodeKind::String(field)) = (&object, index.kind()) {
                    self.set_field(owner, field, &value);
                }
                Ty::Bottom
            }
            NodeKind::MemberUpdate(object, member, op, value) => {
                let object = self.infer(object, scope);
                let value_ty = self.infer(value, scope);
                let current = self.member(&object, member.value());
                let gap = (member.span().1, value.span().0);
                let result = self.binary(*op, &current, &value_ty, gap);
                if let Ty::Instance(owner) = &object {
                    self.set_field(owner, member.value(), &result);
                }
                Ty::Bottom
            }
            NodeKind::IndexUpdate(object, index, op, value) => {
                let object = self.infer(object, scope);
                self.infer(index, scope);
                let value_ty = self.infer(value, scope);
                let current = object.element();
                let gap = (index.span().1, value.span().0);
                self.binary(*op, &current, &value_ty, gap);
                Ty::Bottom
            }
            NodeKind::For(variable, iterable, body) => {
                let element = self.infer(iterable, scope).element();
                self.assign(variable, element, scope, true);
                self.infer(body, scope);
                Ty::Bottom
            }
            NodeKind::Try(body, variable, handler) => {
                self.infer(body, scope);
                self.assign(variable, Ty::Unknown, scope, true);
                self.infer(handler, scope);
                Ty::Bottom
            }
            NodeKind::Return(value) => {
                let ty = self.infer(value, scope);
                if let Some(id) = scope {
                    let mut changed = false;
                    Self::join_into(&mut self.functions[id].returns, &ty, &mut changed);
                    self.changed |= changed;
                }
                Ty::Bottom
            }
            NodeKind::ModuleImport(path, alias) | NodeKind::PackageImport(path, alias) => {
                let binding = alias
                    .clone()
                    .unwrap_or_else(|| path.rsplit('/').next().unwrap_or(path).to_string());
                self.assign(&binding, Ty::Module(Rc::from(path.as_str())), scope, true);
                Ty::Bottom
            }
            _ => {
                self.each_child(node, |this, child| {
                    this.infer(child, scope);
                });
                Ty::Bottom
            }
        }
    }

    /// The type of `object.member`.
    fn member(&self, object: &Ty, member: &str) -> Ty {
        match object {
            Ty::Instance(owner) => {
                let Some(info) = self.structs.get(owner) else {
                    return Ty::Unknown;
                };
                match (info.field_types.get(member), info.methods.get(member)) {
                    (Some(ty), _) => ty.clone(),
                    (None, Some(&method)) => Ty::Function(method),
                    // Nothing has been stored in it yet, as far as the
                    // analysis has got.
                    (None, None) => Ty::Bottom,
                }
            }
            Ty::Struct(owner) => self.method(owner, member).map_or(Ty::Unknown, Ty::Function),
            Ty::Module(path) => module_result(path),
            Ty::Bottom => Ty::Bottom,
            _ => Ty::Unknown,
        }
    }

    fn function_call(&mut self, callee: &Node, args: &[Node], scope: Option<usize>) -> Ty {
        let args: Vec<Ty> = args.iter().map(|arg| self.infer(arg, scope)).collect();
        if let NodeKind::MemberAccess(object, name) = callee.kind() {
            let receiver = self.infer(object, scope);
            return self.method_call(&receiver, object, name, &args, scope);
        }
        match self.infer(callee, scope) {
            Ty::Function(function) => self.call(function, &args, 0),
            Ty::Struct(owner) => self.construct(&owner, &args),
            _ => Ty::Unknown,
        }
    }

    /// `S(args)`: the declared fields take the arguments in order, or `init`
    /// takes them.
    fn construct(&mut self, owner: &Rc<str>, args: &[Ty]) -> Ty {
        let fields = self
            .structs
            .get(owner)
            .map(|info| info.fields.clone())
            .unwrap_or_default();
        if fields.is_empty() {
            if let Some(init) = self.method(owner, "init") {
                self.call(init, args, 1);
            }
        } else {
            for (field, arg) in fields.iter().zip(args) {
                self.set_field(owner, field, arg);
            }
            // The fields are variables in `init` too.
            if let Some(init) = self.method(owner, "init") {
                let locals = &mut self.functions[init].locals;
                for (field, arg) in fields.iter().zip(args) {
                    let slot = locals.entry(field.clone()).or_insert(Ty::Bottom);
                    Self::join_into(slot, arg, &mut self.changed);
                }
            }
        }
        Ty::Instance(Rc::clone(owner))
    }

    fn method_call(
        &mut self,
        receiver: &Ty,
        receiver_node: &Node,
        name: &str,
        args: &[Ty],
        scope: Option<usize>,
    ) -> Ty {
        match receiver {
            Ty::Struct(owner) => match self.method(owner, name) {
                Some(method) => self.call(method, args, 0),
                None => Ty::Unknown,
            },
            Ty::Instance(owner) => match self.method(owner, name) {
                Some(method) => self.call(method, args, 1),
                None => Ty::Unknown,
            },
            Ty::Module(path) => module_result(path),
            Ty::List(_) if name == "push" => {
                if let (NodeKind::Ident(list), Some(item)) = (receiver_node.kind(), args.first()) {
                    let ty = Ty::List(Box::new(item.clone())).capped();
                    self.assign(list, ty, scope, false);
                }
                Ty::Bottom
            }
            Ty::List(_) | Ty::Str | Ty::Other => builtin_method(name).unwrap_or(Ty::Unknown),
            // A receiver of unknown type is probably an instance of the one
            // struct with such a method, or else a built-in value.
            Ty::Unknown | Ty::Bottom => match self.only_struct_with(name) {
                Some(owner) => {
                    let method = self.method(&owner, name).expect("found above");
                    self.call(method, args, 1)
                }
                None => builtin_method(name).unwrap_or(if *receiver == Ty::Bottom {
                    Ty::Bottom
                } else {
                    Ty::Unknown
                }),
            },
            _ => Ty::Unknown,
        }
    }

    /// The type of `a op b`, where the operator is in the source between
    /// the byte offsets `gap`, recording whether it calls a method.
    fn binary(&mut self, op: Opcode, a: &Ty, b: &Ty, gap: (usize, usize)) -> Ty {
        let symbol = match op {
            Opcode::Add => Some("+"),
            Opcode::Subtract => Some("-"),
            Opcode::Multiply => Some("*"),
            Opcode::Divide => Some("/"),
            Opcode::Modulo => Some("%"),
            _ => None,
        };
        if let Some(symbol) = symbol {
            if let Ty::Instance(owner) = a
                && let Some(method) = self.method(owner, symbol)
            {
                let result = self.call(method, std::slice::from_ref(b), 1);
                if self.recording {
                    let definition = self.structs[owner].operators[symbol];
                    self.record(
                        gap,
                        symbol,
                        OperatorTarget::Method {
                            struct_name: owner.to_string(),
                            definition,
                        },
                    );
                }
                return result;
            }
            if self.recording && matches!(a, Ty::Unknown | Ty::Bottom) {
                let mut candidates: Vec<(String, Span)> = self
                    .structs
                    .iter()
                    .filter_map(|(owner, info)| {
                        info.operators
                            .get(symbol)
                            .map(|&span| (owner.to_string(), span))
                    })
                    .collect();
                if !candidates.is_empty() {
                    candidates.sort_by_key(|(_, span)| span.0);
                    self.record(gap, symbol, OperatorTarget::Possible(candidates));
                }
            }
        }
        match (op, a) {
            (
                Opcode::Add
                | Opcode::Subtract
                | Opcode::Multiply
                | Opcode::Divide
                | Opcode::Modulo
                | Opcode::Power,
                Ty::Number,
            ) => Ty::Number,
            (Opcode::Add | Opcode::Multiply, Ty::Str) => Ty::Str,
            (Opcode::Add | Opcode::Multiply, Ty::List(_)) => a.clone(),
            (
                Opcode::Equal
                | Opcode::NotEqual
                | Opcode::Less
                | Opcode::LessEqual
                | Opcode::Greater
                | Opcode::GreaterEqual,
                _,
            ) => Ty::Bool,
            (Opcode::And | Opcode::Or, _) => a.join(b),
            // Integers only.
            (
                Opcode::BitAnd
                | Opcode::BitOr
                | Opcode::BitXor
                | Opcode::ShiftLeft
                | Opcode::ShiftRight,
                _,
            ) => Ty::Number,
            // Not known yet: perhaps on a later pass.
            (_, Ty::Bottom) => Ty::Bottom,
            _ => Ty::Unknown,
        }
    }

    fn record(&mut self, gap: (usize, usize), symbol: &str, target: OperatorTarget) {
        let Some(span) = operator_in_gap(self.source, gap, symbol) else {
            return;
        };
        if !self.uses.iter().any(|existing| existing.span == span) {
            self.uses.push(OperatorUse {
                span,
                symbol: symbol.to_string(),
                target,
            });
        }
    }
}

/// What calling a function of the module at `path` gives.
fn module_result(path: &str) -> Ty {
    match path {
        "std/math" | "std/time" => Ty::Number,
        _ => Ty::Unknown,
    }
}

/// What the built-in method `name` of lists, strings and dicts gives, for
/// the names that tell.
fn builtin_method(name: &str) -> Option<Ty> {
    Some(match name {
        "to_int" | "to_float" | "len" | "find" | "count" | "index_of" => Ty::Number,
        "join" | "upper" | "lower" | "trim" | "replace" | "repeat" => Ty::Str,
        "split" | "lines" | "chars" => Ty::List(Box::new(Ty::Str)),
        "contains" | "starts_with" | "ends_with" | "is_empty" => Ty::Bool,
        _ => return None,
    })
}

/// The span of the operator `symbol` (or `symbol=`) between the byte
/// offsets `gap`, skipping comments.
fn operator_in_gap(source: &str, gap: (usize, usize), symbol: &str) -> Option<Span> {
    let (start, end) = (gap.0.min(source.len()), gap.1.min(source.len()));
    let bytes = source.as_bytes();
    let mut i = start;
    while i < end {
        if source[i..end].starts_with("//") {
            i += source[i..end]
                .find('\n')
                .map_or(end - i, |newline| newline + 1);
            continue;
        }
        if source[i..end].starts_with("/*") {
            i += source[i..end].find("*/").map_or(end - i, |close| close + 2);
            continue;
        }
        if source[i..end].starts_with(symbol) {
            let len = if bytes.get(i + symbol.len()) == Some(&b'=') {
                symbol.len() + 1
            } else {
                symbol.len()
            };
            return Some(Span::unknown(i, i + len));
        }
        i += 1;
    }
    None
}

/// The span of the operator in the header `fn + : self, other` of the
/// method definition at `span`.
fn operator_in_header(source: &str, span: Span, symbol: &str) -> Span {
    let start = span.0.min(source.len());
    let end = span.1.min(source.len());
    let after_fn = source[start..end]
        .find("fn")
        .map_or(start, |at| start + at + 2);
    operator_in_gap(source, (after_fn, end), symbol)
        .map(|found| Span::unknown(found.0, found.0 + symbol.len()))
        .unwrap_or(span)
}

/// Whether a `match` pattern is `_`, which matches anything.
pub(crate) fn is_wildcard(pattern: &Node) -> bool {
    matches!(pattern.kind(), NodeKind::Ident(name) if name == "_")
}
