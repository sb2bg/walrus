use crate::span::{Span, Spanned};
use crate::vm::opcode::Opcode;
use float_ord::FloatOrd;
use std::fmt::{Debug, Display, Formatter};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FStringPart {
    Literal(String),
    Expr(Box<Node>), // Store parsed expression node with proper span
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub kind: NodeKind,
    span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeKind {
    Program(Vec<Node>),
    Statements(Vec<Node>),
    UnscopedStatements(Vec<Node>),
    Int(i64),
    Float(FloatOrd<f64>),
    String(String),
    FString(Vec<FStringPart>),
    List(Vec<Node>),
    Tuple(Vec<Node>),
    Bool(bool),
    Dict(Vec<(Node, Node)>),
    BinOp(Box<Node>, Opcode, Box<Node>),
    UnaryOp(Opcode, Box<Node>),
    Ident(String),
    Assign(String, Box<Node>),
    Reassign(Spanned<String>, Box<Node>, Opcode),
    IndexAssign(Box<Node>, Box<Node>, Box<Node>),
    /// `object[index] op= value`: the object and index are evaluated once.
    IndexUpdate(Box<Node>, Box<Node>, Opcode, Box<Node>),
    /// `object.member op= value`: the object is evaluated once.
    MemberUpdate(Box<Node>, Spanned<String>, Opcode, Box<Node>),
    FunctionCall(Box<Node>, Vec<Node>),
    Index(Box<Node>, Box<Node>),
    AnonFunctionDefinition(Vec<String>, Box<Node>),
    AsyncAnonFunctionDefinition(Vec<String>, Box<Node>),
    FunctionDefinition(String, Vec<String>, Box<Node>),
    AsyncFunctionDefinition(String, Vec<String>, Box<Node>),
    /// A struct's name, its declared fields and its methods.
    StructDefinition(String, Vec<String>, Vec<Node>),
    StructFunctionDefinition(String, Vec<String>, Box<Node>),
    Return(Box<Node>),
    If(Box<Node>, Box<Node>, Option<Box<Node>>),
    Ternary(Box<Node>, Box<Node>, Box<Node>),
    /// `match subject { p1, p2 => { ... }, p3 => value, ... }`: the arms in
    /// order, each its patterns and its block or expression. `_` matches
    /// anything and `a..b` any value in the range; other patterns match
    /// values equal to them. The flag is whether the match is used as a
    /// value (an expression) rather than as a statement.
    Match(Box<Node>, Vec<(Vec<Node>, Box<Node>)>, bool),
    While(Box<Node>, Box<Node>),
    For(String, Box<Node>, Box<Node>),
    Block(Vec<Node>),
    ExpressionStatement(Box<Node>),
    PackageImport(String, Option<String>),
    ModuleImport(String, Option<String>),
    Print(Box<Node>),
    Println(Box<Node>),
    Throw(Box<Node>),
    Try(Box<Node>, String, Box<Node>),
    Range(Option<Box<Node>>, Box<Node>),
    Await(Box<Node>),
    MemberAccess(Box<Node>, String),
    Break,
    Continue,
    Void,
}

impl Node {
    pub fn new(kind: NodeKind, span: Span) -> Self {
        Self { kind, span }
    }

    pub fn kind(&self) -> &NodeKind {
        &self.kind
    }

    pub fn into_kind(self) -> NodeKind {
        self.kind
    }

    pub fn span(&self) -> &Span {
        &self.span
    }

    /// Call `visit` with each node directly inside this one, in source order.
    pub fn for_each_child<'a>(&'a self, mut visit: impl FnMut(&'a Node)) {
        match &self.kind {
            NodeKind::Program(nodes)
            | NodeKind::Statements(nodes)
            | NodeKind::UnscopedStatements(nodes)
            | NodeKind::List(nodes)
            | NodeKind::Tuple(nodes)
            | NodeKind::Block(nodes)
            | NodeKind::StructDefinition(_, _, nodes) => nodes.iter().for_each(visit),
            NodeKind::FString(parts) => {
                for part in parts {
                    if let FStringPart::Expr(node) = part {
                        visit(node);
                    }
                }
            }
            NodeKind::Dict(entries) => {
                for (key, value) in entries {
                    visit(key);
                    visit(value);
                }
            }
            NodeKind::BinOp(left, _, right)
            | NodeKind::Index(left, right)
            | NodeKind::While(left, right)
            | NodeKind::Try(left, _, right)
            | NodeKind::MemberUpdate(left, _, _, right) => {
                visit(left);
                visit(right);
            }
            NodeKind::UnaryOp(_, node)
            | NodeKind::Assign(_, node)
            | NodeKind::Reassign(_, node, _)
            | NodeKind::AnonFunctionDefinition(_, node)
            | NodeKind::AsyncAnonFunctionDefinition(_, node)
            | NodeKind::FunctionDefinition(_, _, node)
            | NodeKind::AsyncFunctionDefinition(_, _, node)
            | NodeKind::StructFunctionDefinition(_, _, node)
            | NodeKind::Return(node)
            | NodeKind::ExpressionStatement(node)
            | NodeKind::Print(node)
            | NodeKind::Println(node)
            | NodeKind::Throw(node)
            | NodeKind::Await(node)
            | NodeKind::MemberAccess(node, _) => visit(node),
            NodeKind::IndexAssign(object, index, value)
            | NodeKind::IndexUpdate(object, index, _, value) => {
                visit(object);
                visit(index);
                visit(value);
            }
            NodeKind::FunctionCall(callee, arguments) => {
                visit(callee);
                arguments.iter().for_each(visit);
            }
            NodeKind::If(condition, then, otherwise) => {
                visit(condition);
                visit(then);
                if let Some(otherwise) = otherwise {
                    visit(otherwise);
                }
            }
            NodeKind::Ternary(first, second, third) => {
                visit(first);
                visit(second);
                visit(third);
            }
            NodeKind::Match(subject, arms, _) => {
                visit(subject);
                for (patterns, body) in arms {
                    patterns.iter().for_each(&mut visit);
                    visit(body);
                }
            }
            NodeKind::For(_, iterable, body) => {
                visit(iterable);
                visit(body);
            }
            NodeKind::Range(start, end) => {
                if let Some(start) = start {
                    visit(start);
                }
                visit(end);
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
}

impl Display for NodeKind {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        match self {
            NodeKind::Program(_) => write!(f, "Program"),
            NodeKind::Statements(_) => write!(f, "Statements"),
            NodeKind::UnscopedStatements(_) => write!(f, "UnscopedStatements"),
            NodeKind::Int(_) => write!(f, "Int"),
            NodeKind::Float(_) => write!(f, "Float"),
            NodeKind::String(_) => write!(f, "String"),
            NodeKind::FString(_) => write!(f, "FString"),
            NodeKind::List(_) => write!(f, "List"),
            NodeKind::Tuple(_) => write!(f, "Tuple"),
            NodeKind::Bool(_) => write!(f, "Bool"),
            NodeKind::Dict(_) => write!(f, "Dict"),
            NodeKind::BinOp(_, _, _) => write!(f, "BinOp"),
            NodeKind::UnaryOp(_, _) => write!(f, "UnaryOp"),
            NodeKind::Ident(_) => write!(f, "Ident"),
            NodeKind::Assign(_, _) => write!(f, "Assign"),
            NodeKind::Reassign(_, _, _) => write!(f, "Reassign"),
            NodeKind::FunctionCall(_, _) => write!(f, "FunctionCall"),
            NodeKind::AnonFunctionDefinition(_, _) => write!(f, "AnonFunctionDefinition"),
            NodeKind::AsyncAnonFunctionDefinition(_, _) => {
                write!(f, "AsyncAnonFunctionDefinition")
            }
            NodeKind::FunctionDefinition(_, _, _) => write!(f, "FunctionDefinition"),
            NodeKind::AsyncFunctionDefinition(_, _, _) => write!(f, "AsyncFunctionDefinition"),
            NodeKind::StructDefinition(_, _, _) => write!(f, "StructDefinition"),
            NodeKind::StructFunctionDefinition(_, _, _) => write!(f, "StructFunctionDefinition"),
            NodeKind::Return(_) => write!(f, "Return"),
            NodeKind::If(_, _, _) => write!(f, "If"),
            NodeKind::Ternary(_, _, _) => write!(f, "Ternary"),
            NodeKind::Match(..) => write!(f, "Match"),
            NodeKind::While(_, _) => write!(f, "While"),
            NodeKind::For(_, _, _) => write!(f, "For"),
            NodeKind::Block(_) => write!(f, "Block"),
            NodeKind::ExpressionStatement(_) => write!(f, "ExpressionStatement"),
            NodeKind::PackageImport(_, _) => write!(f, "PackageImport"),
            NodeKind::ModuleImport(_, _) => write!(f, "ModuleImport"),
            NodeKind::Break => write!(f, "Break"),
            NodeKind::Continue => write!(f, "Continue"),
            NodeKind::Print(_) => write!(f, "Print"),
            NodeKind::Println(_) => write!(f, "Println"),
            NodeKind::Throw(_) => write!(f, "Throw"),
            NodeKind::Try(_, _, _) => write!(f, "Try"),
            NodeKind::Index(_, _) => write!(f, "Index"),
            NodeKind::IndexAssign(_, _, _) => write!(f, "IndexAssign"),
            NodeKind::IndexUpdate(_, _, _, _) => write!(f, "IndexUpdate"),
            NodeKind::MemberUpdate(_, _, _, _) => write!(f, "MemberUpdate"),
            NodeKind::Range(_, _) => write!(f, "Range"),
            NodeKind::Await(_) => write!(f, "Await"),
            NodeKind::MemberAccess(_, _) => write!(f, "MemberAccess"),
            NodeKind::Void => write!(f, "Void"),
        }
    }
}
