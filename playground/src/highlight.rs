//! Highlighting for the playground's editor, from the language server's
//! analysis of the program.
//!
//! A lexical pass finds comments, strings, numbers, keywords and operators.
//! Every name is then coloured by what the analysis (`lsp_support`, which
//! the language server's hover, go-to-definition and rename use) resolves it
//! to: a function, struct, method, parameter, variable or module, as a
//! declaration or a use. Operators that call a struct's operator method are
//! marked as the language server marks them. Expressions inside f-strings
//! are highlighted as code.

use std::collections::HashMap;

use walrus::lsp_hover::KEYWORDS;
use walrus::lsp_support::{Analysis, OperatorTarget, SymbolKind};

/// A highlighted range of the source, in bytes, and its CSS class.
pub struct Token {
    pub start: usize,
    pub end: usize,
    pub class: &'static str,
}

pub fn highlight(source: &str, analysis: &Analysis) -> Vec<Token> {
    let mut lexer = Lexer {
        source,
        bytes: source.as_bytes(),
        tokens: Vec::new(),
    };
    lexer.code(0, source.len());

    let definitions: HashMap<usize, _> = analysis
        .definitions
        .iter()
        .map(|definition| (definition.span.0, definition))
        .collect();
    let references: HashMap<usize, _> = analysis
        .references
        .iter()
        .map(|reference| (reference.span.0, reference))
        .collect();
    let operators: HashMap<usize, _> = analysis
        .operators
        .iter()
        .map(|operator| (operator.span.0, operator))
        .collect();

    let mut tokens = lexer.tokens;
    // The lexer's classes, before this pass replaces them.
    let lexical: Vec<&'static str> = tokens.iter().map(|token| token.class).collect();
    // Between `struct Name :` and `{` come the declared fields.
    let mut in_fields = false;
    for index in 0..tokens.len() {
        let token = &tokens[index];
        let text = &source[token.start..token.end];
        if index >= 2 && text == ":" && lexical[index - 2] == "keyword" {
            in_fields = &source[tokens[index - 2].start..tokens[index - 2].end] == "struct";
        } else if text == "{" {
            in_fields = false;
        }
        let class = match token.class {
            "name" => {
                let after_dot = index > 0 && lexical[index - 1] == "dot";
                let called = source[token.end..].trim_start().starts_with('(');
                if in_fields {
                    "property declaration"
                } else if after_dot {
                    if called { "method" } else { "property" }
                } else if let Some(definition) = definitions.get(&token.start) {
                    declaration_class(definition.kind)
                } else if let Some(definition) = references
                    .get(&token.start)
                    .and_then(|reference| reference.resolved_definition)
                    .and_then(|id| analysis.definition_by_id(id))
                {
                    use_class(definition.kind)
                } else if called {
                    "function"
                } else {
                    "variable"
                }
            }
            "operator" => match operators.get(&token.start).map(|operator| &operator.target) {
                Some(OperatorTarget::Method { .. }) => "operator overloaded",
                Some(OperatorTarget::Possible(_)) => "operator maybe-overloaded",
                None => "operator",
            },
            "dot" => "punctuation",
            class => class,
        };
        tokens[index].class = class;
    }
    tokens
}

fn declaration_class(kind: SymbolKind) -> &'static str {
    match kind {
        SymbolKind::Function => "function declaration",
        SymbolKind::Method => "method declaration",
        SymbolKind::Struct => "struct declaration",
        SymbolKind::Variable => "variable declaration",
        SymbolKind::Parameter => "parameter declaration",
        SymbolKind::Module => "module declaration",
    }
}

fn use_class(kind: SymbolKind) -> &'static str {
    match kind {
        SymbolKind::Function => "function",
        SymbolKind::Method => "method",
        SymbolKind::Struct => "struct",
        SymbolKind::Variable => "variable",
        SymbolKind::Parameter => "parameter",
        SymbolKind::Module => "module",
    }
}

struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    tokens: Vec<Token>,
}

impl Lexer<'_> {
    fn push(&mut self, start: usize, end: usize, class: &'static str) {
        if start < end {
            self.tokens.push(Token { start, end, class });
        }
    }

    /// Code from `start` to `end`.
    fn code(&mut self, start: usize, end: usize) {
        let bytes = self.bytes;
        let mut i = start;
        while i < end {
            let byte = bytes[i];
            let rest = &bytes[i..end];
            if byte.is_ascii_whitespace() {
                i += 1;
            } else if rest.starts_with(b"//") {
                let stop = memchr(b'\n', &bytes[i..end]).map_or(end, |n| i + n);
                self.push(i, stop, "comment");
                i = stop;
            } else if rest.starts_with(b"/*") {
                let stop = find(&bytes[i + 2..end], b"*/").map_or(end, |n| i + 2 + n + 2);
                self.push(i, stop, "comment");
                i = stop;
            } else if rest.starts_with(b"f\"") {
                i = self.fstring(i, end);
            } else if rest.starts_with(b"r#\"") {
                let stop = find(&bytes[i + 3..end], b"\"#").map_or(end, |n| i + 3 + n + 2);
                self.push(i, stop, "string");
                i = stop;
            } else if rest.starts_with(b"r\"") {
                let stop = memchr(b'"', &bytes[i + 2..end]).map_or(end, |n| i + 2 + n + 1);
                self.push(i, stop, "string");
                i = stop;
            } else if byte == b'"' {
                let stop = self.string_end(i + 1, end);
                self.push(i, stop, "string");
                i = stop;
            } else if byte.is_ascii_digit() {
                let mut stop = i + 1;
                if byte == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'o' | b'b')) {
                    stop = i + 2;
                    while stop < end && bytes[stop].is_ascii_hexdigit() {
                        stop += 1;
                    }
                } else {
                    while stop < end && bytes[stop].is_ascii_digit() {
                        stop += 1;
                    }
                    // A fraction, but not a range's `..`.
                    if stop + 1 < end && bytes[stop] == b'.' && bytes[stop + 1].is_ascii_digit() {
                        stop += 1;
                        while stop < end && bytes[stop].is_ascii_digit() {
                            stop += 1;
                        }
                    }
                }
                self.push(i, stop, "number");
                i = stop;
            } else if byte.is_ascii_alphabetic() || byte == b'_' {
                let mut stop = i + 1;
                while stop < end && (bytes[stop].is_ascii_alphanumeric() || bytes[stop] == b'_') {
                    stop += 1;
                }
                let word = &self.source[i..stop];
                let class = match word {
                    "true" | "false" | "void" => "constant",
                    "self" => "self",
                    _ if KEYWORDS.contains(&word) => "keyword",
                    _ => "name",
                };
                self.push(i, stop, class);
                i = stop;
            } else if rest.starts_with(b"..") {
                self.push(i, i + 2, "operator");
                i += 2;
            } else if byte == b'.' {
                self.push(i, i + 1, "dot");
                i += 1;
            } else if b"(){}[],;:".contains(&byte) {
                self.push(i, i + 1, "punctuation");
                i += 1;
            } else {
                // An operator: the longest run of operator characters, so
                // `==`, `**=` and `=>` are one token.
                let mut stop = i + 1;
                while stop < end && b"+-*/%=<>!&|^~".contains(&bytes[stop]) {
                    stop += 1;
                }
                // Not `//` or `/*`, which start comments.
                if let Some(n) = find(&bytes[i..stop], b"//").or(find(&bytes[i..stop], b"/*"))
                    && n > 0
                {
                    stop = i + n;
                }
                // Keep a char's bytes together.
                while !self.source.is_char_boundary(stop) {
                    stop += 1;
                }
                self.push(i, stop, "operator");
                i = stop;
            }
        }
    }

    /// Where a `"`-string whose contents start at `start` ends, after its
    /// closing quote.
    fn string_end(&self, start: usize, end: usize) -> usize {
        let mut i = start;
        while i < end {
            match self.bytes[i] {
                b'\\' => i += 2,
                b'"' => return i + 1,
                b'\n' => return i,
                _ => i += 1,
            }
        }
        end
    }

    /// An f-string starting at `start` (its `f`): string pieces, and the
    /// code in each `{...}`. Returns where it ends.
    fn fstring(&mut self, start: usize, end: usize) -> usize {
        let bytes = self.bytes;
        let mut piece = start;
        let mut i = start + 2;
        while i < end {
            match bytes[i] {
                b'\\' => i += 2,
                b'"' | b'\n' => {
                    let stop = if bytes[i] == b'"' { i + 1 } else { i };
                    self.push(piece, stop, "string");
                    return stop;
                }
                b'{' => {
                    self.push(piece, i + 1, "string");
                    // The matching `}`, past nested braces and strings.
                    let mut depth = 1;
                    let mut j = i + 1;
                    while j < end && depth > 0 {
                        match bytes[j] {
                            b'{' => depth += 1,
                            b'}' => depth -= 1,
                            b'"' => j = self.string_end(j + 1, end) - 1,
                            b'\n' => break,
                            _ => {}
                        }
                        j += 1;
                    }
                    let close = if depth == 0 { j - 1 } else { j };
                    self.code(i + 1, close);
                    piece = close;
                    i = close + usize::from(depth == 0);
                    if depth == 0 {
                        self.push(close, close + 1, "string");
                        piece = close + 1;
                    }
                }
                _ => i += 1,
            }
        }
        self.push(piece, end, "string");
        end
    }
}

fn memchr(needle: u8, haystack: &[u8]) -> Option<usize> {
    haystack.iter().position(|&byte| byte == needle)
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}
