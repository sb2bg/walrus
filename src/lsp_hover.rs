//! What the language server shows on hover, shared with other hosts (the
//! playground): keyword documentation, a definition's signature and kind,
//! and what an operator that may call a struct's method does.

use crate::lsp_support::{Analysis, Definition, OperatorTarget, OperatorUse, SymbolKind};
use crate::span::Span;

/// Walrus's keywords.
pub const KEYWORDS: &[&str] = &[
    "let", "fn", "struct", "return", "if", "else", "match", "while", "for", "in", "break",
    "continue", "import", "as", "true", "false", "void", "try", "catch", "throw", "async", "await",
    "and", "or", "not", "print", "println",
];

/// What to show when hovering at byte `offset` of `text`, as Markdown, and
/// the span it describes.
pub fn hover(text: &str, analysis: &Analysis, offset: usize) -> Option<(String, Span)> {
    if let Some(operator) = analysis.operator_at_offset(offset) {
        return Some((
            operator_hover_markdown(text, analysis, operator),
            operator.span,
        ));
    }
    if let Some((identifier, span)) = identifier_at_offset(text, offset)
        && let Some(docs) = keyword_docs(&identifier)
    {
        return Some((format!("```walrus\n{identifier}\n```\n\n{docs}"), span));
    }
    let definition = definition_at_offset(analysis, offset)?;
    // The name under the cursor: a use of the definition, or the definition.
    let span = analysis
        .reference_at_offset(offset)
        .map_or(definition.span, |reference| reference.span);
    Some((hover_markdown_for_definition(definition), span))
}

/// What hovering over an operator that calls (or may call) a struct's
/// operator method shows.
pub fn operator_hover_markdown(text: &str, analysis: &Analysis, operator: &OperatorUse) -> String {
    let symbol = &operator.symbol;
    let line = |span: Span| text[..span.0.min(text.len())].matches('\n').count() + 1;
    match &operator.target {
        OperatorTarget::Method {
            struct_name,
            definition,
        } => {
            // The method's own header, as its definition shows it.
            let header = analysis
                .definitions
                .iter()
                .find(|method| {
                    method.name == *symbol
                        && method.span.0 <= definition.0
                        && definition.0 < method.span.1
                })
                .and_then(|method| method.detail.clone())
                .unwrap_or_else(|| format!("fn {symbol} : self, other"));
            format!(
                "```walrus\n{header}\n```\n\n**Calls `{struct_name}`'s `{symbol}` method** \
                 (line {}): its left operand is a `{struct_name}`.",
                line(*definition)
            )
        }
        OperatorTarget::Possible(candidates) => {
            let structs = candidates
                .iter()
                .map(|(name, span)| format!("`{name}` (line {})", line(*span)))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "**May call a struct's `{symbol}` method.** The type of its left operand is not \
                 known here; if it is an instance of a struct that defines `{symbol}` \
                 ({structs}), `{symbol}` calls that method."
            )
        }
    }
}

pub fn definition_at_offset(analysis: &Analysis, offset: usize) -> Option<&Definition> {
    if let Some(definition) = analysis.definition_at_offset(offset) {
        return Some(definition);
    }

    analysis
        .reference_at_offset(offset)
        .and_then(|reference| reference.resolved_definition)
        .and_then(|definition_id| analysis.definition_by_id(definition_id))
}

pub fn hover_markdown_for_definition(definition: &Definition) -> String {
    let mut sections = Vec::new();
    sections.push(format!(
        "```walrus\n{}\n```",
        definition_signature(definition)
    ));

    if let Some(documentation) = &definition.documentation {
        sections.push(documentation.clone());
    }

    sections.push(format!("Kind: `{}`", symbol_kind_label(definition.kind)));
    sections.join("\n\n")
}

pub fn definition_signature(definition: &Definition) -> String {
    if let Some(detail) = &definition.detail {
        return detail.clone();
    }

    match definition.kind {
        SymbolKind::Function | SymbolKind::Method => {
            if definition.parameters.is_empty() {
                format!("fn {}", definition.name)
            } else {
                format!(
                    "fn {} : {}",
                    definition.name,
                    definition.parameters.join(", ")
                )
            }
        }
        SymbolKind::Struct => format!("struct {}", definition.name),
        SymbolKind::Variable => format!("let {}", definition.name),
        SymbolKind::Parameter => format!("parameter {}", definition.name),
        SymbolKind::Module => definition.name.clone(),
    }
}

pub fn keyword_docs(keyword: &str) -> Option<&'static str> {
    match keyword {
        "let" => Some("Declares a variable in the current scope."),
        "fn" => Some("Declares a function."),
        "async" => Some("Declares an asynchronous function that returns a task when called."),
        "await" => Some("Waits for a task to complete and yields its result."),
        "struct" => Some("Declares a struct type."),
        "return" => Some("Returns a value from a function, or `void` with a bare `return;`."),
        "if" => Some("Conditional branch."),
        "else" => Some("Fallback branch for an `if` block."),
        "match" => Some(
            "Runs the first arm whose pattern matches a value: `1, 2 => { ... }`, a range `0..10 => value,`, or `_ => value,` for anything else. As an expression, gives the matching arm's value, or `void`.",
        ),
        "while" => Some("Loops while a condition is true."),
        "for" => Some("Iterates over a range or iterable."),
        "in" => Some("Used by `for` loops to denote the source iterable."),
        "break" => Some("Exits the nearest loop."),
        "continue" => Some("Skips to the next loop iteration."),
        "import" => Some("Imports a module or package."),
        "as" => Some("Renames an imported module binding."),
        "try" => Some("Starts an exception handling block."),
        "catch" => Some("Handles a thrown value from `try`."),
        "throw" => Some("Raises an exception value."),
        "and" => Some("Logical AND operator."),
        "or" => Some("Logical OR operator."),
        "not" => Some("Logical NOT operator."),
        "true" => Some("Boolean true literal."),
        "false" => Some("Boolean false literal."),
        "void" => Some("Void literal value."),
        "print" => Some("Prints a value without a newline."),
        "println" => Some("Prints a value with a newline."),
        _ => None,
    }
}

pub fn symbol_kind_label(kind: SymbolKind) -> &'static str {
    match kind {
        SymbolKind::Function => "function",
        SymbolKind::Method => "method",
        SymbolKind::Struct => "struct",
        SymbolKind::Variable => "variable",
        SymbolKind::Parameter => "parameter",
        SymbolKind::Module => "module",
    }
}

pub fn identifier_at_offset(text: &str, offset: usize) -> Option<(String, Span)> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }

    let mut index = offset.min(bytes.len().saturating_sub(1));
    if !is_ident_char(bytes[index]) {
        if index == 0 || !is_ident_char(bytes[index - 1]) {
            return None;
        }
        index -= 1;
    }

    let mut start = index;
    while start > 0 && is_ident_char(bytes[start - 1]) {
        start -= 1;
    }

    let mut end = index + 1;
    while end < bytes.len() && is_ident_char(bytes[end]) {
        end += 1;
    }

    if !is_ident_start(bytes[start]) {
        return None;
    }

    Some((
        String::from_utf8_lossy(&bytes[start..end]).to_string(),
        Span::unknown(start, end),
    ))
}

fn is_ident_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}
