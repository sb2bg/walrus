//! `walrus fmt`: a source formatter.
//!
//! It changes only whitespace outside strings and comments, so it cannot
//! change what a program means:
//!
//! - lines are indented four spaces per open bracket, with a continued
//!   expression (a line after one ending in an operator, or one starting
//!   with `.`) indented one more level;
//! - spaces inside `(` `[` `)` `]` and before `,` `;` are removed, one space
//!   follows `,` and `;`, and other runs of spaces become one (the spaces
//!   before a trailing `//` comment are kept, so aligned comments stay
//!   aligned);
//! - trailing whitespace goes, runs of blank lines become one, and the file
//!   ends with exactly one newline.
//!
//! Lines that start inside a string are left exactly as they are, and lines
//! inside a block comment keep their indentation.

use crate::WalrusResult;
use crate::error::{WalrusError, parser_err_mapper, preprocess_fstrings_for_lexer};
use crate::grammar::ProgramParser;
use crate::source_ref::SourceRef;

/// Format `source` (named `filename` in errors) after checking that it
/// parses, and check that the result parses to the same syntax tree.
pub fn format_checked(source: &str, filename: &str) -> WalrusResult<String> {
    let parser = ProgramParser::new();
    let before = syntax_tree(&parser, source, filename)?;
    let formatted = format_source(source);
    let after = syntax_tree(&parser, &formatted, filename).ok();
    if after.as_ref() != Some(&before) {
        return Err(Box::new(WalrusError::GenericError {
            message: format!(
                "{filename}: formatting would change the program, so it was left alone (please report this)"
            ),
        }));
    }
    Ok(formatted)
}

/// The parsed program, printed without source positions.
fn syntax_tree(parser: &ProgramParser, source: &str, filename: &str) -> WalrusResult<String> {
    let source_ref = SourceRef::new(source, filename);
    let ast = parser
        .parse(source_ref.file_id(), &preprocess_fstrings_for_lexer(source))
        .map_err(|err| Box::new(parser_err_mapper(err, &source_ref)))?;
    let tree = format!("{ast:?}");
    let spans = regex::Regex::new(r"Span\(\d+, \d+, FileId\(\d+\)\)").expect("valid pattern");
    Ok(spans.replace_all(&tree, "Span").into_owned())
}

/// What a character of the source is part of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Code,
    /// A string or f-string literal, quotes included.
    Str,
    /// A `//` comment, up to the end of its line.
    LineComment,
    /// A `/* */` comment.
    BlockComment,
}

/// Classify every character of `source`, following the lexer's rules
/// (including strings inside f-string interpolations).
fn classify(chars: &[char]) -> Vec<Class> {
    let mut classes = vec![Class::Code; chars.len()];
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        let next = chars.get(i + 1).copied();
        let end = if ch == '/' && next == Some('/') {
            let end = chars[i..]
                .iter()
                .position(|&c| c == '\n')
                .map_or(chars.len(), |offset| i + offset);
            classes[i..end].fill(Class::LineComment);
            i = end;
            continue;
        } else if ch == '/' && next == Some('*') {
            let end = block_comment_end(chars, i + 2);
            classes[i..end].fill(Class::BlockComment);
            i = end;
            continue;
        } else if ch == '"' {
            string_end(chars, i + 1)
        } else if ch == 'f' && next == Some('"') && (i == 0 || !is_ident_char(chars[i - 1])) {
            fstring_end(chars, i + 2)
        } else if let Some(end) = raw_string_end(chars, i) {
            end
        } else {
            i += 1;
            continue;
        };
        classes[i..end].fill(Class::Str);
        i = end;
    }
    classes
}

fn is_ident_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// The index just past the `*/` closing a block comment whose body starts
/// at `i` (or the end of the source).
fn block_comment_end(chars: &[char], mut i: usize) -> usize {
    while i + 1 < chars.len() {
        if chars[i] == '*' && chars[i + 1] == '/' {
            return i + 2;
        }
        i += 1;
    }
    chars.len()
}

/// If a raw string (`r"..."` or `r#"..."#`) starts at `i`, the index just
/// past its end.
fn raw_string_end(chars: &[char], i: usize) -> Option<usize> {
    if chars[i] != 'r' || (i > 0 && is_ident_char(chars[i - 1])) {
        return None;
    }
    let hashed = chars.get(i + 1) == Some(&'#');
    let body = i + if hashed { 3 } else { 2 };
    if chars.get(body - 1) != Some(&'"') {
        return None;
    }
    let mut j = body;
    while j < chars.len() {
        if chars[j] == '"' && (!hashed || chars.get(j + 1) == Some(&'#')) {
            return Some(j + if hashed { 2 } else { 1 });
        }
        j += 1;
    }
    Some(chars.len())
}

/// The index just past the quote closing a string whose body starts at `i`.
fn string_end(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() {
        match chars[i] {
            '\\' => i += 2,
            '"' => return i + 1,
            _ => i += 1,
        }
    }
    chars.len()
}

/// The index just past the quote closing an f-string whose body starts at
/// `i`. Inside `{ }` a `"` starts a nested string if a closing quote follows
/// (`\"` starts one that ends at the next `"`); otherwise it ends the
/// f-string, as in the lexer's preprocessing.
fn fstring_end(chars: &[char], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if depth == 0 {
            match ch {
                '\\' => i += 2,
                '"' => return i + 1,
                '{' => {
                    depth = 1;
                    i += 1;
                }
                _ => i += 1,
            }
            continue;
        }
        match ch {
            '"' => {
                // `\"` opens a string that ends at the next quote; `"` one
                // that ends at the next unescaped quote.
                let close = if chars[i - 1] == '\\' {
                    chars[i + 1..]
                        .iter()
                        .position(|&c| c == '"')
                        .map(|offset| i + 1 + offset)
                } else {
                    let end = string_end(chars, i + 1);
                    (chars.get(end - 1) == Some(&'"') && end > i + 1).then(|| end - 1)
                };
                match close {
                    Some(close) => i = close + 1,
                    None => return i + 1,
                }
            }
            '{' => {
                depth += 1;
                i += 1;
            }
            '}' => {
                depth -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    chars.len()
}

const INDENT: &str = "    ";

/// Binary operators: a line ending in one continues on the next.
const CONTINUING_SYMBOLS: &[char] = &['+', '-', '*', '/', '%', '=', '<', '>', '|', '&', '^'];
const CONTINUING_WORDS: &[&str] = &["and", "or", "not", "in"];

/// Format Walrus source. Only whitespace outside strings and comments
/// changes.
pub fn format_source(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let classes = classify(&chars);

    // Each open bracket remembers the indent of the line that opened it.
    let mut open: Vec<usize> = Vec::new();
    let mut out = String::with_capacity(source.len() + source.len() / 8);
    let mut blank_run = 0usize;
    let mut previous_continues = false;
    // Whether the statement being continued opens a block (`if`, `while`,
    // ...): its body is indented from the statement, not the continuation.
    let mut block_statement = false;
    let mut start = 0;

    while start <= chars.len() {
        let end = chars[start..]
            .iter()
            .position(|&c| c == '\n')
            .map_or(chars.len(), |offset| start + offset);
        let line = &chars[start..end];
        let line_classes = &classes[start..end];
        let first_class = line_classes.first().copied();
        let starts_inside = start > 0
            && first_class.is_some_and(|class| {
                matches!(class, Class::Str | Class::BlockComment) && classes[start - 1] == class
            });

        let formatted = if starts_inside && first_class == Some(Class::Str) {
            // Changing anything here would change the string.
            line.iter().collect::<String>()
        } else if starts_inside {
            line.iter().collect::<String>().trim_end().to_string()
        } else {
            let body = format_line(line, line_classes);
            if body.is_empty() {
                String::new()
            } else {
                let leading_closer = matches!(body.chars().next(), Some(')' | ']' | '}'))
                    && line_classes[first_code(line)] == Class::Code;
                let mut level = if leading_closer {
                    open.last().copied().unwrap_or(0)
                } else {
                    open.last().map_or(0, |level| level + 1)
                };
                let continues_here = previous_continues
                    || (line_classes[first_code(line)] == Class::Code
                        && starts_with_operator(&body));
                let mut bracket_level = level;
                if continues_here && !leading_closer {
                    level += 1;
                    if !block_statement {
                        bracket_level = level;
                    }
                } else {
                    block_statement = starts_block(&body);
                }
                let mut text = INDENT.repeat(level);
                text.push_str(&body);
                // Brackets opened on this line indent the lines after it.
                track_brackets(line, line_classes, bracket_level, &mut open);
                text
            }
        };
        if starts_inside {
            let level = open.last().map_or(0, |level| level + 1);
            track_brackets(line, line_classes, level, &mut open);
        }

        if formatted.trim().is_empty() && !starts_inside {
            blank_run += 1;
        } else {
            if blank_run > 0 && !out.is_empty() {
                out.push('\n');
            }
            blank_run = 0;
            out.push_str(&formatted);
            out.push('\n');
            if let Some(continues) = line_continues(line, line_classes) {
                previous_continues = continues;
            }
        }
        start = end + 1;
    }

    out
}

fn first_code(line: &[char]) -> usize {
    line.iter().position(|c| !c.is_whitespace()).unwrap_or(0)
}

/// Whether a line starts with `.` (a method chain) or a binary operator
/// (`-` aside, which may be a sign), so it continues the line before.
fn starts_with_operator(body: &str) -> bool {
    // `..` starts a range, such as a `match` pattern, not a method call.
    let method = body.starts_with('.') && !body.starts_with("..");
    if method || body.starts_with(|c| CONTINUING_SYMBOLS.contains(&c) && c != '-') {
        return true;
    }
    ["and", "or"].iter().any(|word| {
        body.strip_prefix(word)
            .is_some_and(|rest| !rest.starts_with(is_ident_char))
    })
}

/// Whether a statement starting with this line opens a block after its
/// header.
fn starts_block(body: &str) -> bool {
    let body = body.trim_start_matches(['}', ' ']);
    [
        "if", "else", "match", "while", "for", "fn", "async", "struct",
    ]
    .iter()
    .any(|word| {
        body.strip_prefix(word)
            .is_some_and(|rest| !rest.starts_with(is_ident_char))
    })
}

/// Update the open-bracket stack with this line's code brackets, which
/// were opened on a line indented `level`.
fn track_brackets(line: &[char], classes: &[Class], level: usize, open: &mut Vec<usize>) {
    for (ch, class) in line.iter().zip(classes) {
        if *class != Class::Code {
            continue;
        }
        match ch {
            '(' | '[' | '{' => open.push(level),
            ')' | ']' | '}' => {
                open.pop();
            }
            _ => {}
        }
    }
}

/// Whether the line's code ends in an operator, so the next line continues
/// it. `None` for a line with no code (it says nothing either way).
fn line_continues(line: &[char], classes: &[Class]) -> Option<bool> {
    let last = (0..line.len()).rev().find(|&i| {
        classes[i] != Class::LineComment
            && classes[i] != Class::BlockComment
            && !line[i].is_whitespace()
    })?;
    if classes[last] != Class::Code {
        return Some(false);
    }
    let ch = line[last];
    if CONTINUING_SYMBOLS.contains(&ch) {
        return Some(true);
    }
    if is_ident_char(ch) {
        let mut word_start = last;
        while word_start > 0
            && is_ident_char(line[word_start - 1])
            && classes[word_start - 1] == Class::Code
        {
            word_start -= 1;
        }
        let word: String = line[word_start..=last].iter().collect();
        return Some(CONTINUING_WORDS.contains(&word.as_str()));
    }
    Some(false)
}

/// One line's text without indentation or trailing whitespace, with code
/// spacing normalized.
fn format_line(line: &[char], classes: &[Class]) -> String {
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    // Skip indentation.
    while i < line.len() && line[i].is_whitespace() && classes[i] == Class::Code {
        i += 1;
    }
    while i < line.len() {
        let ch = line[i];
        let class = classes[i];
        if class != Class::Code || !ch.is_whitespace() {
            if class == Class::Code && matches!(ch, ',' | ';') {
                out.push(ch);
                // One space after, unless the line ends or a closer follows.
                let next = line[i + 1..]
                    .iter()
                    .position(|c| !c.is_whitespace())
                    .map(|offset| i + 1 + offset);
                if let Some(next) = next {
                    let closer = classes[next] == Class::Code && matches!(line[next], ')' | ']');
                    if !closer && !(classes[next] == Class::Code && matches!(line[next], ',' | ';'))
                    {
                        if classes[next] == Class::LineComment && next > i + 1 {
                            out.extend(&line[i + 1..next]);
                        } else {
                            out.push(' ');
                        }
                    }
                    i = next;
                } else {
                    i = line.len();
                }
                continue;
            }
            out.push(ch);
            i += 1;
            continue;
        }

        // A run of whitespace in code.
        let run_end = line[i..]
            .iter()
            .zip(&classes[i..])
            .position(|(c, class)| !c.is_whitespace() || *class != Class::Code)
            .map_or(line.len(), |offset| i + offset);
        if run_end == line.len() {
            break;
        }
        let before = out.chars().last();
        let after = line[run_end];
        let after_code = classes[run_end] == Class::Code;
        if classes[run_end] == Class::LineComment {
            out.extend(&line[i..run_end]);
        } else if matches!(before, Some('(' | '['))
            || (after_code && matches!(after, ')' | ']' | ',' | ';'))
        {
            // No space inside brackets or before separators.
        } else {
            out.push(' ');
        }
        i = run_end;
    }
    let trimmed = out.trim_end_matches([' ', '\t', '\r']).len();
    // Whitespace at the end of a string literal is part of it.
    if line
        .last()
        .is_some_and(|_| classes[line.len() - 1] == Class::Str)
    {
        return out;
    }
    out.truncate(trimmed);
    out
}

#[cfg(test)]
mod tests {
    use super::format_source;

    #[test]
    fn reindents_by_bracket_depth() {
        let source = "fn f : x {\nif x {\n  return [\n1,\n 2];\n}\n        return 0;\n}\n";
        assert_eq!(
            format_source(source),
            "fn f : x {\n    if x {\n        return [\n            1,\n            2];\n    }\n    return 0;\n}\n"
        );
    }

    #[test]
    fn several_openers_on_a_line_indent_once() {
        let source = "xs.map(: x {\nreturn x;\n});\n";
        assert_eq!(format_source(source), "xs.map(: x {\n    return x;\n});\n");
    }

    #[test]
    fn normalizes_spacing_in_code_only() {
        assert_eq!(
            format_source("f( a ,b,  \"x ,  y\" )  ;   \n"),
            "f(a, b, \"x ,  y\");\n"
        );
        assert_eq!(
            format_source("let x = 1;   // note  \n"),
            "let x = 1;   // note\n"
        );
        assert_eq!(
            format_source("let s = f\"{ a ,b }\";\n"),
            "let s = f\"{ a ,b }\";\n"
        );
    }

    #[test]
    fn continued_expressions_indent_one_level() {
        let source = "let y = 1 +\n2 +\n3;\nlet z = xs\n.map(f)\n.filter(g);\nlet w = 1;\n";
        assert_eq!(
            format_source(source),
            "let y = 1 +\n    2 +\n    3;\nlet z = xs\n    .map(f)\n    .filter(g);\nlet w = 1;\n"
        );
        assert_eq!(
            format_source("if a\nor b {\nf();\n}\nlet order = 1;\n"),
            "if a\n    or b {\n    f();\n}\nlet order = 1;\n"
        );
    }

    #[test]
    fn multiline_strings_and_comments_are_kept() {
        let source = "let s = \"a  \n   b\";\n/* one\n     two  */\nlet t = 1;\n";
        assert_eq!(
            format_source(source),
            "let s = \"a  \n   b\";\n/* one\n     two  */\nlet t = 1;\n"
        );
    }

    #[test]
    fn raw_strings_are_strings() {
        assert_eq!(
            format_source("f( r\"a\\\" ,  r#\"x \" , y\"#  ,1 );\n"),
            "f(r\"a\\\", r#\"x \" , y\"#, 1);\n"
        );
    }

    #[test]
    fn range_patterns_are_not_method_chains() {
        let source = "match n {\n..4 => {\nreturn 1;\n}\n}\n";
        assert_eq!(
            format_source(source),
            "match n {\n    ..4 => {\n        return 1;\n    }\n}\n"
        );
    }

    #[test]
    fn collapses_blank_lines() {
        assert_eq!(format_source("\n\na;\n\n\n\nb;\n\n"), "a;\n\nb;\n");
        assert_eq!(format_source(""), "");
    }
}
