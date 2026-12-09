//! Running Walrus source: whole programs, imported modules and the REPL.
//!
//! A program owns one heap ([`ValueHolder`]). Compiling interns constants into
//! it, the VM takes it over to run, and imported modules run on it in nested
//! VMs (see [`run_module`]), so every value a program sees lives in one heap
//! and is managed by one collector.

use std::fs;
use std::io::{BufRead, Write, stdout};
use std::path::{Path, PathBuf};

use lalrpop_util::ParseError;
use log::debug;

use crate::WalrusResult;
use crate::arenas::{DictKey, HeapValue, ValueHolder};
use crate::ast::{Node, NodeKind};
use crate::error::{ErrorContext, WalrusError, parser_err_mapper, preprocess_fstrings_for_lexer};
use crate::grammar::ProgramParser;
use crate::package;
use crate::source_ref::{OwnedSourceRef, SourceMap, SourceRef};
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;
use crate::vm::compiler::BytecodeEmitter;
use crate::vm::instruction_set::InstructionSet;

#[derive(Debug, Clone, Copy)]
pub enum Opts {
    Compile,
    Disassemble,
}

/// Runtime options for profiling, the JIT and the debugger.
#[derive(Debug, Clone, Copy)]
pub struct JitOpts {
    /// Print profiling statistics after execution.
    pub show_stats: bool,
    /// Disable profiling entirely.
    pub disable_profiling: bool,
    /// Compile hot code to native code (the default; without the `jit`
    /// feature it has no effect).
    pub enable_jit: bool,
    /// Run under the interactive debugger.
    pub enable_debugger: bool,
}

impl Default for JitOpts {
    fn default() -> Self {
        Self {
            show_stats: false,
            disable_profiling: false,
            enable_jit: true,
            enable_debugger: false,
        }
    }
}

impl JitOpts {
    fn profiling_enabled(&self) -> bool {
        !self.disable_profiling && self.show_stats
    }

    fn configure(&self, vm: &mut VM) {
        vm.set_profiling(self.profiling_enabled());
        if self.enable_debugger {
            vm.enable_debugger();
        }
        #[cfg(feature = "jit")]
        vm.set_jit_enabled(self.enable_jit);
    }

    fn report(&self, vm: &VM) {
        if !self.show_stats {
            return;
        }
        eprintln!("\n{}", vm.hotspot_stats());
        let profile = vm.type_profile();
        if !profile.is_empty() {
            eprintln!("Type Profile: {} locations observed", profile.len());
        }
        #[cfg(feature = "jit")]
        if let Some(jit_stats) = vm.jit_stats() {
            eprintln!("{jit_stats}");
        }
    }
}

pub struct Program {
    source_map: SourceMap,
    source_ref: Option<OwnedSourceRef>,
    parser: ProgramParser,
    opts: Opts,
    jit_opts: JitOpts,
}

pub type ProgramResult = WalrusResult<Value>;

const REPL_FILENAME: &str = "<repl>";
const REPL_PROMPT: &str = "> ";
const REPL_CONTINUATION_PROMPT: &str = "... ";

impl Program {
    pub fn new_with_jit_opts(
        file: Option<PathBuf>,
        parser: Option<ProgramParser>,
        opts: Opts,
        jit_opts: JitOpts,
    ) -> WalrusResult<Self> {
        let source_map = SourceMap::new();
        let source_ref = file
            .map(|file| read_source(file, source_map.clone()))
            .transpose()?;

        Ok(Self {
            source_map,
            source_ref,
            parser: parser.unwrap_or_default(),
            opts,
            jit_opts,
        })
    }

    pub fn execute(&mut self) -> ProgramResult {
        let Some(source_ref) = &self.source_ref else {
            return self.execute_repl();
        };
        let source_ref = SourceRef::from(source_ref);

        debug!(
            "Read {} bytes from '{}'",
            source_ref.source().len(),
            source_ref.filename()
        );

        let (ast, _) = parse_with_prelude(&self.parser, &source_ref)?;
        let mut heap = ValueHolder::new();
        let code = compile(
            ast,
            source_ref.clone(),
            &mut heap,
            self.jit_opts.enable_debugger,
        )?;

        match self.opts {
            Opts::Disassemble => {
                print!("{}", code.disassemble(&heap));
                Ok(Value::Void)
            }
            Opts::Compile => {
                let mut vm = VM::new(source_ref, code, heap);
                self.jit_opts.configure(&mut vm);
                let result = vm.run()?;
                self.jit_opts.report(&vm);
                Ok(result)
            }
        }
    }

    fn execute_repl(&mut self) -> ProgramResult {
        let stdin = std::io::stdin();
        let mut handle = stdin.lock();
        let mut input = String::new();
        let mut buffer = String::new();
        let mut repl = ReplState::new();

        loop {
            prompt(!buffer.is_empty())?;

            input.clear();
            let read = handle
                .read_line(&mut input)
                .map_err(|source| Box::new(WalrusError::IOError { source }))?;

            if read == 0 {
                if !buffer.trim().is_empty() {
                    let err = WalrusError::UnexpectedEndOfInput {
                        context: ErrorContext::new(
                            Span::unknown(buffer.len(), buffer.len()),
                            buffer.as_str(),
                            REPL_FILENAME,
                        ),
                    };
                    err.write_cli(std::io::stderr().lock())
                        .unwrap_or_else(|_| eprintln!("{err}"));
                }
                return Ok(Value::Void);
            }

            if buffer.is_empty() {
                match input.trim() {
                    "" => continue,
                    ".exit" | ".quit" | ":exit" | ":quit" => return Ok(Value::Void),
                    _ => {}
                }
            }

            buffer.push_str(&input);

            let source_ref =
                SourceRef::new_in(self.source_map.clone(), buffer.as_str(), REPL_FILENAME);
            let ast = match parse_repl_input(&self.parser, &source_ref) {
                Ok(Some(ast)) => ast,
                // Incomplete input: keep reading lines into the buffer.
                Ok(None) => continue,
                Err(err) => {
                    eprintln!("{err}");
                    buffer.clear();
                    continue;
                }
            };

            if let Err(err) = self.eval_repl_input(ast, source_ref, &mut repl) {
                eprintln!("{err}");
            }
            buffer.clear();
        }
    }

    /// Compile and run (or disassemble) one complete REPL input, printing the
    /// value of a trailing expression.
    fn eval_repl_input(
        &self,
        ast: Node,
        source_ref: SourceRef,
        repl: &mut ReplState,
    ) -> WalrusResult<()> {
        // The first input imports `core`; later ones see it as a global.
        let ast = if repl.global_names.iter().any(|name| name == "core") {
            ast
        } else {
            inject_core_prelude(ast).0
        };
        let (ast, echo_result) = prepare_repl_ast(ast);
        let span = *ast.span();

        let mut emitter = BytecodeEmitter::new_with_globals(
            source_ref.clone(),
            &mut repl.heap,
            &repl.global_names,
        );
        emitter.emit(ast)?;
        if !echo_result {
            emitter.emit_void(span);
        }
        emitter.emit_return(span);
        if self.jit_opts.enable_debugger {
            emitter.enable_debug_info();
        }
        let code = emitter.instruction_set();

        if let Opts::Disassemble = self.opts {
            print!("{}", code.disassemble(&repl.heap));
            return Ok(());
        }

        let heap = std::mem::take(&mut repl.heap);
        let mut vm = VM::new(source_ref, code, heap);
        self.jit_opts.configure(&mut vm);
        let result = vm
            .bind_main_to_module(repl.module_key)
            .and_then(|()| vm.run());
        if result.is_ok() {
            self.jit_opts.report(&vm);
        }
        // The module keeps each global in the slot of its index, so later
        // inputs number them the same way.
        repl.global_names = vm.global_names().to_vec();
        repl.heap = vm.into_heap();

        let value = result?;
        if value != Value::Void {
            println!("{}", repl.heap.stringify(value)?);
        }
        Ok(())
    }
}

/// Parse a source file and add the implicit `import "std/core" as core`.
/// Also returns whether the import was added (so a module can avoid
/// exporting it).
fn parse_with_prelude(
    parser: &ProgramParser,
    source_ref: &SourceRef,
) -> WalrusResult<(Node, bool)> {
    let parse_source = preprocess_fstrings_for_lexer(source_ref.source());
    let ast = parser
        .parse(source_ref.file_id(), &parse_source)
        .map_err(|err| parser_err_mapper(err, source_ref))?;
    Ok(inject_core_prelude(ast))
}

/// Run `source` as a whole program, named `filename` in its errors: for
/// hosts that have the text rather than a file, such as the playground.
pub fn run_source(filename: &str, source: &str) -> ProgramResult {
    let source = OwnedSourceRef::new_in(SourceMap::new(), source.to_string(), filename.to_string());
    let source_ref = SourceRef::from(&source);
    let (ast, _) = parse_with_prelude(&ProgramParser::new(), &source_ref)?;
    let mut heap = ValueHolder::new();
    let code = compile(ast, source_ref.clone(), &mut heap, false)?;
    VM::new(source_ref, code, heap).run()
}

/// Parse and compile `source` without running it: the errors found before a
/// program runs, such as a name that is not defined.
pub fn check_source(filename: &str, source: &str) -> WalrusResult<()> {
    let source = OwnedSourceRef::new_in(SourceMap::new(), source.to_string(), filename.to_string());
    let source_ref = SourceRef::from(&source);
    let (ast, _) = parse_with_prelude(&ProgramParser::new(), &source_ref)?;
    compile(ast, source_ref, &mut ValueHolder::new(), false).map(|_| ())
}

/// The modules `source` imports, by the names it imports them by (a
/// package's with its `@`), wherever the imports are.
pub(crate) fn imports_of(filename: &str, source: &str) -> WalrusResult<Vec<String>> {
    fn visit(node: &Node, imports: &mut Vec<String>) {
        match node.kind() {
            NodeKind::ModuleImport(module, _) => imports.push(module.clone()),
            NodeKind::PackageImport(package, _) => imports.push(format!("@{package}")),
            _ => node.for_each_child(|child| visit(child, imports)),
        }
    }
    let source = OwnedSourceRef::new_in(SourceMap::new(), source.to_string(), filename.to_string());
    let source_ref = SourceRef::from(&source);
    let (ast, _) = parse_with_prelude(&ProgramParser::new(), &source_ref)?;
    let mut imports = Vec::new();
    visit(&ast, &mut imports);
    Ok(imports)
}

/// Compile a top-level program or module, ending it with `return void`.
fn compile(
    ast: Node,
    source_ref: SourceRef,
    heap: &mut ValueHolder,
    debug_info: bool,
) -> WalrusResult<InstructionSet> {
    let span = *ast.span();
    let mut emitter = BytecodeEmitter::new(source_ref, heap);
    emitter.emit(ast)?;
    emitter.emit_void(span);
    emitter.emit_return(span);
    if debug_info {
        emitter.enable_debug_info();
    }
    Ok(emitter.instruction_set())
}

/// Run the module at `path` on `heap` and return its exports, giving the heap
/// back on every path. `roots` are the values the importing VM keeps alive:
/// they stay rooted while the module runs.
pub(crate) fn run_module(
    path: PathBuf,
    source_map: SourceMap,
    heap: ValueHolder,
    roots: Vec<Value>,
) -> (ProgramResult, ValueHolder) {
    match read_source(path, source_map) {
        Ok(source) => run_module_source(&source, heap, roots),
        Err(err) => (Err(err), heap),
    }
}

/// [`run_module`] for a module whose source is built into the interpreter,
/// named `name` in errors.
pub(crate) fn run_embedded_module(
    name: &str,
    source: &str,
    source_map: SourceMap,
    heap: ValueHolder,
    roots: Vec<Value>,
) -> (ProgramResult, ValueHolder) {
    let source = OwnedSourceRef::new_in(source_map, source.to_string(), name.to_string());
    run_module_source(&source, heap, roots)
}

fn run_module_source(
    owned_source: &OwnedSourceRef,
    mut heap: ValueHolder,
    roots: Vec<Value>,
) -> (ProgramResult, ValueHolder) {
    let source_ref = SourceRef::from(owned_source);

    thread_local! {
        // Building a parser compiles its lexer; share one across imports.
        static MODULE_PARSER: ProgramParser = ProgramParser::new();
    }
    let parsed = MODULE_PARSER.with(|parser| parse_with_prelude(parser, &source_ref));
    let compiled = parsed.and_then(|(ast, inserted_core)| {
        compile(ast, source_ref.clone(), &mut heap, false).map(|code| (code, inserted_core))
    });
    let (code, inserted_core) = match compiled {
        Ok(compiled) => compiled,
        Err(err) => return (Err(err), heap),
    };

    let mut vm = VM::with_inherited_roots(source_ref, code, heap, roots);
    let result = vm
        .run()
        .and_then(|_| vm.export_globals_as_module())
        .and_then(|module| {
            if inserted_core {
                remove_implicit_core_export(vm.get_heap_mut(), module)?;
            }
            Ok(module)
        });
    (result, vm.into_heap())
}

/// The module only imported `core` because of the prelude; don't re-export it.
fn remove_implicit_core_export(heap: &mut ValueHolder, module: Value) -> WalrusResult<()> {
    let Value::Module(module_key) = module else {
        return Ok(());
    };
    if let Some(core_key) = heap.lookup_interned("core") {
        heap.module_unexport(module_key, core_key)?;
    }
    Ok(())
}

/// Resolve a non-stdlib import to the canonical path of its source file.
/// `@name` imports a package; anything else is a path relative to the
/// importing file (`.walrus` is added when there is no extension).
pub(crate) fn resolve_module_path(
    module_name: &str,
    importer_filename: &str,
) -> WalrusResult<PathBuf> {
    // A bundled program's imports were resolved when it was built.
    if let Some(bundle) = crate::bundle::active() {
        return bundle
            .resolve(importer_filename, module_name)
            .map(PathBuf::from)
            .ok_or_else(|| {
                Box::new(WalrusError::FileNotFound {
                    filename: module_name.to_string(),
                })
            });
    }

    let base_dir = import_base_dir(importer_filename);

    let mut relative_path = if let Some(package_name) = module_name.strip_prefix('@') {
        if package_name.is_empty() {
            return Err(Box::new(WalrusError::GenericError {
                message: "Invalid package import: empty package name".to_string(),
            }));
        }

        if let Some(main_file) = package::resolve_package_main(&base_dir, package_name)? {
            return Ok(main_file);
        }

        // Without a Walrus.toml, a package is a directory with a main.walrus.
        let mut package_path = PathBuf::from(package_name);
        package_path.push("main.walrus");
        package_path
    } else {
        PathBuf::from(module_name)
    };

    if relative_path.extension().is_none() {
        relative_path.set_extension("walrus");
    }

    let candidate = if relative_path.is_absolute() {
        relative_path
    } else {
        base_dir.join(relative_path)
    };

    candidate.canonicalize().map_err(|_| {
        Box::new(WalrusError::FileNotFound {
            filename: candidate.to_string_lossy().to_string(),
        })
    })
}

fn import_base_dir(importer_filename: &str) -> PathBuf {
    let cwd = || std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    if importer_filename.starts_with('<') {
        return cwd();
    }

    let importer = Path::new(importer_filename);
    let importer = if importer.is_absolute() {
        importer.to_path_buf()
    } else {
        cwd().join(importer)
    };
    importer
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// Prepend `import "std/core" as core` unless the program already has it.
/// Returns the program and whether the import was added.
fn inject_core_prelude(ast: Node) -> (Node, bool) {
    let span = *ast.span();

    let mut nodes = match ast.into_kind() {
        NodeKind::Program(nodes)
        | NodeKind::Statements(nodes)
        | NodeKind::UnscopedStatements(nodes) => nodes,
        other => return (Node::new(other, span), false),
    };

    let has_core_import = nodes.iter().any(|node| {
        matches!(
            node.kind(),
            NodeKind::ModuleImport(module, alias)
                if module == "std/core" && alias.as_deref().is_none_or(|name| name == "core")
        )
    });
    if !has_core_import {
        let prelude = Node::new(
            NodeKind::ModuleImport("std/core".to_string(), Some("core".to_string())),
            span,
        );
        nodes.insert(0, prelude);
    }

    (Node::new(NodeKind::Program(nodes), span), !has_core_import)
}

fn read_source(file: PathBuf, source_map: SourceMap) -> WalrusResult<OwnedSourceRef> {
    let filename = file.to_string_lossy().to_string();
    let not_found = || {
        Box::new(WalrusError::FileNotFound {
            filename: filename.clone(),
        })
    };
    let src = match crate::bundle::active() {
        Some(bundle) => bundle.source(&filename).ok_or_else(not_found)?.to_string(),
        None => fs::read_to_string(&file).map_err(|_| not_found())?,
    };
    Ok(OwnedSourceRef::new_in(source_map, src, filename))
}

/// State carried between REPL inputs: the heap, and a module holding the
/// globals defined so far.
struct ReplState {
    heap: ValueHolder,
    module_key: DictKey,
    global_names: Vec<String>,
}

impl ReplState {
    fn new() -> Self {
        let mut heap = ValueHolder::new();
        let module = heap.push(HeapValue::Module(Vec::new(), Vec::new()));
        let Value::Module(module_key) = module else {
            unreachable!("module allocation returns a module");
        };
        // The module cache is a GC root: this keeps the globals alive.
        heap.cache_module(REPL_FILENAME.to_string(), module);
        Self {
            heap,
            module_key,
            global_names: Vec::new(),
        }
    }
}

/// Parse REPL input; `Ok(None)` means it is incomplete so far. Input that
/// only lacks its final `;` (`1 + 2`, `xs.len()`) counts as complete.
fn parse_repl_input(parser: &ProgramParser, source_ref: &SourceRef) -> WalrusResult<Option<Node>> {
    let parse_source = preprocess_fstrings_for_lexer(source_ref.source());
    match parser.parse(source_ref.file_id(), &parse_source) {
        Ok(ast) => Ok(Some(ast)),
        Err(ParseError::UnrecognizedEof { .. }) => {
            let terminated = format!("{};", parse_source.trim_end());
            Ok(parser.parse(source_ref.file_id(), &terminated).ok())
        }
        Err(err) => Err(Box::new(parser_err_mapper(err, source_ref))),
    }
}

/// Turn a trailing expression statement into the program's result so the
/// REPL can print it. Returns whether it did.
fn prepare_repl_ast(ast: Node) -> (Node, bool) {
    let span = *ast.span();

    let mut nodes = match ast.into_kind() {
        NodeKind::Program(nodes)
        | NodeKind::Statements(nodes)
        | NodeKind::UnscopedStatements(nodes) => nodes,
        other => return (Node::new(other, span), false),
    };

    let trailing_expr = match nodes.last().map(Node::kind) {
        Some(NodeKind::ExpressionStatement(expr)) => Some((**expr).clone()),
        _ => None,
    };
    let echo = trailing_expr.is_some();
    if let Some(expr) = trailing_expr {
        *nodes.last_mut().expect("checked above") = expr;
    }
    (Node::new(NodeKind::Program(nodes), span), echo)
}

fn prompt(continuation: bool) -> WalrusResult<()> {
    print!(
        "{}",
        if continuation {
            REPL_CONTINUATION_PROMPT
        } else {
            REPL_PROMPT
        }
    );
    stdout()
        .flush()
        .map_err(|source| Box::new(WalrusError::IOError { source }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run `source` as a program and return how many values it left on the
    /// operand stack.
    fn leftover_stack(source: &str) -> usize {
        let source_ref = SourceRef::new(source, "<test>");
        let (ast, _) = parse_with_prelude(&ProgramParser::new(), &source_ref).expect("parses");
        let mut heap = ValueHolder::new();
        let code = compile(ast, source_ref.clone(), &mut heap, false).expect("compiles");
        let locals = code.frame_size();
        let mut vm = VM::new(source_ref, code, heap);
        vm.run().expect("runs");
        // The main frame's locals stay on the stack after it returns.
        vm.stack_len() - locals
    }

    #[test]
    fn statements_leave_the_operand_stack_empty() {
        let programs = [
            "let xs = [0, 0]; for i in 0..100 { xs[i % 2] = i; }",
            "let d = {}; let k = 0; while k < 50 { d[k] = k * 2; k += 1; }",
            "struct P { fn new : { return P(); } } let p = P(); p.x = 1; p.x = p.x + 1;",
            "fn f : n { let t = 0; for x in [1, 2, 3] { t += x * n; } return t; } f(2); f(3);",
        ];
        for source in programs {
            assert_eq!(leftover_stack(source), 0, "{source}");
        }
    }
}
