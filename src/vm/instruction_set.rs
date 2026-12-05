use std::fmt::Display;
use std::sync::atomic::{AtomicU32, Ordering};

use log::debug;

use rustc_hash::FxHashMap;

use crate::span::Span;
use crate::value::Value;
use crate::vm::opcode::{Instruction, Opcode};
use crate::vm::symbol_table::SymbolTable;

/// Maps source line numbers to instruction pointer ranges.
/// Used by the debugger to set line-based breakpoints and show source context.
#[derive(Debug, Clone, Default)]
pub struct LineTable {
    /// Vec of (line_number, start_ip, end_ip) - sorted by start_ip
    entries: Vec<(usize, usize, usize)>,
}

impl LineTable {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Add a mapping from a line number to an IP range
    pub fn add_entry(&mut self, line: usize, start_ip: usize, end_ip: usize) {
        self.entries.push((line, start_ip, end_ip));
    }

    /// Get the line number for a given instruction pointer
    pub fn get_line(&self, ip: usize) -> Option<usize> {
        for &(line, start, end) in &self.entries {
            if ip >= start && ip < end {
                return Some(line);
            }
        }
        None
    }

    /// Get the IP range for a given line number.
    /// Returns the first matching entry (there may be multiple instructions on one line).
    pub fn get_ip_range(&self, line: usize) -> Option<(usize, usize)> {
        for &(l, start, end) in &self.entries {
            if l == line {
                return Some((start, end));
            }
        }
        None
    }

    /// Get all IPs that correspond to a given line
    pub fn get_ips_for_line(&self, line: usize) -> Vec<usize> {
        self.entries
            .iter()
            .filter(|(l, _, _)| *l == line)
            .map(|(_, start, _)| *start)
            .collect()
    }
}

/// Runtime debug information stored in InstructionSet.
/// Contains mappings from indices to variable names and line number information.
#[derive(Debug, Clone, Default)]
pub struct DebugInfo {
    /// Variable name at each local index
    pub local_names: Vec<String>,
    /// Global variable names
    pub global_names: Vec<String>,
    /// IP <-> line mapping
    pub line_table: LineTable,
    /// Source code (stored for debugger display)
    pub source: String,
}

/// Source spans of the operands of an instruction, recorded by the compiler for
/// instructions whose errors label their operands (binary and unary operators,
/// indexing and range construction).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OperandSpans {
    pub lhs: Span,
    pub rhs: Span,
}

/// Identifies one compiled code unit for the lifetime of the process.
///
/// Instruction offsets are only meaningful within a code unit, so anything
/// keyed by an offset across units (JIT caches, loop profiles) pairs it with
/// this id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CodeId(u32);

impl CodeId {
    fn fresh() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Compiled bytecode for one function (or the top level of a module).
///
/// Opcodes and their spans are stored separately so the dispatch loop only
/// touches the compact opcode stream; spans are read when reporting errors.
#[derive(Debug, Clone)]
pub struct InstructionSet {
    id: CodeId,
    opcodes: Vec<Opcode>,
    spans: Vec<Span>,
    operand_spans: FxHashMap<usize, OperandSpans>,
    pub constants: Vec<Value>,
    pub locals: SymbolTable,
    pub globals: SymbolTable,
    /// Local slots a call frame running this code needs: the most locals in
    /// scope at once.
    frame_size: usize,

    /// Debug information for the debugger (variable names, line table)
    pub debug_info: Option<DebugInfo>,

    /// How hot the code is, and its native code once compiled.
    #[cfg(feature = "jit")]
    pub(crate) jit: crate::jit::native::CodeJit,
}

impl Default for InstructionSet {
    fn default() -> Self {
        Self {
            id: CodeId::fresh(),
            opcodes: Vec::new(),
            spans: Vec::new(),
            operand_spans: FxHashMap::default(),
            constants: Vec::new(),
            locals: SymbolTable::default(),
            globals: SymbolTable::default(),
            frame_size: 0,
            debug_info: None,
            #[cfg(feature = "jit")]
            jit: Default::default(),
        }
    }
}

impl InstructionSet {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn id(&self) -> CodeId {
        self.id
    }

    pub fn new_child_with_globals(globals: SymbolTable) -> Self {
        Self {
            globals,
            ..Self::default()
        }
    }

    pub fn push(&mut self, instruction: Instruction) {
        self.opcodes.push(instruction.opcode());
        self.spans.push(instruction.span());
    }

    /// Push an instruction whose diagnostics refer to its operands.
    pub fn push_with_operands(&mut self, instruction: Instruction, lhs: Span, rhs: Span) {
        self.operand_spans
            .insert(self.opcodes.len(), OperandSpans { lhs, rhs });
        self.push(instruction);
    }

    pub fn get(&self, index: usize) -> Instruction {
        Instruction::new(self.opcodes[index], self.spans[index])
    }

    /// The opcode stream executed by the VM.
    #[inline]
    pub fn opcodes(&self) -> &[Opcode] {
        &self.opcodes
    }

    pub fn span(&self, index: usize) -> Span {
        self.spans.get(index).copied().unwrap_or_default()
    }

    pub fn operand_spans(&self, index: usize) -> OperandSpans {
        self.operand_spans.get(&index).copied().unwrap_or_else(|| {
            let span = self.span(index);
            OperandSpans {
                lhs: span,
                rhs: span,
            }
        })
    }

    pub fn push_constant(&mut self, value: Value) -> u32 {
        self.constants.push(value);
        (self.constants.len() - 1) as u32
    }

    #[inline]
    pub fn get_constant(&self, index: u32) -> Value {
        self.constants[index as usize]
    }

    pub fn push_local(&mut self, name: String) -> u32 {
        let index = self.locals.push(name);
        self.frame_size = self.frame_size.max(index + 1);
        index as u32
    }

    /// Local slots a call frame running this code needs. Frames allocate
    /// them all on entry, so locals are never pushed or popped.
    #[inline]
    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Replace `Define` with `StoreAt` for every slot no closure captures.
    /// Such a slot never holds a cell, so the two are equivalent there, and
    /// `StoreAt` fuses with the instruction computing the value.
    pub(crate) fn lower_definitions(&mut self, captured: &rustc_hash::FxHashSet<u32>) {
        for op in &mut self.opcodes {
            if let Opcode::Define(slot) = *op
                && !captured.contains(&slot)
            {
                *op = Opcode::StoreAt(slot);
            }
        }
    }

    pub fn push_global(&mut self, name: String) -> u32 {
        self.globals.push(name) as u32
    }

    pub fn local_len(&self) -> usize {
        self.locals.len()
    }

    pub fn resolve_local_index(&self, name: &str) -> Option<usize> {
        self.locals.resolve_index(name)
    }

    pub fn resolve_global_index(&self, name: &str) -> Option<usize> {
        self.globals.resolve_index(name)
    }

    pub fn resolve_depth(&self, name: &str) -> Option<usize> {
        self.locals.resolve_depth(name)
    }

    pub fn local_depth(&self) -> usize {
        self.locals.depth()
    }

    pub fn inc_depth(&mut self) {
        self.locals.inc_depth();
    }

    pub fn dec_depth(&mut self) -> usize {
        self.locals.dec_depth()
    }

    /// Remove the last n locals from the symbol table (for optimized for-range loops)
    pub fn pop_locals(&mut self, n: usize) {
        self.locals.pop_n(n);
    }

    pub fn len(&self) -> usize {
        self.opcodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.opcodes.is_empty()
    }

    /// Replace the opcode stream. New instruction `i` reports the source span
    /// and operand spans of old instruction `origins[i]`.
    pub(crate) fn replace_opcodes(&mut self, opcodes: Vec<Opcode>, origins: &[usize]) {
        debug_assert_eq!(opcodes.len(), origins.len());
        self.spans = origins.iter().map(|&old| self.spans[old]).collect();
        self.operand_spans = origins
            .iter()
            .enumerate()
            .filter_map(|(new, old)| Some((new, *self.operand_spans.get(old)?)))
            .collect();
        self.opcodes = opcodes;
    }

    pub fn set(&mut self, index: usize, instruction: Instruction) {
        self.opcodes[index] = instruction.opcode();
        self.spans[index] = instruction.span();
    }

    /// Log the disassembly (debug logging only).
    pub fn log_disassembly(&self) {
        debug!("{}", self);
    }

    /// Render the disassembly of this code and of every function and
    /// struct method it defines, showing string constants as text.
    pub fn disassemble(&self, heap: &crate::arenas::ValueHolder) -> String {
        let mut out = String::new();
        self.disassemble_into("<main>", heap, &mut out);
        out
    }

    fn disassemble_into(&self, name: &str, heap: &crate::arenas::ValueHolder, out: &mut String) {
        use crate::function::WalrusFunction;
        use std::fmt::Write;

        let _ = writeln!(out, "| ===  {name}  ===");
        let mut nested = Vec::new();
        for (i, constant) in self.constants.iter().enumerate() {
            let shown = match *constant {
                Value::String(key) => heap.get_string(key).map(|text| format!("{text:?}")).ok(),
                Value::Function(key) => match heap.get_function(key) {
                    Ok(WalrusFunction::Vm(function)) => {
                        nested.push((
                            function.name.to_string(),
                            std::rc::Rc::clone(&function.code),
                        ));
                        Some(format!("<fn {}>", function.name))
                    }
                    _ => None,
                },
                Value::StructDef(key) => heap.get_struct_def(key).ok().map(|def| {
                    for (_, method) in def.methods().iter() {
                        if let WalrusFunction::Vm(function) = method {
                            nested.push((
                                function.name.to_string(),
                                std::rc::Rc::clone(&function.code),
                            ));
                        }
                    }
                    format!("<struct {}>", def.name())
                }),
                _ => None,
            };
            let _ = match shown {
                Some(text) => writeln!(out, "| C{i:02} {text}"),
                None => writeln!(out, "| C{i:02} {constant:?}"),
            };
        }
        for (i, opcode) in self.opcodes.iter().enumerate() {
            let _ = writeln!(out, "| {i:03} {opcode:?}");
        }
        for (name, code) in nested {
            out.push('\n');
            code.disassemble_into(&name, heap, out);
        }
    }

    pub fn disassemble_single(&self, index: usize, title: &str) {
        debug!("| {} | {index:03} {:?}", title, self.opcodes[index]);
    }
}

impl Display for InstructionSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "| ===  disassembly  ===")?;
        writeln!(f, "| === constant pool ===")?;

        for (i, constant) in self.constants.iter().enumerate() {
            writeln!(f, "| C{i:02} {constant:?}")?;
        }

        writeln!(f)?;
        writeln!(f, "| ===  instructions  ===")?;

        for (i, opcode) in self.opcodes.iter().enumerate() {
            writeln!(f, "| {i:03} {opcode:?}")?;
        }

        Ok(())
    }
}
