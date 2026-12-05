//! Hot-spot detection: counts loop iterations and function calls so the JIT
//! knows which loops are worth compiling, and reports what it saw.

use std::fmt;

use rustc_hash::FxHashMap;

use crate::vm::instruction_set::CodeId;

/// Iterations after which a loop is considered hot.
pub const LOOP_HOT_THRESHOLD: u32 = 1000;

/// Calls after which a function is considered hot.
pub const FUNCTION_HOT_THRESHOLD: u32 = 100;

/// An instruction in a particular code unit. Instruction offsets alone are
/// ambiguous: every function's code starts at offset 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CodeLocation {
    code: CodeId,
    ip: usize,
}

impl CodeLocation {
    pub fn new(code: CodeId, ip: usize) -> Self {
        Self { code, ip }
    }

    pub fn ip(&self) -> usize {
        self.ip
    }
}

impl fmt::Display for CodeLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}@{}", self.code, self.ip)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotSpotKind {
    Loop {
        header_ip: usize,
        back_edge_ip: usize,
        exit_ip: usize,
    },
    Function {
        name: String,
    },
}

impl fmt::Display for HotSpotKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HotSpotKind::Loop {
                header_ip,
                back_edge_ip,
                ..
            } => write!(f, "loop@{header_ip}..{back_edge_ip}"),
            HotSpotKind::Function { name } => write!(f, "fn {name}"),
        }
    }
}

#[derive(Debug, Clone)]
struct HotSpot {
    kind: HotSpotKind,
    execution_count: u32,
    compiled: bool,
}

impl HotSpot {
    fn new(kind: HotSpotKind) -> Self {
        Self {
            kind,
            execution_count: 0,
            compiled: false,
        }
    }

    fn threshold(&self) -> u32 {
        match self.kind {
            HotSpotKind::Loop { .. } => LOOP_HOT_THRESHOLD,
            HotSpotKind::Function { .. } => FUNCTION_HOT_THRESHOLD,
        }
    }

    /// Count one execution. Returns true exactly when the spot becomes hot.
    fn record(&mut self) -> bool {
        self.execution_count = self.execution_count.saturating_add(1);
        self.execution_count == self.threshold()
    }

    fn is_hot(&self) -> bool {
        self.execution_count >= self.threshold()
    }
}

/// Execution counts for loops (keyed by header) and functions (keyed by code).
#[derive(Debug, Default)]
pub struct HotSpotDetector {
    loops: FxHashMap<CodeLocation, HotSpot>,
    functions: FxHashMap<CodeId, HotSpot>,
}

impl HotSpotDetector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count an iteration of the loop whose header is `header`. Returns true
    /// when the loop just became hot.
    pub fn record_loop_iteration(
        &mut self,
        header: CodeLocation,
        back_edge_ip: usize,
        exit_ip: usize,
    ) -> bool {
        self.loops
            .entry(header)
            .or_insert_with(|| {
                HotSpot::new(HotSpotKind::Loop {
                    header_ip: header.ip,
                    back_edge_ip,
                    exit_ip,
                })
            })
            .record()
    }

    /// Count a call of the function whose body is `code`. Returns true when
    /// the function just became hot.
    pub fn record_function_call(&mut self, code: CodeId, name: &str) -> bool {
        self.functions
            .entry(code)
            .or_insert_with(|| {
                HotSpot::new(HotSpotKind::Function {
                    name: name.to_string(),
                })
            })
            .record()
    }

    pub fn is_loop_hot(&self, header: CodeLocation) -> bool {
        self.loops.get(&header).is_some_and(HotSpot::is_hot)
    }

    pub fn mark_compiled(&mut self, header: CodeLocation) {
        if let Some(hot_spot) = self.loops.get_mut(&header) {
            hot_spot.compiled = true;
        }
    }

    pub fn stats(&self) -> HotSpotStats {
        let all = || self.loops.values().chain(self.functions.values());
        HotSpotStats {
            total_tracked: self.loops.len() + self.functions.len(),
            hot_loops: self.loops.values().filter(|spot| spot.is_hot()).count(),
            hot_functions: self.functions.values().filter(|spot| spot.is_hot()).count(),
            compiled_regions: self.loops.values().filter(|spot| spot.compiled).count(),
            hottest_spot: all()
                .max_by_key(|spot| spot.execution_count)
                .map(|spot| (spot.kind.clone(), spot.execution_count)),
        }
    }
}

/// Summary printed by `--jit-stats`.
#[derive(Debug, Clone)]
pub struct HotSpotStats {
    pub total_tracked: usize,
    pub hot_loops: usize,
    pub hot_functions: usize,
    pub compiled_regions: usize,
    pub hottest_spot: Option<(HotSpotKind, u32)>,
}

impl fmt::Display for HotSpotStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Hot-spot Statistics:")?;
        writeln!(f, "  Total tracked regions: {}", self.total_tracked)?;
        writeln!(f, "  Hot loops: {}", self.hot_loops)?;
        writeln!(f, "  Hot functions: {}", self.hot_functions)?;
        writeln!(f, "  JIT compiled regions: {}", self.compiled_regions)?;
        if let Some((kind, count)) = &self.hottest_spot {
            writeln!(f, "  Hottest spot: {kind} ({count}x)")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::instruction_set::InstructionSet;

    #[test]
    fn loops_become_hot_once_at_the_threshold() {
        let code = InstructionSet::new();
        let header = CodeLocation::new(code.id(), 4);
        let mut detector = HotSpotDetector::new();

        let became_hot: Vec<bool> = (0..LOOP_HOT_THRESHOLD + 5)
            .map(|_| detector.record_loop_iteration(header, 9, 10))
            .collect();
        assert_eq!(became_hot.iter().filter(|&&hot| hot).count(), 1);
        assert!(became_hot[LOOP_HOT_THRESHOLD as usize - 1]);
        assert!(detector.is_loop_hot(header));
    }

    #[test]
    fn same_offset_in_different_code_is_tracked_separately() {
        let (first, second) = (InstructionSet::new(), InstructionSet::new());
        let mut detector = HotSpotDetector::new();
        for _ in 0..LOOP_HOT_THRESHOLD {
            detector.record_loop_iteration(CodeLocation::new(first.id(), 0), 3, 4);
        }
        assert!(detector.is_loop_hot(CodeLocation::new(first.id(), 0)));
        assert!(!detector.is_loop_hot(CodeLocation::new(second.id(), 0)));
    }
}
