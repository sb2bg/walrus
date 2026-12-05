//! Running JIT-compiled loops from the interpreter.

use super::*;
use crate::jit::CodeLocation;

impl<'a> VM<'a> {
    /// Run the range loop whose header is at `header_ip` natively, compiling
    /// it first once it is hot. Returns the instruction to continue at, or
    /// `None` when the interpreter should execute the header itself.
    ///
    /// `counter` is the local holding the loop's current index; the next
    /// local holds its end bound.
    pub(super) fn try_jit_range_loop(
        &mut self,
        code: &InstructionSet,
        header_ip: usize,
        fp: usize,
        counter: u32,
        exit: u32,
    ) -> Option<usize> {
        if !self.jit_enabled {
            return None;
        }
        let location = CodeLocation::new(code.id(), header_ip);
        let jit = self.jit_compiler.as_mut()?;

        if jit.compiled_loop(location).is_none() {
            if jit.is_rejected(location) || !self.hotspot_detector.is_loop_hot(location) {
                return None;
            }
            jit.compile_range_loop(code, location).ok()?;
            self.hotspot_detector.mark_compiled(location);
        }
        let compiled = jit.compiled_loop(location)?;

        let slot = fp + counter as usize;
        let (Some(&Value::Int(start)), Some(&Value::Int(end))) =
            (self.stack.get(slot), self.stack.get(slot + 1))
        else {
            return None;
        };
        let accumulator_slot = compiled.accumulator_local.map(|local| fp + local as usize);
        let mut accumulator = match accumulator_slot.map(|slot| self.stack.get(slot)) {
            // Captured locals live in cells; leave those to the interpreter.
            Some(Some(&Value::Int(value))) => value,
            Some(_) => return None,
            None => 0,
        };
        let loop_var_slot = fp + compiled.loop_var_local as usize;

        let stopped_at = compiled.run(start, end, &mut accumulator);

        self.stack[slot] = Value::Int(stopped_at);
        if stopped_at > start {
            self.stack[loop_var_slot] = Value::Int(stopped_at - 1);
        }
        if let Some(slot) = accumulator_slot {
            self.stack[slot] = Value::Int(accumulator);
        }

        if stopped_at < end {
            // The next iteration would overflow: let the interpreter run it
            // and raise the error.
            None
        } else {
            Some(exit as usize)
        }
    }
}
