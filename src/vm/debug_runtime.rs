//! Stack traces, trace logging and the interactive debugger hook.

use log::debug;

use super::*;

impl<'a> VM<'a> {
    /// Where the current frame's locals are on the stack.
    fn current_frame_locals(&self) -> std::ops::Range<usize> {
        let frame = self.frame();
        let start = frame.frame_pointer.min(self.stack.len());
        let end = (frame.frame_pointer + frame.code().frame_size()).min(self.stack.len());
        start..end
    }

    /// Format the call stack as a stack trace. Long stacks keep the outermost
    /// and innermost frames and elide the middle.
    pub(super) fn format_stack_trace(&self) -> String {
        const MAX_FRAMES_TOP: usize = 5;
        const MAX_FRAMES_BOTTOM: usize = 5;

        let len = self.call_stack.len();
        if len <= 1 {
            return String::new();
        }

        let mut trace = String::from("\nStack trace (most recent call last):\n");
        let write_frame = |trace: &mut String, index: usize| {
            trace.push_str(&format!(
                "  {index}: {}\n",
                self.call_stack[index].function.name
            ));
        };

        if len <= MAX_FRAMES_TOP + MAX_FRAMES_BOTTOM {
            (0..len).for_each(|index| write_frame(&mut trace, index));
        } else {
            (0..MAX_FRAMES_TOP).for_each(|index| write_frame(&mut trace, index));
            let hidden = len - MAX_FRAMES_TOP - MAX_FRAMES_BOTTOM;
            trace.push_str(&format!("  ... {hidden} more frames ...\n"));
            (len - MAX_FRAMES_BOTTOM..len).for_each(|index| write_frame(&mut trace, index));
        }

        trace
    }

    /// Log the operand stack (debug logging only).
    pub(super) fn log_stack(&self) {
        for (i, value) in self.stack.iter().enumerate() {
            debug!("| {} | {}: {}", self.function_name(), i, value);
        }
    }

    /// Give the debugger a chance to stop before the next instruction.
    /// Returns whether the user asked to quit.
    pub(super) fn debugger_should_quit(&mut self, code: &InstructionSet) -> WalrusResult<bool> {
        let call_depth = self.call_stack.len();
        let Some(debugger) = &mut self.debugger else {
            return Ok(false);
        };
        if !debugger.should_break(self.ip, call_depth) && !debugger.should_prompt {
            return Ok(false);
        }
        debugger.trigger_prompt();

        let call_stack: Vec<debugger::DebugCallFrame> = self
            .call_stack
            .iter()
            .map(|frame| debugger::DebugCallFrame {
                function_name: frame.function.name.to_string(),
                return_ip: frame.return_ip as usize,
                frame_pointer: frame.frame_pointer,
            })
            .collect();

        let locals = self.current_frame_locals();
        let context = debugger::DebugContext {
            ip: self.ip,
            stack: &self.stack,
            locals: &self.stack[locals],
            globals: &self.globals,
            call_stack: &call_stack,
            debug_info: code.debug_info.as_ref(),
            opcodes: code.opcodes(),
            source: self.source_ref.source(),
        };

        let command = match &mut self.debugger {
            Some(debugger) => debugger::debug_prompt(debugger, &context),
            None => debugger::DebuggerCommand::Continue,
        };
        Ok(command == debugger::DebuggerCommand::Quit)
    }
}
