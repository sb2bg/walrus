//! Arithmetic, comparison, indexing and literal construction.
//!
//! Integer arithmetic is checked: an operation whose result does not fit in
//! an `i64` raises a catchable "integer overflow" error rather than wrapping.

use super::*;
use crate::range::RangeValue;

/// A numeric operand pair, widened to a common representation.
enum Numbers {
    Ints(i64, i64),
    Floats(f64, f64),
}

#[inline(always)]
fn numbers(a: Value, b: Value) -> Option<Numbers> {
    Some(match (a, b) {
        (Value::Int(a), Value::Int(b)) => Numbers::Ints(a, b),
        (Value::Float(a), Value::Float(b)) => Numbers::Floats(a.get(), b.get()),
        (Value::Int(a), Value::Float(b)) => Numbers::Floats(a as f64, b.get()),
        (Value::Float(a), Value::Int(b)) => Numbers::Floats(a.get(), b as f64),
        _ => return None,
    })
}

#[inline(always)]
/// `base ** exponent` for a non-negative exponent, or `None` on overflow.
pub(super) fn checked_int_pow(base: i64, exponent: i64) -> Option<i64> {
    match base {
        0 => Some(if exponent == 0 { 1 } else { 0 }),
        1 => Some(1),
        -1 => Some(if exponent % 2 == 0 { 1 } else { -1 }),
        // Any other base overflows long before the exponent leaves u32.
        _ => base.checked_pow(u32::try_from(exponent).ok()?),
    }
}

/// `a % b` for a non-zero `b`, with the sign of `a`. Unlike `i64::checked_rem`
/// this never fails: `i64::MIN % -1` is 0.
pub(super) fn int_rem(a: i64, b: i64) -> i64 {
    if b == -1 { 0 } else { a % b }
}

/// `a << n` for `n >= 0`, or `None` when the result does not fit.
pub(super) fn int_shl(a: i64, n: i64) -> Option<i64> {
    if n >= 64 {
        return (a == 0).then_some(0);
    }
    let shifted = a << n;
    (shifted >> n == a).then_some(shifted)
}

/// `a >> n` for `n >= 0`: an arithmetic shift, so the sign stays.
pub(super) fn int_shr(a: i64, n: i64) -> i64 {
    a >> n.min(63)
}

/// `a op b` for a bitwise operator on integers, or `None` for a failure:
/// a negative shift count, or a left shift that overflows.
pub(super) fn int_bitwise(op: BinaryOp, a: i64, b: i64) -> Option<i64> {
    match op {
        BinaryOp::BitAnd => Some(a & b),
        BinaryOp::BitOr => Some(a | b),
        BinaryOp::BitXor => Some(a ^ b),
        BinaryOp::ShiftLeft if b >= 0 => int_shl(a, b),
        BinaryOp::ShiftRight if b >= 0 => Some(int_shr(a, b)),
        _ => None,
    }
}

/// Resolve a possibly negative index against `len`.
pub(super) fn normalize_index(index: i64, len: usize) -> Option<usize> {
    let resolved = if index < 0 {
        index.checked_add(i64::try_from(len).ok()?)?
    } else {
        index
    };
    usize::try_from(resolved).ok().filter(|&i| i < len)
}

/// Resolve a slice bound: negative bounds count from the end, with `-1`
/// meaning the end itself.
fn slice_bound(bound: i64, len: usize) -> Option<usize> {
    let len = i64::try_from(len).ok()?;
    let resolved = if bound < 0 { len + bound + 1 } else { bound };
    usize::try_from(resolved).ok().filter(|&b| b as i64 <= len)
}

impl<'a> VM<'a> {
    // ------------------------------------------------------------------
    // Literals
    // ------------------------------------------------------------------

    /// Build a dict from the top `count` key/value pairs.
    pub(super) fn build_dict(&mut self, count: usize) -> WalrusResult<Value> {
        let start = self.stack_start_of(count * 2)?;
        let pairs = self.stack.split_off(start);
        self.dict_from_pairs(&pairs)
    }

    /// A dict of the key/value pairs laid out one after the other in `items`.
    pub(super) fn dict_from_pairs(&mut self, items: &[Value]) -> WalrusResult<Value> {
        let mut dict = FxHashMap::with_capacity_and_hasher(items.len() / 2, Default::default());
        for pair in items.chunks_exact(2) {
            let (key, value) = (pair[0], pair[1]);
            if !key.is_hashable_key() {
                return Err(self.unhashable(key));
            }
            // Later entries win, as in an assignment sequence.
            dict.insert(key, value);
        }
        Ok(self.heap.push(HeapValue::Dict(dict)))
    }

    /// Build a range from its bounds. A missing start is 0; a missing end is
    /// -1 (the end of whatever the range slices).
    pub(super) fn build_range(&mut self) -> WalrusResult<Value> {
        // The compiler emits the end bound first.
        let (end, start) = self.pop2()?;
        self.range_from_bounds(start, end)
    }

    /// The range `start..end`, either bound possibly missing (void).
    pub(super) fn range_from_bounds(&mut self, start: Value, end: Value) -> WalrusResult<Value> {
        let range = match (start, end) {
            (Value::Void, Value::Void) => RangeValue::new(0, -1),
            (Value::Void, Value::Int(end)) => RangeValue::new(0, end),
            (Value::Int(start), Value::Void) => RangeValue::new(start, -1),
            (Value::Int(start), Value::Int(end)) => RangeValue::new(start, end),
            (start, end) => return Err(self.invalid_operation(start, end)),
        };
        Ok(self.heap.alloc_range(range))
    }

    // ------------------------------------------------------------------
    // Binary operations
    // ------------------------------------------------------------------

    /// `a op b`. Integer arithmetic and comparisons are decided inline;
    /// everything else goes through the general helpers out of line, so the
    /// fast path only ever handles operands as two scalars.
    #[inline(always)]
    pub(super) fn binary_op(&mut self, op: BinaryOp, a: Value, b: Value) -> WalrusResult<Value> {
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            let result = match op {
                BinaryOp::Add => x.checked_add(y).map(Value::Int),
                BinaryOp::Subtract => x.checked_sub(y).map(Value::Int),
                BinaryOp::Multiply => x.checked_mul(y).map(Value::Int),
                BinaryOp::Divide if y != 0 => x.checked_div(y).map(Value::Int),
                BinaryOp::Modulo if y != 0 => Some(Value::Int(int_rem(x, y))),
                op if op.is_bitwise() => int_bitwise(op, x, y).map(Value::Int),
                BinaryOp::Less => Some(Value::bool(x < y)),
                BinaryOp::LessEqual => Some(Value::bool(x <= y)),
                BinaryOp::Greater => Some(Value::bool(x > y)),
                BinaryOp::GreaterEqual => Some(Value::bool(x >= y)),
                BinaryOp::Equal => Some(Value::bool(x == y)),
                BinaryOp::NotEqual => Some(Value::bool(x != y)),
                // Errors (overflow, division by zero) and the rest are
                // reported by the general path.
                _ => None,
            };
            if let Some(result) = result {
                return Ok(result);
            }
        }
        self.binary_op_slow(op, a, b)
    }

    #[inline(never)]
    fn binary_op_slow(&mut self, op: BinaryOp, a: Value, b: Value) -> WalrusResult<Value> {
        match op {
            BinaryOp::Add => self.add(a, b),
            BinaryOp::Subtract => self.subtract(a, b),
            BinaryOp::Multiply => self.multiply(a, b),
            BinaryOp::Divide => self.divide(a, b),
            BinaryOp::Modulo => self.modulo(a, b),
            BinaryOp::Power => self.power(a, b),
            BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::ShiftLeft
            | BinaryOp::ShiftRight => self.bitwise(op, a, b),
            BinaryOp::Equal => Ok(Value::bool(self.equal(a, b)?)),
            BinaryOp::NotEqual => Ok(Value::bool(!self.equal(a, b)?)),
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => {
                Ok(Value::bool(self.compare(op.opcode(), a, b)?))
            }
            BinaryOp::Index => self.index(a, b),
        }
    }

    /// Whether `a op b` holds, for a comparison used as a branch condition.
    #[inline(always)]
    pub(super) fn compare_op(&mut self, op: BinaryOp, a: Value, b: Value) -> WalrusResult<bool> {
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            match op {
                BinaryOp::Less => return Ok(x < y),
                BinaryOp::LessEqual => return Ok(x <= y),
                BinaryOp::Greater => return Ok(x > y),
                BinaryOp::GreaterEqual => return Ok(x >= y),
                BinaryOp::Equal => return Ok(x == y),
                BinaryOp::NotEqual => return Ok(x != y),
                _ => {}
            }
        }
        let result = self.binary_op_slow(op, a, b)?;
        self.truthy(result)
    }

    // ------------------------------------------------------------------
    // Arithmetic
    // ------------------------------------------------------------------

    #[inline(always)]
    pub(super) fn add(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match numbers(a, b) {
            Some(Numbers::Ints(a, b)) => match a.checked_add(b) {
                Some(sum) => Ok(Value::Int(sum)),
                None => Err(self.integer_overflow("+")),
            },
            Some(Numbers::Floats(a, b)) => Ok(Value::float(a + b)),
            None => self.add_objects(a, b),
        }
    }

    /// `+` on strings, lists and dicts.
    fn add_objects(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match (a, b) {
            (Value::String(a), Value::String(b)) => {
                Ok(Value::String(self.heap.concat_strings(a, b)?))
            }
            (Value::List(a), Value::List(b)) => {
                let (a, b) = (self.heap.get_list(a)?, self.heap.get_list(b)?);
                let mut joined = Vec::with_capacity(a.len() + b.len());
                joined.extend_from_slice(a);
                joined.extend_from_slice(b);
                Ok(self.heap.push(HeapValue::List(joined)))
            }
            (Value::Dict(a), Value::Dict(b)) => {
                let mut merged = self.heap.get_dict(a)?.clone();
                merged.extend(self.heap.get_dict(b)?);
                Ok(self.heap.push(HeapValue::Dict(merged)))
            }
            _ => Err(self.invalid_operation(a, b)),
        }
    }

    #[inline(always)]
    pub(super) fn subtract(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match numbers(a, b) {
            Some(Numbers::Ints(a, b)) => match a.checked_sub(b) {
                Some(difference) => Ok(Value::Int(difference)),
                None => Err(self.integer_overflow("-")),
            },
            Some(Numbers::Floats(a, b)) => Ok(Value::float(a - b)),
            None => Err(self.invalid_operation(a, b)),
        }
    }

    #[inline(always)]
    pub(super) fn multiply(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match numbers(a, b) {
            Some(Numbers::Ints(a, b)) => match a.checked_mul(b) {
                Some(product) => Ok(Value::Int(product)),
                None => Err(self.integer_overflow("*")),
            },
            Some(Numbers::Floats(a, b)) => Ok(Value::float(a * b)),
            None => self.repeat(a, b),
        }
    }

    /// `sequence * count`. A negative count produces an empty sequence.
    fn repeat(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        let (sequence, count) = match (a, b) {
            (sequence, Value::Int(count)) | (Value::Int(count), sequence) => (sequence, count),
            _ => return Err(self.invalid_operation(a, b)),
        };
        let count = usize::try_from(count).unwrap_or(0);
        let too_large = || {
            Box::new(WalrusError::GenericError {
                message: "Repetition result is too large".to_string(),
            })
        };

        match sequence {
            Value::List(list) => {
                let items = self.heap.get_list(list)?;
                let len = items.len().checked_mul(count).ok_or_else(too_large)?;
                let mut repeated = Vec::new();
                repeated.try_reserve_exact(len).map_err(|_| too_large())?;
                for _ in 0..count {
                    repeated.extend_from_slice(items);
                }
                Ok(self.heap.push(HeapValue::List(repeated)))
            }
            Value::String(string) => {
                let text = self.heap.get_string(string)?;
                text.len().checked_mul(count).ok_or_else(too_large)?;
                let repeated = text.repeat(count);
                Ok(self.heap.push(HeapValue::String(&repeated)))
            }
            _ => Err(self.invalid_operation(a, b)),
        }
    }

    pub(super) fn divide(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match numbers(a, b) {
            Some(Numbers::Ints(_, 0)) => Err(self.division_by_zero()),
            Some(Numbers::Ints(a, b)) => a
                .checked_div(b)
                .map(Value::Int)
                .ok_or_else(|| self.integer_overflow("/")),
            Some(Numbers::Floats(a, b)) => Ok(Value::float(a / b)),
            None => Err(self.invalid_operation(a, b)),
        }
    }

    pub(super) fn modulo(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match numbers(a, b) {
            Some(Numbers::Ints(_, 0)) => Err(self.division_by_zero()),
            Some(Numbers::Ints(a, b)) => Ok(Value::Int(int_rem(a, b))),
            Some(Numbers::Floats(a, b)) => Ok(Value::float(a % b)),
            None => Err(self.invalid_operation(a, b)),
        }
    }

    /// `a ** b`. Integers raised to a negative power produce a float.
    pub(super) fn power(&mut self, a: Value, b: Value) -> WalrusResult<Value> {
        match numbers(a, b) {
            Some(Numbers::Ints(a, b)) if b < 0 => Ok(Value::float((a as f64).powf(b as f64))),
            Some(Numbers::Ints(a, b)) => checked_int_pow(a, b)
                .map(Value::Int)
                .ok_or_else(|| self.integer_overflow("**")),
            Some(Numbers::Floats(a, b)) => Ok(Value::float(a.powf(b))),
            None => Err(self.invalid_operation(a, b)),
        }
    }

    /// `a op b` for a bitwise operator: integers only.
    fn bitwise(&mut self, op: BinaryOp, a: Value, b: Value) -> WalrusResult<Value> {
        let (Value::Int(x), Value::Int(y)) = (a, b) else {
            return Err(self.invalid_operation(a, b));
        };
        if let Some(result) = int_bitwise(op, x, y) {
            return Ok(Value::Int(result));
        }
        if y < 0 {
            return Err(Box::new(WalrusError::RuntimeError {
                message: format!("Negative shift count {y}"),
                context: self.error_context(),
            }));
        }
        Err(self.integer_overflow("<<"))
    }

    /// `~a`: the bits of an integer inverted, which is `-a - 1`.
    pub(super) fn bit_not(&mut self, a: Value) -> WalrusResult<Value> {
        match a {
            Value::Int(n) => Ok(Value::Int(!n)),
            _ => Err(Box::new(WalrusError::InvalidUnaryOperation {
                op: Opcode::BitNot,
                operand: a.get_type().to_string(),
                operand_span: Some(self.operand_spans().lhs),
                context: self.error_context(),
            })),
        }
    }

    pub(super) fn negate(&mut self, a: Value) -> WalrusResult<Value> {
        match a {
            Value::Int(n) => n
                .checked_neg()
                .map(Value::Int)
                .ok_or_else(|| self.integer_overflow("-")),
            Value::Float(f) => Ok(Value::float(-f.get())),
            _ => Err(Box::new(WalrusError::InvalidUnaryOperation {
                op: Opcode::Negate,
                operand: a.get_type().to_string(),
                operand_span: Some(self.operand_spans().lhs),
                context: self.error_context(),
            })),
        }
    }

    /// `<`, `<=`, `>` and `>=` on numbers.
    #[inline(always)]
    pub(super) fn compare(&self, op: Opcode, a: Value, b: Value) -> WalrusResult<bool> {
        let ordering = match numbers(a, b) {
            Some(Numbers::Ints(a, b)) => Some(a.cmp(&b)),
            Some(Numbers::Floats(a, b)) => a.partial_cmp(&b),
            None => Some(self.compare_objects(a, b)?),
        };
        // Comparisons involving NaN are false.
        let Some(ordering) = ordering else {
            return Ok(false);
        };
        Ok(match op {
            Opcode::Less => ordering.is_lt(),
            Opcode::LessEqual => ordering.is_le(),
            Opcode::Greater => ordering.is_gt(),
            Opcode::GreaterEqual => ordering.is_ge(),
            _ => unreachable!("compare called with non-comparison opcode {op:?}"),
        })
    }

    /// How strings (by their text) and lists or tuples (element by
    /// element) order.
    #[cold]
    fn compare_objects(&self, a: Value, b: Value) -> WalrusResult<std::cmp::Ordering> {
        match (a, b) {
            (Value::String(_), Value::String(_))
            | (Value::List(_), Value::List(_))
            | (Value::Tuple(_), Value::Tuple(_)) => {
                super::methods::compare_values(&self.heap, a, b)
            }
            _ => Err(self.invalid_operation(a, b)),
        }
    }

    // ------------------------------------------------------------------
    // Indexing
    // ------------------------------------------------------------------

    /// `object[index]`.
    #[inline]
    pub(super) fn index(&mut self, object: Value, index: Value) -> WalrusResult<Value> {
        // Fast path for the hottest case in numeric code.
        if let (Value::List(list), Value::Int(i)) = (object, index) {
            let items = self.heap.get_list(list)?;
            return match normalize_index(i, items.len()) {
                Some(i) => Ok(items[i]),
                None => Err(self.index_out_of_bounds(i, items.len())),
            };
        }
        self.index_slow(object, index)
    }

    fn index_slow(&mut self, object: Value, index: Value) -> WalrusResult<Value> {
        match (object, index) {
            (Value::Tuple(tuple), Value::Int(i)) => {
                let items = self.heap.get_tuple(tuple)?;
                match normalize_index(i, items.len()) {
                    Some(i) => Ok(items[i]),
                    None => Err(self.index_out_of_bounds(i, items.len())),
                }
            }
            (Value::String(string), Value::Int(i)) => {
                let text = self.heap.get_string(string)?;
                let ch = if text.is_ascii() {
                    normalize_index(i, text.len()).map(|i| &text[i..=i])
                } else {
                    let len = text.chars().count();
                    normalize_index(i, len).and_then(|i| {
                        let (start, ch) = text.char_indices().nth(i)?;
                        Some(&text[start..start + ch.len_utf8()])
                    })
                };
                match ch {
                    Some(ch) => {
                        let ch = ch.to_owned();
                        Ok(self.heap.push(HeapValue::String(&ch)))
                    }
                    None => {
                        let len = text.chars().count();
                        Err(self.index_out_of_bounds(i, len))
                    }
                }
            }
            (Value::Dict(dict), key) => {
                if !key.is_hashable_key() {
                    return Err(self.unhashable(key));
                }
                match self.heap.get_dict(dict)?.get(&key) {
                    Some(&value) => Ok(value),
                    None => Err(self.key_not_found(key)),
                }
            }
            (Value::Module(module), key) => match self.heap.module_get(module, key)? {
                Some(value) => Ok(value),
                None => Err(self.key_not_found(key)),
            },
            (Value::List(list), Value::Range(range)) => {
                let range = self.heap.get_range(range)?;
                let items = self.heap.get_list(list)?;
                let (start, end) = self.slice_bounds(range, items.len())?;
                let slice = items[start..end].to_vec();
                Ok(self.heap.push(HeapValue::List(slice)))
            }
            (Value::String(string), Value::Range(range)) => {
                let range = self.heap.get_range(range)?;
                let text = self.heap.get_string(string)?;
                let slice = if text.is_ascii() {
                    let (start, end) = self.slice_bounds(range, text.len())?;
                    text[start..end].to_owned()
                } else {
                    let (start, end) = self.slice_bounds(range, text.chars().count())?;
                    text.chars().skip(start).take(end - start).collect()
                };
                Ok(self.heap.push(HeapValue::String(&slice)))
            }
            _ => Err(self.invalid_operation(object, index)),
        }
    }

    /// Resolve the bounds of slicing a sequence of `len` items with `range`.
    fn slice_bounds(&self, range: RangeValue, len: usize) -> WalrusResult<(usize, usize)> {
        let index_span = Some(self.operand_spans().rhs);
        let start = slice_bound(range.start, len);
        let end = slice_bound(range.end, len);
        let (Some(start), Some(end)) = (start, end) else {
            let bad = if start.is_none() {
                range.start
            } else {
                range.end
            };
            return Err(Box::new(WalrusError::IndexOutOfBounds {
                index: bad,
                len,
                index_span,
                context: self.error_context(),
            }));
        };
        if start > end {
            return Err(Box::new(WalrusError::InvalidRange {
                start: range.start,
                end: range.end,
                start_span: index_span,
                end_span: index_span,
                context: self.error_context(),
            }));
        }
        Ok((start, end))
    }

    /// `object[index] = value`.
    pub(super) fn store_index(
        &mut self,
        object: Value,
        index: Value,
        value: Value,
    ) -> WalrusResult<()> {
        match (object, index) {
            (Value::List(list), Value::Int(i)) => {
                let items = self.heap.get_mut_list(list)?;
                let len = items.len();
                match normalize_index(i, len) {
                    Some(i) => {
                        items[i] = value;
                        Ok(())
                    }
                    None => Err(self.index_out_of_bounds(i, len)),
                }
            }
            (Value::Dict(dict), key) => {
                if !key.is_hashable_key() {
                    return Err(self.unhashable(key));
                }
                self.heap.get_mut_dict(dict)?.insert(key, value);
                Ok(())
            }
            (Value::StructInst(instance), Value::String(field)) => {
                self.heap
                    .get_mut_struct_inst(instance)?
                    .set_field(field, value);
                Ok(())
            }
            _ => {
                let spans = self.operand_spans();
                Err(Box::new(WalrusError::InvalidIndexType {
                    non_indexable: object.get_type().to_string(),
                    index_type: index.get_type().to_string(),
                    target_span: Some(spans.lhs),
                    index_span: Some(spans.rhs),
                    context: self.error_context(),
                }))
            }
        }
    }

    // ------------------------------------------------------------------
    // Errors
    // ------------------------------------------------------------------

    /// The current binary instruction cannot be applied to `a` and `b`.
    #[cold]
    pub(super) fn invalid_operation(&self, a: Value, b: Value) -> Box<WalrusError> {
        let spans = self.operand_spans();
        let op = self
            .frame()
            .code()
            .opcodes()
            .get(self.ip.saturating_sub(1))
            .map_or(Opcode::Void, |op| op.operator());
        // `2 * v` for a struct that defines `*`: its method takes the
        // struct on the left.
        let hint = match BinaryOp::of(op) {
            Some(binary) if !matches!(a, Value::StructInst(_)) => {
                match self.operator_method(binary, b) {
                    Ok(Some(_)) => format!(
                        "; '{right}' defines '{op}' with a {right} on the left, so put it first",
                        right = self.operand_type(b)
                    ),
                    _ => String::new(),
                }
            }
            _ => String::new(),
        };
        Box::new(WalrusError::InvalidOperation {
            op,
            left: self.operand_type(a),
            right: self.operand_type(b),
            hint,
            left_span: Some(spans.lhs),
            right_span: Some(spans.rhs),
            context: self.error_context(),
        })
    }

    /// The type of an operand as errors name it: a struct instance by its
    /// struct's name.
    fn operand_type(&self, value: Value) -> String {
        if let Value::StructInst(instance) = value
            && let Ok(instance) = self.heap.get_struct_inst(instance)
            && let Ok(def) = self.heap.get_struct_def(instance.struct_def())
        {
            return def.name().to_string();
        }
        value.get_type().to_string()
    }

    #[cold]
    fn index_out_of_bounds(&self, index: i64, len: usize) -> Box<WalrusError> {
        Box::new(WalrusError::IndexOutOfBounds {
            index,
            len,
            index_span: Some(self.operand_spans().rhs),
            context: self.error_context(),
        })
    }

    #[cold]
    fn division_by_zero(&self) -> Box<WalrusError> {
        Box::new(WalrusError::DivisionByZero {
            context: self.error_context(),
        })
    }

    #[cold]
    fn unhashable(&self, key: Value) -> Box<WalrusError> {
        Box::new(WalrusError::UnhashableKey {
            type_name: key.get_type().to_string(),
            context: self.error_context(),
        })
    }

    #[cold]
    fn key_not_found(&self, key: Value) -> Box<WalrusError> {
        let key = match self.heap.stringify(key) {
            Ok(text) => text,
            Err(err) => return err,
        };
        Box::new(WalrusError::KeyNotFound {
            key,
            context: self.error_context(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_power_overflow_is_detected() {
        assert_eq!(checked_int_pow(2, 62), Some(1 << 62));
        assert_eq!(checked_int_pow(2, 63), None);
        assert_eq!(checked_int_pow(1, i64::MAX), Some(1));
        assert_eq!(checked_int_pow(-1, i64::MAX), Some(-1));
        assert_eq!(checked_int_pow(0, 0), Some(1));
        assert_eq!(checked_int_pow(3, 1 << 40), None);
    }

    #[test]
    fn indices_and_slice_bounds_resolve_from_the_end() {
        assert_eq!(normalize_index(-1, 3), Some(2));
        assert_eq!(normalize_index(3, 3), None);
        assert_eq!(normalize_index(i64::MIN, 3), None);
        assert_eq!(slice_bound(-1, 3), Some(3));
        assert_eq!(slice_bound(4, 3), None);
    }
}
