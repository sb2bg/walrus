//! `std/time`: clocks and calendar dates (UTC).

use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rustc_hash::FxHashMap;

use crate::WalrusResult;
use crate::arenas::HeapValue;
use crate::error::WalrusError;
use crate::function::NativeFunction;
use crate::span::Span;
use crate::value::Value;
use crate::vm::VM;

use super::helpers::{heap_string, insert_key_value};
use super::{NativeSpec, define_native_spec};

pub static SPECS: &[NativeSpec] = &[
    define_native_spec(
        NativeFunction::TimeNow,
        "std/time",
        "now",
        &[],
        "Seconds since the Unix epoch, as a float.",
        native_now,
    ),
    define_native_spec(
        NativeFunction::TimeNowMs,
        "std/time",
        "now_ms",
        &[],
        "Milliseconds since the Unix epoch, as an int.",
        native_now_ms,
    ),
    define_native_spec(
        NativeFunction::TimeMonotonic,
        "std/time",
        "monotonic",
        &[],
        "Seconds from a fixed point early in the run, never going back: for measuring durations.",
        native_monotonic,
    ),
    define_native_spec(
        NativeFunction::TimeDate,
        "std/time",
        "date",
        &["seconds"],
        "The UTC date and time of a Unix timestamp: {year, month, day, hour, minute, second, weekday} (weekday 0 is Monday).",
        native_date,
    ),
    define_native_spec(
        NativeFunction::TimeIso,
        "std/time",
        "iso",
        &["seconds"],
        "A Unix timestamp as an ISO 8601 UTC string, such as 2026-01-31T09:05:00Z.",
        native_iso,
    ),
    define_native_spec(
        NativeFunction::TimeFromDate,
        "std/time",
        "from_date",
        &["year", "month", "day", "hour", "minute", "second"],
        "The Unix timestamp (int seconds) of a UTC date and time.",
        native_from_date,
    ),
    define_native_spec(
        NativeFunction::TimeSleep,
        "std/time",
        "sleep",
        &["seconds"],
        "Pause the whole program for a number of seconds (a float for fractions). Use `asyncx.sleep` in async code, which lets other tasks run.",
        native_sleep,
    ),
];

fn native_sleep(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let seconds = match args[0] {
        Value::Int(n) => n as f64,
        Value::Float(f) => f.get(),
        other => {
            return Err(Box::new(WalrusError::TypeMismatch {
                expected: "number".to_string(),
                found: other.get_type().to_string(),
                context: vm.source_ref().error_context(span),
            }));
        }
    };
    if seconds.is_finite() && seconds > 0.0 {
        std::thread::sleep(Duration::from_secs_f64(seconds));
    }
    Ok(Value::Void)
}

fn since_epoch() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
}

fn native_now(_vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    Ok(Value::float(since_epoch().as_secs_f64()))
}

fn native_now_ms(_vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    Ok(Value::Int(since_epoch().as_millis() as i64))
}

fn native_monotonic(_vm: &mut VM<'_>, _args: &[Value], _span: Span) -> WalrusResult<Value> {
    static START: OnceLock<Instant> = OnceLock::new();
    let start = START.get_or_init(Instant::now);
    Ok(Value::float(start.elapsed().as_secs_f64()))
}

/// A UTC date and time, broken down.
#[derive(Debug, PartialEq, Eq)]
struct DateTime {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: i64,
    /// 0 is Monday.
    weekday: i64,
}

/// The date `days` days after 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// The number of days from 1970-01-01 to a date (the inverse of
/// [`civil_from_days`]).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year.rem_euclid(400);
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn date_time(seconds: i64) -> DateTime {
    let days = seconds.div_euclid(86_400);
    let rest = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    DateTime {
        year,
        month,
        day,
        hour: rest / 3_600,
        minute: rest % 3_600 / 60,
        second: rest % 60,
        // 1970-01-01 was a Thursday.
        weekday: (days + 3).rem_euclid(7),
    }
}

fn timestamp_arg(vm: &VM<'_>, value: Value, span: Span) -> WalrusResult<i64> {
    let seconds = vm.value_to_number(value, span)?;
    if !seconds.is_finite() || seconds.abs() > 1e15 {
        return Err(Box::new(WalrusError::GenericError {
            message: format!("time: {seconds} is not a usable timestamp"),
        }));
    }
    Ok(seconds.floor() as i64)
}

fn native_date(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let date = date_time(timestamp_arg(vm, args[0], span)?);
    let mut dict = FxHashMap::default();
    for (name, value) in [
        ("year", date.year),
        ("month", date.month),
        ("day", date.day),
        ("hour", date.hour),
        ("minute", date.minute),
        ("second", date.second),
        ("weekday", date.weekday),
    ] {
        insert_key_value(vm, &mut dict, name, Value::Int(value));
    }
    Ok(vm.get_heap_mut().push(HeapValue::Dict(dict)))
}

fn native_iso(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let d = date_time(timestamp_arg(vm, args[0], span)?);
    let text = format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        d.year, d.month, d.day, d.hour, d.minute, d.second
    );
    Ok(heap_string(vm, &text))
}

fn native_from_date(vm: &mut VM<'_>, args: &[Value], span: Span) -> WalrusResult<Value> {
    let mut parts = [0i64; 6];
    for (part, &arg) in parts.iter_mut().zip(args) {
        *part = vm.value_to_int(arg, span)?;
    }
    let [year, month, day, hour, minute, second] = parts;
    let valid = (1..=12).contains(&month)
        && (1..=31).contains(&day)
        && (0..24).contains(&hour)
        && (0..60).contains(&minute)
        && (0..61).contains(&second)
        && year.abs() < 1_000_000;
    if !valid {
        return Err(Box::new(WalrusError::GenericError {
            message: format!(
                "time.from_date: {year}-{month}-{day} {hour}:{minute}:{second} is not a date"
            ),
        }));
    }
    let days = days_from_civil(year, month, day);
    Ok(Value::Int(
        days * 86_400 + hour * 3_600 + minute * 60 + second,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_round_trip() {
        assert_eq!(
            date_time(0),
            DateTime {
                year: 1970,
                month: 1,
                day: 1,
                hour: 0,
                minute: 0,
                second: 0,
                weekday: 3
            }
        );
        // 2024-02-29T12:34:56Z, a Thursday.
        let leap = 1_709_210_096;
        let d = date_time(leap);
        assert_eq!((d.year, d.month, d.day), (2024, 2, 29));
        assert_eq!((d.hour, d.minute, d.second, d.weekday), (12, 34, 56, 3));
        for days in [-1_000_000, -1, 0, 1, 59, 60, 11_016, 2_932_896] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
        assert_eq!(date_time(-1).year, 1969);
    }
}
