//! Python-compatibility helpers.
//!
//! The Rust port must produce byte-identical output to the Python reference, and
//! identical error messages on bad input. That means reproducing a handful of
//! CPython behaviours exactly: `int(s, 0)`, `float(s)`, `repr(float)`, `repr(str)`,
//! `str.strip()`, `str.split()`, `str.splitlines()`, `bytes.fromhex` and the last
//! line of a traceback (`ExceptionType: message`).

use std::fmt;

/// Fully-qualified exception names exactly as a Python traceback prints them.
pub const PTX_PARSER_ERROR: &str = "cuda_translator.frontend.ptx_parser.PTXParserError";
pub const FATBIN_SECURITY_ERROR: &str =
    "cuda_translator.frontend.fatbin_unpacker.FatbinSecurityError";

/// A Python exception: its (qualified) type name and `str(exc)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyErr {
    pub kind: String,
    pub msg: String,
}

impl PyErr {
    pub fn new(kind: &str, msg: impl Into<String>) -> Self {
        PyErr {
            kind: kind.to_string(),
            msg: msg.into(),
        }
    }
    pub fn value_error(msg: impl Into<String>) -> Self {
        Self::new("ValueError", msg)
    }
    pub fn parser(msg: impl Into<String>) -> Self {
        Self::new(PTX_PARSER_ERROR, msg)
    }
    pub fn fatbin(msg: impl Into<String>) -> Self {
        Self::new(FATBIN_SECURITY_ERROR, msg)
    }
    pub fn attribute(type_name: &str, attr: &str) -> Self {
        Self::new(
            "AttributeError",
            format!("'{type_name}' object has no attribute '{attr}'"),
        )
    }
    pub fn index() -> Self {
        Self::new("IndexError", "list index out of range")
    }
    /// The last line of the traceback Python prints for this exception.
    pub fn traceback_line(&self) -> String {
        if self.msg.is_empty() {
            self.kind.clone()
        } else {
            format!("{}: {}", self.kind, self.msg)
        }
    }
}

impl fmt::Display for PyErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.traceback_line())
    }
}

impl std::error::Error for PyErr {}

pub type PyResult<T> = Result<T, PyErr>;

/// `str.isspace()` for one character.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `s.strip()` with no arguments.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `s.strip(chars)`.
pub fn strip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

/// `s.lstrip(chars)`.
pub fn lstrip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_start_matches(|c| chars.contains(c))
}

/// `s.rstrip(chars)`.
pub fn rstrip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_end_matches(|c| chars.contains(c))
}

/// `s.split()` with no arguments.
pub fn split_ws(s: &str) -> Vec<&str> {
    s.split(is_space).filter(|p| !p.is_empty()).collect()
}

/// `s.splitlines()` (no keepends).
pub fn splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut iter = s.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        let is_break = matches!(
            c,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            out.push(&s[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(_, '\n')) = iter.peek() {
                    iter.next();
                    end += 1;
                }
            }
            start = end;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Python `str.lower()` (Unicode-aware, like Rust's `to_lowercase`).
pub fn lower(s: &str) -> String {
    s.to_lowercase()
}

fn is_printable(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x20 || cp == 0x7f {
        return false;
    }
    if cp < 0x7f {
        return true;
    }
    // Approximation of CPython's Py_UNICODE_ISPRINTABLE for non-ASCII: the code
    // points in categories Cc, Cf, Zs, Zl, Zp that commonly appear. Unassigned
    // code points are treated as printable (CPython would escape them).
    !matches!(cp,
        0x80..=0xa0 | 0xad | 0x600..=0x605 | 0x61c | 0x6dd | 0x70f | 0x1680 | 0x180e
        | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x2064 | 0x2066..=0x206f
        | 0x3000 | 0xd800..=0xdfff | 0xe000..=0xf8ff | 0xfeff | 0xfff9..=0xfffb
        | 0xf0000..=0x10ffff)
}

/// `repr(s)` for a `str`.
pub fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let cp = c as u32;
                if cp < 0x100 {
                    out.push_str(&format!("\\x{cp:02x}"));
                } else if cp < 0x10000 {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    out.push_str(&format!("\\U{cp:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// `%.200R` formatting used by `int()` errors: the repr truncated to 200 chars.
fn repr_trunc200(s: &str) -> String {
    repr_str(s).chars().take(200).collect()
}

fn digit_value(c: char) -> Option<u32> {
    c.to_digit(36)
}

/// Parse the digit run of a Python int literal (after sign/prefix), allowing single
/// underscores between digits. `leading_underscore_ok` is true right after a base prefix.
fn parse_digits(body: &str, base: u32, leading_underscore_ok: bool) -> Option<u128> {
    let mut value: u128 = 0;
    let mut saw_digit = false;
    let mut prev_underscore = false;
    let mut overflow = false;
    for (i, c) in body.chars().enumerate() {
        if c == '_' {
            if prev_underscore || (i == 0 && !leading_underscore_ok) || (i > 0 && !saw_digit) {
                return None;
            }
            prev_underscore = true;
            continue;
        }
        let d = digit_value(c)?;
        if d >= base {
            return None;
        }
        saw_digit = true;
        prev_underscore = false;
        match value
            .checked_mul(base as u128)
            .and_then(|v| v.checked_add(d as u128))
        {
            Some(v) => value = v,
            None => overflow = true,
        }
    }
    if !saw_digit || prev_underscore {
        return None;
    }
    if overflow {
        // Python ints are unbounded; the port saturates and callers that need the
        // exact value reject it (see `int_base0`).
        return Some(u128::MAX);
    }
    Some(value)
}

/// `int(s, 0)` (base auto-detected from the prefix). Values that do not fit in an
/// `i128` are reported as an error (Python would accept them).
pub fn int_base0(s: &str) -> PyResult<i128> {
    let err = || {
        PyErr::value_error(format!(
            "invalid literal for int() with base 0: {}",
            repr_trunc200(s)
        ))
    };
    let t = strip(s);
    let (neg, rest) = match t.chars().next() {
        Some('-') => (true, &t[1..]),
        Some('+') => (false, &t[1..]),
        _ => (false, t),
    };
    let lower2: String = rest
        .chars()
        .take(2)
        .collect::<String>()
        .to_ascii_lowercase();
    let (base, body, prefixed) = match lower2.as_str() {
        "0x" => (16, &rest[2..], true),
        "0o" => (8, &rest[2..], true),
        "0b" => (2, &rest[2..], true),
        _ => (10, rest, false),
    };
    let mag = parse_digits(body, base, prefixed).ok_or_else(err)?;
    if base == 10 && body.starts_with('0') && mag != 0 {
        return Err(err());
    }
    if base == 10 && body.starts_with('0') && body.chars().any(|c| c != '0' && c != '_') {
        return Err(err());
    }
    to_i128(mag, neg).ok_or_else(|| {
        PyErr::new(
            "OverflowError",
            format!(
                "integer literal {} is too large for the Rust port",
                repr_str(s)
            ),
        )
    })
}

/// `int(s, 16)`, keeping only the low 128 bits (callers mask the result).
pub fn int_base16_wrapping(s: &str) -> PyResult<u128> {
    let err = || {
        PyErr::value_error(format!(
            "invalid literal for int() with base 16: {}",
            repr_trunc200(s)
        ))
    };
    let t = strip(s);
    let (neg, rest) = match t.chars().next() {
        Some('-') => (true, &t[1..]),
        Some('+') => (false, &t[1..]),
        _ => (false, t),
    };
    let (body, prefixed) = if rest.len() >= 2 && rest[..2].eq_ignore_ascii_case("0x") {
        (&rest[2..], true)
    } else {
        (rest, false)
    };
    let mut value: u128 = 0;
    let mut saw_digit = false;
    let mut prev_us = false;
    for (i, c) in body.chars().enumerate() {
        if c == '_' {
            if prev_us || (i == 0 && !prefixed) || (i > 0 && !saw_digit) {
                return Err(err());
            }
            prev_us = true;
            continue;
        }
        let d = c.to_digit(16).ok_or_else(err)?;
        value = value.wrapping_mul(16).wrapping_add(d as u128);
        saw_digit = true;
        prev_us = false;
    }
    if !saw_digit || prev_us {
        return Err(err());
    }
    Ok(if neg { value.wrapping_neg() } else { value })
}

fn to_i128(mag: u128, neg: bool) -> Option<i128> {
    if neg {
        if mag <= i128::MAX as u128 + 1 {
            Some((mag as i128).wrapping_neg())
        } else {
            None
        }
    } else if mag <= i128::MAX as u128 {
        Some(mag as i128)
    } else {
        None
    }
}

/// Plain base-10 `int()` of an ASCII digit string (from a `[0-9]+` regex group).
pub fn int_digits(s: &str) -> PyResult<i128> {
    let mut v: i128 = 0;
    for c in s.chars() {
        let d = c.to_digit(10).ok_or_else(|| {
            PyErr::value_error(format!(
                "invalid literal for int() with base 10: {}",
                repr_trunc200(s)
            ))
        })?;
        v = v
            .checked_mul(10)
            .and_then(|x| x.checked_add(d as i128))
            .ok_or_else(|| {
                PyErr::new(
                    "OverflowError",
                    format!(
                        "integer literal {} is too large for the Rust port",
                        repr_str(s)
                    ),
                )
            })?;
    }
    Ok(v)
}

/// `float(s)`.
pub fn float_from_str(s: &str) -> PyResult<f64> {
    let err = || {
        PyErr::value_error(format!(
            "could not convert string to float: {}",
            repr_str(s)
        ))
    };
    let t = strip(s);
    let (sign, body) = match t.chars().next() {
        Some('-') => (-1.0, &t[1..]),
        Some('+') => (1.0, &t[1..]),
        _ => (1.0, t),
    };
    let lower = body.to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" {
        return Ok(sign * f64::INFINITY);
    }
    if lower == "nan" {
        return Ok(if sign < 0.0 { -f64::NAN } else { f64::NAN });
    }
    // Validate: digits with single underscores between digits, optional '.', optional exponent.
    let chars: Vec<char> = body.chars().collect();
    let mut cleaned = String::with_capacity(chars.len());
    let mut i = 0;
    let mut int_digits = 0;
    let mut frac_digits = 0;
    let read_digits = |i: &mut usize, cleaned: &mut String| -> Option<usize> {
        let mut n = 0;
        while *i < chars.len() {
            let c = chars[*i];
            if c.is_ascii_digit() {
                cleaned.push(c);
                n += 1;
                *i += 1;
            } else if c == '_' && n > 0 && *i + 1 < chars.len() && chars[*i + 1].is_ascii_digit() {
                *i += 1;
            } else if c == '_' {
                return None;
            } else {
                break;
            }
        }
        Some(n)
    };
    int_digits += read_digits(&mut i, &mut cleaned).ok_or_else(err)?;
    if i < chars.len() && chars[i] == '.' {
        cleaned.push('.');
        i += 1;
        frac_digits += read_digits(&mut i, &mut cleaned).ok_or_else(err)?;
    }
    if int_digits + frac_digits == 0 {
        return Err(err());
    }
    if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
        cleaned.push('e');
        i += 1;
        if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
            cleaned.push(chars[i]);
            i += 1;
        }
        let n = read_digits(&mut i, &mut cleaned).ok_or_else(err)?;
        if n == 0 {
            return Err(err());
        }
    }
    if i != chars.len() {
        return Err(err());
    }
    let v: f64 = cleaned.parse().map_err(|_| err())?;
    Ok(sign * v)
}

/// `repr(x)` / `str(x)` / `f"{x}"` for a Python float.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    // Rust's `{:e}` gives the shortest round-trip digits, like CPython's repr.
    let sci = format!("{:e}", x.abs());
    let (mant, exp) = sci.split_once('e').expect("exponent form");
    let exp: i32 = exp.parse().expect("exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1;
    let mut out = String::new();
    if x.is_sign_negative() {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-decpt) as usize));
        out.push_str(&digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(&digits);
        out.push_str(&"0".repeat(decpt as usize - digits.len()));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// `bytes.fromhex(s)`; `None` where Python raises `ValueError`.
pub fn fromhex(s: &str) -> Option<Vec<u8>> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if matches!(chars[i], ' ' | '\t' | '\n' | '\r' | '\u{0b}' | '\u{0c}') {
            i += 1;
            continue;
        }
        let hi = chars[i].to_digit(16)?;
        let lo = chars.get(i + 1)?.to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
        i += 2;
    }
    Some(out)
}

/// `struct.pack("<f", x)` overflow check (PyFloat_Pack4).
pub fn pack_f32(x: f64) -> PyResult<f32> {
    let y = x as f32;
    if y.is_infinite() && !x.is_infinite() {
        return Err(PyErr::new(
            "OverflowError",
            "float too large to pack with f format",
        ));
    }
    Ok(y)
}

/// `struct.pack("<e", x)` (PyFloat_Pack2): IEEE half, round-half-even.
pub fn pack_f16(x: f64) -> PyResult<u16> {
    let sign: u16 = if x.is_sign_negative() { 0x8000 } else { 0 };
    if x.is_nan() {
        return Ok(sign | 0x7e00);
    }
    if x.is_infinite() {
        return Ok(sign | 0x7c00);
    }
    let a = x.abs();
    if a == 0.0 {
        return Ok(sign);
    }
    // Scale to the half-precision grid and round half to even.
    let (exp_field, mant) = if a < 6.103515625e-05 {
        // subnormal: units of 2^-24
        let m = round_half_even(a * 16777216.0);
        if m >= 1024.0 {
            (1u16, 0u16)
        } else {
            (0u16, m as u16)
        }
    } else {
        let e = a.log2().floor() as i32;
        let mut e = e;
        let mut frac = a / 2f64.powi(e);
        if frac >= 2.0 {
            frac /= 2.0;
            e += 1;
        } else if frac < 1.0 {
            frac *= 2.0;
            e -= 1;
        }
        let mut m = round_half_even((frac - 1.0) * 1024.0);
        if m >= 1024.0 {
            m = 0.0;
            e += 1;
        }
        if e > 15 {
            return Err(PyErr::new(
                "OverflowError",
                "float too large to pack with e format",
            ));
        }
        ((e + 15) as u16, m as u16)
    };
    Ok(sign | (exp_field << 10) | mant)
}

fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 {
        2.0 * (v / 2.0).round()
    } else {
        r
    }
}

/// Python list repr of strings: `['a', 'b']`.
pub fn repr_str_list(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| repr_str(s)).collect();
    format!("[{}]", parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_cpython() {
        assert_eq!(float_repr(0.10000000149011612), "0.10000000149011612");
        assert_eq!(float_repr(8388608.0), "8388608.0");
        assert_eq!(float_repr(1e16), "1e+16");
        assert_eq!(float_repr(9999999999999998.0), "9999999999999998.0");
        assert_eq!(float_repr(1e-4), "0.0001");
        assert_eq!(float_repr(1e-5), "1e-05");
        assert_eq!(float_repr(1.401298464324817e-45), "1.401298464324817e-45");
        assert_eq!(float_repr(-0.0), "-0.0");
        assert_eq!(float_repr(1.5e300), "1.5e+300");
        assert_eq!(float_repr(123.456), "123.456");
        assert_eq!(float_repr(-2.5), "-2.5");
    }

    #[test]
    fn int_base0_matches_cpython() {
        assert_eq!(int_base0("0x1f").unwrap(), 31);
        assert_eq!(int_base0(" -12 ").unwrap(), -12);
        assert_eq!(int_base0("1_000").unwrap(), 1000);
        assert_eq!(int_base0("0x_1f").unwrap(), 31);
        assert_eq!(int_base0("00").unwrap(), 0);
        assert!(int_base0("010").is_err());
        assert!(int_base0("1__0").is_err());
        assert!(int_base0("_1").is_err());
        assert!(int_base0("1_").is_err());
        assert!(int_base0("5u").is_err());
        assert_eq!(
            int_base0("abc").unwrap_err().msg,
            "invalid literal for int() with base 0: 'abc'"
        );
        assert_eq!(int_base0("0b101").unwrap(), 5);
        assert_eq!(int_base0("0o17").unwrap(), 15);
    }

    #[test]
    fn float_parse_matches_cpython() {
        assert_eq!(float_from_str("1.5").unwrap(), 1.5);
        assert_eq!(float_from_str("1_0.5").unwrap(), 10.5);
        assert_eq!(float_from_str(".5").unwrap(), 0.5);
        assert_eq!(float_from_str("5.").unwrap(), 5.0);
        assert!(float_from_str("inf").unwrap().is_infinite());
        assert!(float_from_str("1e").is_err());
        assert!(float_from_str("_1").is_err());
        assert_eq!(
            float_from_str("abc").unwrap_err().msg,
            "could not convert string to float: 'abc'"
        );
    }

    #[test]
    fn splitlines_matches_cpython() {
        assert_eq!(
            splitlines("a\nb\r\nc\rd\u{2028}e\n"),
            vec!["a", "b", "c", "d", "e"]
        );
        assert!(splitlines("").is_empty());
        assert_eq!(splitlines("\n"), vec![""]);
    }

    #[test]
    fn repr_str_matches_cpython() {
        assert_eq!(repr_str("a'b"), "\"a'b\"");
        assert_eq!(repr_str("a\\b"), "'a\\\\b'");
        assert_eq!(repr_str("x\u{1}"), "'x\\x01'");
    }

    #[test]
    fn pack_f16_matches_cpython() {
        assert_eq!(pack_f16(1.0).unwrap(), 0x3c00);
        assert_eq!(pack_f16(65504.0).unwrap(), 0x7bff);
        assert!(pack_f16(65520.0).is_err());
        assert_eq!(pack_f16(65519.0).unwrap(), 0x7bff);
        assert_eq!(pack_f16(5.960464477539063e-08).unwrap(), 1);
    }
}
