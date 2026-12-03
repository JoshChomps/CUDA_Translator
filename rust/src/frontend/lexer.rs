//! PTX tokenizer (port of `cuda_translator/frontend/ptx_lexer.py`).
//!
//! The Python lexer is one alternation regex run with `re.finditer`: at each
//! position the *first* alternative that matches wins (not the longest), and
//! characters no alternative matches are skipped silently. This is a hand-written
//! matcher for exactly that regex, alternative by alternative, working on
//! characters (columns are code-point offsets, as in Python).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Directive,
    Identifier,
    Predicate,
    Number,
    String,
    Comma,
    Semicolon,
    Colon,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Eof,
}

impl TokenType {
    /// `TokenType.name`.
    pub fn name(self) -> &'static str {
        match self {
            TokenType::Directive => "DIRECTIVE",
            TokenType::Identifier => "IDENTIFIER",
            TokenType::Predicate => "PREDICATE",
            TokenType::Number => "NUMBER",
            TokenType::String => "STRING",
            TokenType::Comma => "COMMA",
            TokenType::Semicolon => "SEMICOLON",
            TokenType::Colon => "COLON",
            TokenType::LParen => "LPAREN",
            TokenType::RParen => "RPAREN",
            TokenType::LBracket => "LBRACKET",
            TokenType::RBracket => "RBRACKET",
            TokenType::LBrace => "LBRACE",
            TokenType::RBrace => "RBRACE",
            TokenType::Plus => "PLUS",
            TokenType::Minus => "MINUS",
            TokenType::Eof => "EOF",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub ty: TokenType,
    pub value: String,
    pub line: usize,
    pub column: usize,
}

enum Kind {
    Skip,
    Tok(TokenType),
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$'
}

fn digits_end(s: &[char], mut i: usize) -> usize {
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
    }
    i
}

fn hex_end(s: &[char], mut i: usize) -> usize {
    while i < s.len() && s[i].is_ascii_hexdigit() {
        i += 1;
    }
    i
}

fn int_suffix_end(s: &[char], mut i: usize) -> usize {
    while i < s.len() && matches!(s[i], 'u' | 'U' | 'l' | 'L') {
        i += 1;
    }
    i
}

/// Optional `<[0-9]+>` group; returns the end after it (or `i` if absent).
fn angle_suffix(s: &[char], i: usize) -> usize {
    if i < s.len() && s[i] == '<' {
        let d = digits_end(s, i + 1);
        if d > i + 1 && d < s.len() && s[d] == '>' {
            return d + 1;
        }
    }
    i
}

/// Try every alternative of the master regex at `i`, in order.
fn match_at(s: &[char], i: usize) -> Option<(Kind, usize)> {
    let n = s.len();
    let c = s[i];
    let at = |k: usize| if k < n { Some(s[k]) } else { None };

    // COMMENT_LINE  //[^\n]*
    if c == '/' && at(i + 1) == Some('/') {
        let mut j = i + 2;
        while j < n && s[j] != '\n' {
            j += 1;
        }
        return Some((Kind::Skip, j));
    }
    // COMMENT_BLOCK  /\*[\s\S]*?\*/
    if c == '/' && at(i + 1) == Some('*') {
        let mut j = i + 2;
        while j + 1 < n {
            if s[j] == '*' && s[j + 1] == '/' {
                return Some((Kind::Skip, j + 2));
            }
            j += 1;
        }
    }
    // PREDICATE  @!?%[a-zA-Z0-9_.$]+
    if c == '@' {
        let mut j = i + 1;
        if at(j) == Some('!') {
            j += 1;
        }
        if at(j) == Some('%') {
            let mut k = j + 1;
            while k < n && is_ident_char(s[k]) {
                k += 1;
            }
            if k > j + 1 {
                return Some((Kind::Tok(TokenType::Predicate), k));
            }
        }
    }
    // DIRECTIVE  \.[a-zA-Z0-9_]+
    if c == '.' {
        let mut j = i + 1;
        while j < n && (s[j].is_ascii_alphanumeric() || s[j] == '_') {
            j += 1;
        }
        if j > i + 1 {
            return Some((Kind::Tok(TokenType::Directive), j));
        }
    }
    // HEX_FLOAT  0[fFdD][0-9a-fA-F]+
    if c == '0' && matches!(at(i + 1), Some('f' | 'F' | 'd' | 'D')) {
        let j = hex_end(s, i + 2);
        if j > i + 2 {
            return Some((Kind::Tok(TokenType::Number), j));
        }
    }
    // HEX_INT  [+-]?0[xX][0-9a-fA-F]+[uUlL]*  (signed, so `[%rd0+0x10]` lexes `+0x10` as one number)
    let h = if c == '+' || c == '-' { i + 1 } else { i };
    if at(h) == Some('0') && matches!(at(h + 1), Some('x' | 'X')) {
        let j = hex_end(s, h + 2);
        if j > h + 2 {
            return Some((Kind::Tok(TokenType::Number), int_suffix_end(s, j)));
        }
    }
    let sign_end = if c == '+' || c == '-' { i + 1 } else { i };
    let d_end = digits_end(s, sign_end);
    if d_end > sign_end {
        // FLOAT  [+-]?(?:[0-9]+\.[0-9]+|[0-9]+(?=[eE]))(?:[eE][+-]?[0-9]+)?
        let mut m = None;
        if at(d_end) == Some('.') {
            let f_end = digits_end(s, d_end + 1);
            if f_end > d_end + 1 {
                m = Some(f_end);
            }
        }
        if m.is_none() && matches!(at(d_end), Some('e' | 'E')) {
            m = Some(d_end);
        }
        if let Some(mut end) = m {
            if matches!(at(end), Some('e' | 'E')) {
                let mut k = end + 1;
                if matches!(at(k), Some('+' | '-')) {
                    k += 1;
                }
                let e_end = digits_end(s, k);
                if e_end > k {
                    end = e_end;
                }
            }
            return Some((Kind::Tok(TokenType::Number), end));
        }
        // INT  [+-]?[0-9]+[uUlL]*
        return Some((Kind::Tok(TokenType::Number), int_suffix_end(s, d_end)));
    }
    // IDENTIFIER
    if c == '%' || c == '$' {
        let mut j = i + 1;
        while j < n && is_ident_char(s[j]) {
            j += 1;
        }
        if j > i + 1 {
            return Some((Kind::Tok(TokenType::Identifier), angle_suffix(s, j)));
        }
    }
    if c.is_ascii_alphabetic() || c == '_' {
        let mut j = i + 1;
        while j < n && is_ident_char(s[j]) {
            j += 1;
        }
        return Some((Kind::Tok(TokenType::Identifier), angle_suffix(s, j)));
    }
    if c == '<' {
        let j = angle_suffix(s, i);
        if j > i {
            return Some((Kind::Tok(TokenType::Identifier), j));
        }
    }
    // STRING  "[^"\\]*(?:\\.[^"\\]*)*"
    if c == '"' {
        let mut j = i + 1;
        loop {
            if j >= n {
                break;
            }
            match s[j] {
                '"' => return Some((Kind::Tok(TokenType::String), j + 1)),
                '\\' => {
                    if j + 1 < n && s[j + 1] != '\n' {
                        j += 2;
                    } else {
                        break;
                    }
                }
                _ => j += 1,
            }
        }
    }
    let single = match c {
        ',' => Some(TokenType::Comma),
        ';' => Some(TokenType::Semicolon),
        ':' => Some(TokenType::Colon),
        '(' => Some(TokenType::LParen),
        ')' => Some(TokenType::RParen),
        '[' => Some(TokenType::LBracket),
        ']' => Some(TokenType::RBracket),
        '{' => Some(TokenType::LBrace),
        '}' => Some(TokenType::RBrace),
        '+' => Some(TokenType::Plus),
        '-' => Some(TokenType::Minus),
        _ => None,
    };
    if let Some(t) = single {
        return Some((Kind::Tok(t), i + 1));
    }
    // WHITESPACE  [ \t\r\n]+
    if matches!(c, ' ' | '\t' | '\r' | '\n') {
        let mut j = i + 1;
        while j < n && matches!(s[j], ' ' | '\t' | '\r' | '\n') {
            j += 1;
        }
        return Some((Kind::Skip, j));
    }
    None
}

/// `PTXLexer(source).tokenize()`.
pub fn tokenize(source: &str) -> Vec<Token> {
    let s: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut line = 1usize;
    let mut line_start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let Some((kind, end)) = match_at(&s, i) else {
            i += 1;
            continue;
        };
        let col = i - line_start + 1;
        match kind {
            Kind::Skip => {
                let newlines = s[i..end].iter().filter(|&&c| c == '\n').count();
                if newlines > 0 {
                    line += newlines;
                    let last_nl = (i..end).rev().find(|&k| s[k] == '\n').expect("newline");
                    line_start = last_nl + 1;
                }
            }
            Kind::Tok(ty) => {
                tokens.push(Token {
                    ty,
                    value: s[i..end].iter().collect(),
                    line,
                    column: col,
                });
            }
        }
        i = end;
    }
    tokens.push(Token {
        ty: TokenType::Eof,
        value: String::new(),
        line,
        column: 1,
    });
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<(TokenType, String)> {
        tokenize(src).into_iter().map(|t| (t.ty, t.value)).collect()
    }

    #[test]
    fn first_alternative_wins() {
        // `+8` lexes as one NUMBER, so `[%rd1+8]` is a parse error in Python.
        let k = kinds("[%rd1+8]");
        assert_eq!(k[1], (TokenType::Identifier, "%rd1".into()));
        assert_eq!(k[2], (TokenType::Number, "+8".into()));
        // `12e+x` -> FLOAT `12`, then identifier `e`, PLUS, identifier `x`.
        let k = kinds("12e+x");
        assert_eq!(k[0], (TokenType::Number, "12".into()));
        assert_eq!(k[1], (TokenType::Identifier, "e".into()));
        // `.5` is a directive.
        assert_eq!(kinds(".5")[0], (TokenType::Directive, ".5".into()));
        assert_eq!(kinds("%r<10>")[0], (TokenType::Identifier, "%r<10>".into()));
        assert_eq!(
            kinds("0f3F800000")[0],
            (TokenType::Number, "0f3F800000".into())
        );
    }

    #[test]
    fn columns_and_lines() {
        let t = tokenize("a\n  /* x\n */ b");
        assert_eq!((t[1].line, t[1].column), (3, 5));
    }
}
