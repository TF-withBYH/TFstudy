//! A2L이 **배열 원소**를 적는 표기를 ELF 심볼 경로(`[n]`)로 옮긴다.
//!
//! # 왜 필요한가
//! A2L 도구는 배열 원소를 `MATRIX_DIM`으로 선언하는 대신, 원소마다 객체를 만들고
//! 이름이나 `SYMBOL_LINK`에 첨자를 적는 경우가 있다. 문제는 그 표기가 툴마다 다르다는 것이다:
//!
//! ```text
//! teststruct.arr[1]     ← 표준적인 C 표기. sym이 이미 안다
//! teststruct.arr._1_    ← 점 + 밑줄 (실제 파일에서 흔히 보이는 형태)
//! teststruct.arr_1_     ← 이름에 붙은 밑줄
//! teststruct.arr1       ← 밑줄 없이 끝자리 숫자
//! ```
//!
//! `sym`은 A2L을 모르는 계층이라(`src/sym`은 `.`과 `[n]`만 안다) 이 관례를 거기 넣지 않는다.
//! 그래서 `a2l` 쪽에 두고, `update::plan`이 심볼을 찾을 때만 거쳐 간다.
//!
//! # 두 함수를 가른 이유
//! [`underscore_form`]은 A2L 도구가 만든 **명시적** 표기다. 변환 결과가 실패해도
//! "배열이 아니다 / 범위를 넘는다"처럼 사람에게 쓸모 있는 이유가 나오므로, 호출부가 그 오류를
//! 채택할 수 있다.
//!
//! [`bare_digits_form`]은 다르다 — `arr2`가 정말 **이름**일 수도 있다(`teststruct2` 같은 심볼이
//! 실제로 있다). 그래서 이것은 **마지막 수단**이며, 호출부는 **성공했을 때만** 채택해야 한다.
//! 실패를 채택하면 오타 하나가 "배열 범위 초과"라는 그럴듯한 거짓말로 바뀐다.

/// 세그먼트가 `_N_` 하나뿐인 형태(`arr._1_`)에서 N을 꺼낸다.
///
/// 앞 세그먼트에 `[N]`을 붙이는 데 쓰므로, 앞이 없으면 호출부가 변환을 포기한다.
fn bare_index(segment: &str) -> Option<u64> {
    let digits = segment.strip_prefix('_')?.strip_suffix('_')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// 이름에 붙은 밑줄 표기(`arr_1_`)를 `(base, index)`로 가른다.
///
/// `__1_`처럼 base가 밑줄뿐이면 변환하지 않는다 — 실제로 그런 이름의 심볼이 있을 수 있다.
fn attached_index(segment: &str) -> Option<(&str, u64)> {
    let core = segment.strip_suffix('_')?;
    let (base, digits) = core.rsplit_once('_')?;
    if base.is_empty() || !base.chars().any(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((base, digits.parse().ok()?))
}

/// 밑줄 없이 끝자리 숫자만 붙은 형태(`arr2`).
///
/// `arr_1`(밑줄 하나)처럼 **이름의 일부일 수 있는** 꼴은 건드리지 않는다.
fn trailing_digits(segment: &str) -> Option<(&str, u64)> {
    let end = segment.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    if end == segment.len() {
        return None;
    }
    let (base, digits) = segment.split_at(end);
    if base.is_empty() || base.ends_with('_') || !base.chars().any(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    Some((base, digits.parse().ok()?))
}

/// A2L이 배열 원소를 **밑줄로** 적은 표기를 `[n]`으로 옮긴다.
///
/// ```text
/// teststruct.arr._1_     → teststruct.arr[1]
/// teststruct.arr_1_      → teststruct.arr[1]
/// teststruct.arr_1_.b    → teststruct.arr[1].b
/// ```
///
/// 변환할 것이 없으면 `None`이다 — 호출부가 같은 경로를 다시 조회하지 않게 하기 위해서다.
pub(crate) fn underscore_form(path: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut changed = false;

    for segment in path.split('.') {
        if let Some(index) = bare_index(segment) {
            // `arr._1_` — 앞 세그먼트에 첨자를 붙인다. 앞이 없으면 뜻이 서지 않는다.
            let last = parts.last_mut()?;
            last.push_str(&format!("[{index}]"));
            changed = true;
            continue;
        }
        if let Some((base, index)) = attached_index(segment) {
            parts.push(format!("{base}[{index}]"));
            changed = true;
            continue;
        }
        parts.push(segment.to_owned());
    }

    changed.then(|| parts.join("."))
}

/// 밑줄 없이 끝자리 숫자만 붙은 표기를 `[n]`으로 옮긴다. **마지막 수단**이다.
///
/// ```text
/// teststruct.arr2  → teststruct.arr[2]
/// teststruct2      → teststruct[2]   ⚠️ 이름일 수 있다 — 정확 매칭이 먼저다
/// ```
///
/// 그래서 호출부는 원문 조회가 실패한 뒤, **이 변환이 성공했을 때만** 결과를 쓴다.
pub(crate) fn bare_digits_form(path: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut changed = false;

    for segment in path.split('.') {
        if let Some((base, index)) = trailing_digits(segment) {
            parts.push(format!("{base}[{index}]"));
            changed = true;
        } else {
            parts.push(segment.to_owned());
        }
    }

    changed.then(|| parts.join("."))
}

/// 해석기가 **첫 세그먼트를 루트로 보는** 경로에서 루트를 떼어 낸다.
///
/// ```text
/// teststruct.arr[1]                  → arr[1]
/// teststruct2.testfield[1].arr[2]    → testfield[1].arr[2]
/// arr[1]                             → [1]
/// teststruct                         → ""
/// ```
///
/// 화면의 상태 배지가 `배열 arr[1]`처럼 **멤버 경로와 첨자를 함께** 보여 주는 데 쓴다.
/// 이 함수는 **첨자가 실제로 적용된 경로**(`ResolvedSymbol::index_depth > 0` 또는
/// `IndexOutOfRange`)에만 쓴다 — 그때는 exact-root 빠른 경로가 아니었으므로
/// "첫 세그먼트 = 루트"가 보장된다(빠른 경로는 깊이를 0으로 돌려준다).
pub(crate) fn relative_to_root(path: &str) -> String {
    let start = path.find(['.', '[']).unwrap_or(path.len());
    match path.as_bytes().get(start) {
        Some(b'.') => path[start + 1..].to_owned(),
        Some(b'[') => path[start..].to_owned(),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dotted_underscore_index_is_attached_to_the_previous_segment() {
        assert_eq!(
            underscore_form("teststruct.arr._1_").as_deref(),
            Some("teststruct.arr[1]")
        );
        // 중첩: 구조체 배열의 원소 안 멤버까지 이어진다.
        assert_eq!(
            underscore_form("teststruct2.testfield._1_.arr._2_").as_deref(),
            Some("teststruct2.testfield[1].arr[2]")
        );
    }

    #[test]
    fn an_underscore_suffix_is_split_into_base_and_index() {
        assert_eq!(
            underscore_form("teststruct.arr_1_").as_deref(),
            Some("teststruct.arr[1]")
        );
        assert_eq!(
            underscore_form("teststruct.arr_1_.b").as_deref(),
            Some("teststruct.arr[1].b")
        );
    }

    #[test]
    fn a_bare_trailing_digit_becomes_an_index() {
        assert_eq!(
            bare_digits_form("teststruct.arr2").as_deref(),
            Some("teststruct.arr[2]")
        );
        assert_eq!(bare_digits_form("teststruct2").as_deref(), Some("teststruct[2]"));
    }

    /// 이름의 일부일 수 있는 꼴은 건드리지 않는다 — 이 함수들이 만드는 주소는
    /// "지어낸 값"이 되면 안 된다.
    #[test]
    fn names_that_only_look_like_indices_are_left_alone() {
        assert_eq!(bare_digits_form("arr_1"), None);
        assert_eq!(bare_digits_form("_123"), None);
        assert_eq!(bare_digits_form("123"), None);
        assert_eq!(bare_digits_form("arr2b"), None);
        assert_eq!(underscore_form("__1_"), None);
        assert_eq!(underscore_form("arr_"), None);
        assert_eq!(underscore_form("_1_"), None); // 앞 세그먼트가 없다
        assert_eq!(underscore_form("teststruct.arr"), None);
    }

    #[test]
    fn the_badge_path_drops_only_the_root_segment() {
        assert_eq!(relative_to_root("teststruct.arr[1]"), "arr[1]");
        assert_eq!(
            relative_to_root("teststruct2.testfield[1].arr[2]"),
            "testfield[1].arr[2]"
        );
        // 전역 배열은 루트가 곧 이름이라 첨자만 남는다.
        assert_eq!(relative_to_root("arr[1]"), "[1]");
        assert_eq!(relative_to_root("teststruct"), "");
    }
}
