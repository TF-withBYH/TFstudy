//! ReadDataByIdentifier(0x22) 긍정 응답(`0x62`) 해석기.
//!
//! 입력이 **재조립된 PDU(`&[u8]`)뿐**이라 ISO-TP도 스레드도 모른다. 지금은 단일 프레임(SF)
//! 응답에만 물려 있지만, UDS 워커 스레드가 생겨 멀티프레임을 재조립하게 되어도 이 함수는
//! 그대로 쓰인다.

use super::db::{DidDb, DidDef, Endian, FieldDef, ValueKind, ValueTable};
use super::error::UdsError;
use super::nrc::SID_RDBI_POSITIVE;
// `format_hex`는 egui를 쓰지 않는 순수 포맷터라 여기서 불러도 UI에 묶이지 않는다.
use crate::ui_component::format_hex::hex_string;

/// 필드 하나에서 뽑아낸 값.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// 스케일이 없는 정수.
    Int(i64),
    /// `factor`/`offset`을 적용한 물리값.
    Real(f64),
    Text(String),
    Bytes(Vec<u8>),
    /// 값 표에 걸린 값. 표에 없으면 `label`이 `None`이다.
    Enum {
        raw: i64,
        label: Option<String>,
    },
}

/// 해석된 필드 하나.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedField {
    pub name: String,
    pub value: FieldValue,
    pub unit: Option<String>,
    /// 화면에 그대로 쓸 **값 부분** 문자열 (단위 포함, 이름 제외).
    ///
    /// 포맷을 파서가 쥐고 있어야 화면·툴팁·나중의 내보내기가 같은 글자를 쓴다.
    pub display: String,
}

/// 해석된 DID 하나.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedDid {
    pub did: u16,
    /// DB에 정의가 없으면 `None`.
    pub name: Option<String>,
    pub note: Option<String>,
    /// 이 DID가 차지한 원본 바이트.
    pub raw: Vec<u8>,
    pub fields: Vec<DecodedField>,
}

impl DecodedDid {
    /// 화면에 쓸 이름. 정의가 없으면 `DID F190 (정의 없음)`.
    ///
    /// [`fields`](Self::fields)에는 `hide` 필드가 애초에 들어오지 않으므로 화면은 그대로 다 그리면 된다.
    pub fn display_name(&self) -> String {
        match &self.name {
            Some(name) => name.clone(),
            None => format!("DID {:04X} (정의 없음)", self.did),
        }
    }
}

/// 해석을 중간에 멈춘 이유.
///
/// **오류가 아니라 상태다.** 앞에서 제대로 읽은 DID를 버리지 않으려는 것으로, 사람이 보고 싶은
/// 것은 대개 그 앞부분이다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// DB에 없는 DID를 만났다. 길이를 모르니 그 뒤는 경계를 찾을 수 없다.
    UnknownDid(u16),
    /// 정의된 길이만큼 데이터가 오지 않았다.
    ///
    /// 그 DID도 [`items`](RdbiResponse::items)에 들어간다 — **온 만큼은 값으로 풀린다**
    /// (바이트 나열은 잘라서, 숫자 필드는 통째로 빼고). 여기 담긴 `need`/`got`은 얼마나
    /// 모자랐는지를 화면·로그가 값 옆에 적기 위한 것이다.
    Truncated { did: u16, need: usize, got: usize },
    /// DID 번호(2바이트)를 채우지 못한 자투리가 남았다.
    PartialIdentifier,
}

impl StopReason {
    /// 화면에 쓸 한 줄.
    pub fn describe(&self) -> String {
        match self {
            Self::UnknownDid(did) => {
                format!("DID {did:04X}가 진단 DB에 없어 여기서 멈췄습니다 (길이를 알 수 없습니다)")
            }
            Self::Truncated { did, need, got } => {
                format!("DID {did:04X}는 {need}바이트여야 하는데 {got}바이트만 왔습니다")
            }
            Self::PartialIdentifier => "DID 번호를 채우지 못한 바이트가 남았습니다".to_owned(),
        }
    }
}

/// 0x62 응답 한 건의 해석 결과.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RdbiResponse {
    pub items: Vec<DecodedDid>,
    /// 해석하지 못하고 남은 바이트.
    pub trailing: Vec<u8>,
    /// 끝까지 못 간 이유. `None`이면 응답 전체를 읽었다.
    pub stop: Option<StopReason>,
}

/// `62 <DID> <데이터> [<DID> <데이터> …]`를 해석한다.
///
/// # `Err`가 되는 경우
/// **0x62 응답 자체가 아닐 때뿐이다.** 내용이 DB와 어긋나는 것은 [`RdbiResponse::stop`]으로 알린다.
pub fn parse_rdbi_response(db: &DidDb, pdu: &[u8]) -> Result<RdbiResponse, UdsError> {
    let (&sid, mut rest) = pdu.split_first().ok_or(UdsError::EmptyPdu)?;
    if sid != SID_RDBI_POSITIVE {
        return Err(UdsError::UnexpectedService {
            expected: SID_RDBI_POSITIVE,
            got: sid,
        });
    }
    if rest.len() < 2 {
        return Err(UdsError::NoIdentifier);
    }

    let mut out = RdbiResponse::default();
    while !rest.is_empty() {
        if rest.len() < 2 {
            out.trailing = rest.to_vec();
            out.stop = Some(StopReason::PartialIdentifier);
            break;
        }
        let did = u16::from_be_bytes([rest[0], rest[1]]);
        let body = &rest[2..];

        let Some(def) = db.get(did) else {
            // 길이를 모르니 여기서부터는 경계를 찾을 수 없다. 남은 전부를 원본으로 보여 준다.
            out.items.push(DecodedDid {
                did,
                name: None,
                note: None,
                raw: body.to_vec(),
                fields: Vec::new(),
            });
            out.stop = Some(StopReason::UnknownDid(did));
            break;
        };

        // 길이가 가변인 DID는 "남은 전부"를 가져간다 — 그래서 마지막 항목일 때만 뜻이 통한다.
        let want = def.len.unwrap_or(body.len());
        let taken = want.min(body.len());
        let data = &body[..taken];
        out.items.push(decode_did(def, data));

        if taken < want {
            out.stop = Some(StopReason::Truncated {
                did,
                need: want,
                got: taken,
            });
            break;
        }
        rest = &body[taken..];
    }
    Ok(out)
}

fn decode_did(def: &DidDef, data: &[u8]) -> DecodedDid {
    let mut fields = Vec::with_capacity(def.fields.len());
    for field in &def.fields {
        if field.hide {
            continue;
        }
        // 데이터를 벗어나는 필드는 `decode_field`가 판단한다 — 바이트 나열이면 온 만큼 읽고,
        // 숫자면 통째로 뺀다. 응답이 짧다는 사실 자체는 호출부가 `StopReason`으로 알고 있다.
        if let Some(decoded) = decode_field(field, data) {
            fields.push(decoded);
        }
    }
    DecodedDid {
        did: def.did,
        name: Some(def.display_name()),
        note: def.note.clone(),
        raw: data.to_vec(),
        fields,
    }
}

fn decode_field(field: &FieldDef, data: &[u8]) -> Option<DecodedField> {
    let available_bits = data.len() * 8;
    if field.bit_at >= available_bits {
        return None;
    }
    // 가변 필드는 남은 전부를 먹는다.
    let mut bit_len = field.bit_len.unwrap_or(available_bits - field.bit_at);
    if field.bit_at + bit_len > available_bits {
        match field.kind {
            // 바이트 나열(`ascii`/`hex`)은 **온 만큼** 읽는다. 앞에서부터 실제로 받은 바이트라
            // 지어낸 값이 아니고, 응답이 정의보다 짧다는 사실은 호출부가
            // [`StopReason::Truncated`]로 따로 알린다.
            ValueKind::Ascii | ValueKind::Hex => {
                bit_len = (available_bits - field.bit_at) / 8 * 8;
                if bit_len == 0 {
                    return None;
                }
            }
            // ⚠️ 숫자 필드는 그럴 수 없다 — 없는 비트를 0으로 채우면 **지어낸 값이 진짜처럼
            // 보인다**(u16의 앞 바이트만 왔는데 그럴듯한 숫자가 나온다). 통째로 뺀다.
            ValueKind::Uint | ValueKind::Int => return None,
        }
    }

    let value = match field.kind {
        ValueKind::Ascii => FieldValue::Text(ascii_text(&data[field.bit_at / 8..][..bit_len / 8])),
        ValueKind::Hex => FieldValue::Bytes(data[field.bit_at / 8..][..bit_len / 8].to_vec()),
        ValueKind::Uint | ValueKind::Int => {
            let bits = extract_bits(data, field.bit_at, bit_len, field.endian)?;
            let raw = match field.kind {
                ValueKind::Int => sign_extend(bits, bit_len),
                _ => bits as i64,
            };
            scale(field, raw)
        }
    };

    let display = render(&value, field.unit.as_deref(), digits_of(field));
    Some(DecodedField {
        name: field.name.clone(),
        value,
        unit: field.unit.clone(),
        display,
    })
}

/// 값 표가 있으면 이름표를, 없으면 `factor`/`offset`을 적용한 값을 만든다.
///
/// 값 표는 **스케일 적용 전 원시값**으로 찾는다 — 사양서의 표가 원시값 기준이기 때문이다.
fn scale(field: &FieldDef, raw: i64) -> FieldValue {
    if let Some(table) = &field.values {
        return FieldValue::Enum {
            raw,
            label: lookup(table, raw),
        };
    }
    if field.factor == 1.0 && field.offset == 0.0 {
        FieldValue::Int(raw)
    } else {
        FieldValue::Real(raw as f64 * field.factor + field.offset)
    }
}

fn lookup(table: &ValueTable, raw: i64) -> Option<String> {
    table.get(&raw).cloned()
}

/// MSB 우선으로 비트를 긁어모은다. 비트 필드가 바이트 경계를 걸쳐도 그대로 읽힌다.
fn extract_bits(data: &[u8], bit_at: usize, bit_len: usize, endian: Endian) -> Option<u64> {
    if bit_len == 0 || bit_len > 64 || bit_at + bit_len > data.len() * 8 {
        return None;
    }
    if endian == Endian::Little {
        // 바이트 정렬은 DB 해석 단계에서 이미 강제했다.
        let start = bit_at / 8;
        let bytes = data.get(start..start + bit_len / 8)?;
        return Some(bytes.iter().rev().fold(0u64, |acc, byte| (acc << 8) | u64::from(*byte)));
    }
    let mut acc = 0u64;
    for index in 0..bit_len {
        let bit = bit_at + index;
        let byte = data[bit / 8];
        let shift = 7 - (bit % 8);
        acc = (acc << 1) | u64::from((byte >> shift) & 1);
    }
    Some(acc)
}

/// 2의 보수 부호 확장.
fn sign_extend(raw: u64, bits: usize) -> i64 {
    if bits >= 64 {
        return raw as i64;
    }
    let sign_bit = 1u64 << (bits - 1);
    if raw & sign_bit == 0 {
        raw as i64
    } else {
        (raw | !((1u64 << bits) - 1)) as i64
    }
}

/// UDS 문자열은 0x00이나 공백으로 뒤를 채우는 일이 흔하다. 화면에서는 걷어 낸다.
fn ascii_text(bytes: &[u8]) -> String {
    let text: String = bytes
        .iter()
        .map(|&byte| {
            if (0x20..0x7F).contains(&byte) {
                byte as char
            } else {
                '.'
            }
        })
        .collect();
    text.trim_end_matches(['.', ' ']).to_owned()
}

/// 소수 자릿수. 안 적었으면 `factor`/`offset`이 요구하는 만큼만 쓴다
/// (factor 0.5 → 1자리, 0.25 → 2자리, 정수 → 0자리).
fn digits_of(field: &FieldDef) -> usize {
    field
        .digits
        .unwrap_or_else(|| implied_digits(field.factor).max(implied_digits(field.offset)))
}

fn implied_digits(value: f64) -> usize {
    if !value.is_finite() {
        return 0;
    }
    let text = format!("{:.6}", value.abs());
    let trimmed = text.trim_end_matches('0');
    match trimmed.split_once('.') {
        Some((_, fraction)) => fraction.len(),
        None => 0,
    }
}

fn render(value: &FieldValue, unit: Option<&str>, digits: usize) -> String {
    let body = match value {
        FieldValue::Int(number) => number.to_string(),
        FieldValue::Real(number) => format!("{number:.digits$}"),
        FieldValue::Text(text) => return text.clone(),
        FieldValue::Bytes(bytes) => return hex_string(bytes),
        FieldValue::Enum { raw, label } => match label {
            Some(label) => label.clone(),
            None => return format!("알 수 없음 (0x{raw:02X})"),
        },
    };
    match unit {
        Some(unit) => format!("{body} {unit}"),
        None => body,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db(text: &str) -> DidDb {
        let parsed = DidDb::parse(text).expect("DB 해석에 성공해야 한다");
        assert!(parsed.warnings().is_empty(), "경고: {:?}", parsed.warnings());
        parsed
    }

    fn displays(response: &RdbiResponse, item: usize) -> Vec<String> {
        response.items[item]
            .fields
            .iter()
            .map(|field| format!("{}: {}", field.name, field.display))
            .collect()
    }

    #[test]
    fn an_ascii_did_reads_back_as_text() {
        let db = db(r#"{ dids: [{ did: 0xF187, name: "부품번호", type: "ascii" }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0xF1, 0x87, b'A', b'B', b'C']).expect("해석");
        assert_eq!(response.stop, None);
        assert_eq!(displays(&response, 0), vec!["부품번호: ABC"]);
    }

    #[test]
    fn padding_bytes_do_not_leak_into_the_text() {
        let db = db(r#"{ dids: [{ did: 0xF187, name: "부품번호", type: "ascii" }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0xF1, 0x87, b'A', b'B', 0x00, 0x00]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["부품번호: AB"]);
    }

    #[test]
    fn factor_and_offset_turn_a_raw_byte_into_a_physical_value() {
        let db = db(r#"{ dids: [{ did: 0x1234, fields: [
                { name: "냉각수온", type: "u8", factor: 0.5, offset: -40, unit: "°C" },
                { name: "회전수", type: "u16", factor: 0.25, unit: "rpm", digits: 0 },
            ] }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0x78, 0x10, 0x00]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["냉각수온: 20.0 °C", "회전수: 1024 rpm"]);
    }

    #[test]
    fn bit_fields_are_read_msb_first_and_may_cross_a_byte() {
        let db = db(r#"{
                enums: { OnOff: { "0": "꺼짐", "1": "켜짐" } },
                dids: [{ did: 0x1234, fields: [
                    { name: "펌프", type: "bits", bits: 1, enum: "OnOff" },
                    { name: "모드", type: "bits", bits: 3 },
                    { name: "카운터", type: "bits", bits: 8 },
                ] }],
            }"#);
        // 1011_0110 1100_0000 → 펌프=1, 모드=011(3), 카운터=0110_1100(0x6C)
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0b1011_0110, 0b1100_0000]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["펌프: 켜짐", "모드: 3", "카운터: 108"]);
    }

    #[test]
    fn a_hidden_field_is_parsed_but_never_shown() {
        let db = db(r#"{ dids: [{ did: 0x1234, fields: [
                { name: "값", type: "bits", bits: 4 },
                { name: "예약", type: "bits", bits: 4, hide: true },
            ] }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0x5F]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["값: 5"]);
    }

    #[test]
    fn a_signed_field_goes_negative() {
        let db = db(r#"{ dids: [{ did: 0x1234, name: "보정", type: "i8", unit: "%" }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0xFF]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["보정: -1 %"]);
    }

    #[test]
    fn little_endian_flips_the_byte_order() {
        let db = db(r#"{ dids: [{ did: 0x1234, name: "카운터", type: "u16", endian: "little" }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0x34, 0x12]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["카운터: 4660"]);
    }

    #[test]
    fn a_value_outside_the_table_still_shows_its_raw_number() {
        let db = db(r#"{ dids: [{ did: 0x1234, name: "기어", type: "u8", values: { "0": "P", "1": "R" } }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0x09]).expect("해석");
        assert_eq!(displays(&response, 0), vec!["기어: 알 수 없음 (0x09)"]);
    }

    #[test]
    fn several_dids_in_one_response_are_split_by_their_defined_lengths() {
        let db = db(r#"{ dids: [
                { did: 0xF187, name: "부품번호", type: "ascii", len: 3 },
                { did: 0x1234, name: "온도", type: "u8", factor: 0.5, offset: -40, unit: "°C" },
            ] }"#);
        let pdu = [0x62, 0xF1, 0x87, b'A', b'B', b'C', 0x12, 0x34, 0x78];
        let response = parse_rdbi_response(&db, &pdu).expect("해석");
        assert_eq!(response.stop, None, "끝까지 읽어야 한다");
        assert_eq!(response.items.len(), 2);
        assert_eq!(displays(&response, 0), vec!["부품번호: ABC"]);
        assert_eq!(displays(&response, 1), vec!["온도: 20.0 °C"]);
    }

    #[test]
    fn an_unknown_did_stops_the_walk_without_losing_what_came_before() {
        let db = db(r#"{ dids: [{ did: 0xF187, name: "부품번호", type: "ascii", len: 3 }] }"#);
        let pdu = [0x62, 0xF1, 0x87, b'A', b'B', b'C', 0x99, 0x99, 0xDE, 0xAD];
        let response = parse_rdbi_response(&db, &pdu).expect("해석");
        assert_eq!(displays(&response, 0), vec!["부품번호: ABC"], "앞은 살아 있어야 한다");
        assert_eq!(response.stop, Some(StopReason::UnknownDid(0x9999)));
        assert_eq!(
            response.items[1].raw,
            vec![0xDE, 0xAD],
            "모르는 DID는 원본 hex로 남는다"
        );
        assert!(response.items[1].name.is_none());
    }

    #[test]
    fn a_short_payload_is_reported_but_the_earlier_dids_survive() {
        let db = db(r#"{ dids: [
                { did: 0xF187, name: "부품번호", type: "ascii", len: 3 },
                { did: 0x1234, name: "긴 값", type: "hex", len: 8 },
            ] }"#);
        let pdu = [0x62, 0xF1, 0x87, b'A', b'B', b'C', 0x12, 0x34, 0x01, 0x02];
        let response = parse_rdbi_response(&db, &pdu).expect("해석");
        assert_eq!(displays(&response, 0), vec!["부품번호: ABC"]);
        assert_eq!(displays(&response, 1), vec!["긴 값: 01 02"], "온 만큼은 풀어야 한다");
        assert_eq!(
            response.stop,
            Some(StopReason::Truncated {
                did: 0x1234,
                need: 8,
                got: 2
            })
        );
    }

    /// 짧게 온 응답이라도 **받은 바이트는 값이다.** 통째로 버리면 사람이 보고 싶은 앞부분까지
    /// 사라지고, 화면에는 이름만 남아 "왜 값이 안 나오지"가 된다.
    #[test]
    fn a_byte_oriented_field_reads_as_much_as_arrived() {
        let db = db(r#"{ dids: [{ did: 0xF187, name: "부품번호", type: "ascii", len: 10 }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0xF1, 0x87, b'A', b'B', b'C']).expect("해석");

        assert_eq!(displays(&response, 0), vec!["부품번호: ABC"]);
        assert_eq!(
            response.stop,
            Some(StopReason::Truncated {
                did: 0xF187,
                need: 10,
                got: 3
            }),
            "얼마나 모자랐는지는 그대로 알려야 한다"
        );
    }

    /// ⚠️ 숫자 필드는 다르다 — 없는 비트를 0으로 채우면 **지어낸 값이 진짜처럼 보인다.**
    /// u16의 앞 바이트만 왔는데 그럴듯한 숫자가 나오는 것이 가장 위험하다.
    #[test]
    fn a_number_that_did_not_fully_arrive_is_dropped_rather_than_zero_filled() {
        let db = db(r#"{ dids: [{ did: 0x1234, name: "묶음", fields: [
                { name: "앞", type: "u8" },
                { name: "뒤", type: "u16" },
            ] }] }"#);
        // `뒤`(u16)는 한 바이트만 왔다.
        let response = parse_rdbi_response(&db, &[0x62, 0x12, 0x34, 0x07, 0x08]).expect("해석");

        assert_eq!(displays(&response, 0), vec!["앞: 7"], "반만 온 u16은 빠져야 한다");
    }

    #[test]
    fn a_variable_did_that_is_not_last_swallows_the_rest() {
        // 가변 DID는 "남은 전부"를 가져간다. 이 성질을 알고 마지막에 두라는 것이 DB 문서의 규칙이다.
        let db = db(r#"{ dids: [{ did: 0xF190, name: "VIN", type: "ascii" }] }"#);
        let response = parse_rdbi_response(&db, &[0x62, 0xF1, 0x90, b'X', b'Y', 0x12, 0x34]).expect("해석");
        assert_eq!(response.items.len(), 1);
        assert_eq!(response.stop, None);
        assert_eq!(displays(&response, 0), vec!["VIN: XY.4"]);
    }

    #[test]
    fn a_response_for_another_service_is_refused() {
        let db = db(r#"{ dids: [] }"#);
        assert_eq!(
            parse_rdbi_response(&db, &[0x50, 0x03]),
            Err(UdsError::UnexpectedService {
                expected: 0x62,
                got: 0x50
            })
        );
        assert_eq!(parse_rdbi_response(&db, &[]), Err(UdsError::EmptyPdu));
        assert_eq!(parse_rdbi_response(&db, &[0x62, 0xF1]), Err(UdsError::NoIdentifier));
    }

    #[test]
    fn a_leftover_byte_after_a_did_is_flagged_instead_of_being_dropped() {
        let db = db(r#"{ dids: [{ did: 0xF187, name: "부품번호", type: "ascii", len: 3 }] }"#);
        let pdu = [0x62, 0xF1, 0x87, b'A', b'B', b'C', 0x99];
        let response = parse_rdbi_response(&db, &pdu).expect("해석");
        assert_eq!(response.stop, Some(StopReason::PartialIdentifier));
        assert_eq!(response.trailing, vec![0x99]);
    }

    /// 문서에 실린 예시 DB가 실제로 문서에 적힌 대로 값을 풀어내는지 끝까지 확인한다.
    /// 앱을 켜서 손으로 해 보는 검증(`AGENTS.md`의 가짜 ECU 왕복)과 같은 바이트를 쓴다.
    #[test]
    fn the_example_db_decodes_the_bytes_used_in_the_manual_walkthrough() {
        let db = db(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/test_data/diag_db.example.json5"
        )));

        let parts = parse_rdbi_response(&db, &[0x62, 0xF1, 0x95, b'V', b'1', b'.', b'2']).expect("해석");
        assert_eq!(displays(&parts, 0), vec!["SW 버전: V1.2"]);

        // 냉각수온 0x78 → 20.0°C, 팬 0x1000 → 1024rpm, 펌프 켜짐/서모스탯 꺼짐, 고장 코드 3바이트.
        let pdu = [
            0x62,
            0x12,
            0x34,
            0x78,
            0x10,
            0x00,
            0b1000_0000,
            0x00,
            0x00,
            0x00,
            0x00,
            0xAA,
            0xBB,
            0xCC,
        ];
        let cooling = parse_rdbi_response(&db, &pdu).expect("해석");
        assert_eq!(cooling.stop, None);
        assert_eq!(
            displays(&cooling, 0),
            vec![
                "냉각수온: 20.0 °C",
                "팬 회전수: 1024 rpm",
                "펌프: 켜짐",
                "서모스탯: 꺼짐",
                "고장 코드: AA BB CC",
            ],
            "예약 비트는 hide라 보이지 않아야 한다"
        );

        // 리틀 엔디안 DID.
        let boots = parse_rdbi_response(&db, &[0x62, 0x20, 0x01, 0x2A, 0x00, 0x00, 0x00]).expect("해석");
        assert_eq!(displays(&boots, 0), vec!["부팅 횟수: 42 회"]);
    }

    #[test]
    fn an_unknown_did_with_an_empty_db_is_not_an_error() {
        let db = DidDb::default();
        let response = parse_rdbi_response(&db, &[0x62, 0xF1, 0x90, 0x01]).expect("해석");
        assert_eq!(response.stop, Some(StopReason::UnknownDid(0xF190)));
        assert_eq!(response.items[0].display_name(), "DID F190 (정의 없음)");
    }
}
