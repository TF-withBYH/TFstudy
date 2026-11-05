//! 진단 DB(DID 정의) — 사람이 손으로 쓰는 JSON5 파일의 자료구조와 해석기.
//!
//! 파일 I/O는 [`super::db_loader`]가 하고, 여기는 **문자열 → [`DidDb`]** 변환만 한다
//! (`fw/hex.rs`와 `fw/loader.rs`의 관계와 같다).
//!
//! # `#[derive(Deserialize)]`를 쓰지 않는 이유
//! 이 파일은 툴 없이 사람이 쓴다. 그래서 요구가 둘인데 derive는 둘 다 못 한다.
//! 1. **오타 하나가 파일 전체를 날리면 안 된다** — 그 DID만 버리고 나머지 200개는 살려야 한다.
//!    derive는 문서를 통째로 역직렬화하므로 중간에서 실패하면 전부 잃는다.
//! 2. **모르는 키를 알려 줘야 한다** — `facter: 0.5`라고 쓰면 `deny_unknown_fields` 없이는 조용히
//!    무시되고, 넣으면 그 순간 1번과 충돌한다. 어느 쪽이든 "왜 스케일이 안 먹지"로만 보인다.
//!
//! 그래서 JSON5를 [`serde_json::Value`] 트리로만 받고, 이 모듈이 직접 순회하며 경로
//! (`dids[3].fields[1]`)를 붙인 경고를 모은다.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde_json::{Map, Value};

use super::error::UdsError;

/// 이 도구가 읽는 스키마 버전.
pub const SUPPORTED_VERSION: u64 = 1;

/// 원시값 → 이름 표 (`enums` 또는 필드의 `values`).
pub type ValueTable = BTreeMap<i64, String>;

/// 여러 바이트짜리 정수를 읽는 순서.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Endian {
    /// UDS의 기본. 사양서에 특별한 말이 없으면 이쪽이다.
    #[default]
    Big,
    Little,
}

/// 필드가 담고 있는 값의 성격.
///
/// `u8`/`u16`/`bits`처럼 **비트 수만 다른 것들은 하나로 합쳤다** — 해석기 분기가 타입 수만큼
/// 늘어나는 것을 막으려는 것으로, 비트 수는 [`FieldDef::bit_len`]이 들고 있다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueKind {
    /// 부호 없는 정수.
    Uint,
    /// 부호 있는 정수 (2의 보수, `bit_len`에서 부호 확장).
    Int,
    /// 문자열.
    Ascii,
    /// 해석하지 않고 hex로 보여줄 바이트 열.
    Hex,
}

/// 필드(시그널) 하나의 정의.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDef {
    pub name: String,
    pub kind: ValueKind,
    /// DID 데이터 시작점 기준 **비트** 오프셋.
    pub bit_at: usize,
    /// 비트 길이. `None`이면 "남은 전부"(가변) — 그 DID의 마지막 필드에만 올 수 있다.
    pub bit_len: Option<usize>,
    pub endian: Endian,
    /// 물리값 = raw × `factor` + `offset`.
    pub factor: f64,
    pub offset: f64,
    /// 소수 자릿수. `None`이면 `factor`를 보고 정한다.
    pub digits: Option<usize>,
    pub unit: Option<String>,
    /// 값 표. `enums` 참조는 여러 필드가 같은 표를 공유하므로 [`Arc`]로 든다.
    pub values: Option<Arc<ValueTable>>,
    /// 파싱은 하되 화면에는 띄우지 않는다 (예약 비트 등).
    pub hide: bool,
}

impl FieldDef {
    /// 이 필드가 끝나는 비트 위치. 가변이면 `None`.
    pub fn bit_end(&self) -> Option<usize> {
        self.bit_len.map(|len| self.bit_at + len)
    }
}

/// DID 하나의 정의.
#[derive(Debug, Clone, PartialEq)]
pub struct DidDef {
    pub did: u16,
    pub name: Option<String>,
    pub note: Option<String>,
    pub fields: Vec<FieldDef>,
    /// 이 DID가 차지하는 총 바이트 수.
    ///
    /// **`None`은 "가변"이다.** 0x22는 한 응답에 DID를 여러 개 담을 수 있어
    /// (`62 DID1 data1 DID2 data2 …`) 길이를 모르면 다음 DID가 어디서 시작하는지 알 수 없다.
    /// 그래서 가변 DID는 **응답의 마지막 항목일 때만** 해석된다.
    pub len: Option<usize>,
}

impl DidDef {
    /// 화면에 쓸 이름. 이름을 안 적었으면 `DID F190`.
    pub fn display_name(&self) -> String {
        match &self.name {
            Some(name) => name.clone(),
            None => format!("DID {:04X}", self.did),
        }
    }
}

/// 로드된 진단 DB.
#[derive(Debug, Clone, Default)]
pub struct DidDb {
    name: Option<String>,
    dids: BTreeMap<u16, DidDef>,
    warnings: Vec<String>,
}

impl DidDb {
    /// JSON5(또는 JSON) 텍스트를 해석한다.
    ///
    /// **문법이 깨졌을 때만 `Err`다.** 항목 하나가 잘못된 것은 그 DID만 버리고 경고로 남긴다
    /// ([`warnings`](Self::warnings)).
    pub fn parse(text: &str) -> Result<Self, UdsError> {
        let root: Value = json5::from_str(text).map_err(|err| UdsError::DbSyntax(err.to_string()))?;
        let obj = root
            .as_object()
            .ok_or_else(|| UdsError::DbSchema("최상위가 `{ … }` 객체여야 합니다".to_owned()))?;

        let mut ctx = Ctx::default();

        // 버전이 없으면 현재 버전으로 본다 — 손으로 쓰는 파일에 의례적인 줄을 강요하지 않는다.
        if let Some(value) = obj.get("version") {
            let found = as_u64(value).ok_or_else(|| UdsError::DbSchema("`version`은 정수여야 합니다".to_owned()))?;
            if found != SUPPORTED_VERSION {
                return Err(UdsError::DbVersion {
                    found,
                    supported: SUPPORTED_VERSION,
                });
            }
        }

        ctx.check_keys("", obj, ROOT_KEYS);

        let enums = match obj.get("enums") {
            Some(value) => parse_enums(value, &mut ctx),
            None => HashMap::new(),
        };

        let dids_value = obj
            .get("dids")
            .ok_or_else(|| UdsError::DbSchema("`dids` 배열이 없습니다".to_owned()))?;
        let list = dids_value
            .as_array()
            .ok_or_else(|| UdsError::DbSchema("`dids`는 배열이어야 합니다".to_owned()))?;

        let mut dids: BTreeMap<u16, DidDef> = BTreeMap::new();
        for (index, item) in list.iter().enumerate() {
            let path = format!("dids[{index}]");
            match parse_did(item, &enums, &path, &mut ctx) {
                Ok(def) => {
                    // 먼저 쓴 것이 이긴다. 어느 쪽이 살아남았는지 경고에 적어야 사람이 지울 수 있다.
                    if let Some(previous) = dids.get(&def.did) {
                        ctx.warn(
                            &path,
                            format!(
                                "DID {:04X}가 중복입니다 — 먼저 나온 정의(`{}`)를 씁니다",
                                def.did,
                                previous.display_name()
                            ),
                        );
                    } else {
                        dids.insert(def.did, def);
                    }
                }
                Err(reason) => ctx.warn(&path, format!("이 DID를 건너뜁니다 — {reason}")),
            }
        }

        Ok(Self {
            name: obj.get("name").and_then(|v| v.as_str()).map(str::to_owned),
            dids,
            warnings: ctx.warnings,
        })
    }

    /// DB 이름(파일의 `name`).
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// 정의된 DID 개수.
    pub fn len(&self) -> usize {
        self.dids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dids.is_empty()
    }

    /// 해석은 됐지만 사람이 고쳐야 할 것들. 비어 있으면 파일이 깨끗하다는 뜻이다.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn get(&self, did: u16) -> Option<&DidDef> {
        self.dids.get(&did)
    }

    /// DID 오름차순 순회.
    pub fn iter(&self) -> impl Iterator<Item = &DidDef> {
        self.dids.values()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 아래부터는 트리 순회 도우미
// ─────────────────────────────────────────────────────────────────────────────

/// 최상위에서 받아들이는 키.
const ROOT_KEYS: &[&str] = &["version", "name", "note", "enums", "dids"];
/// DID 항목에서 받아들이는 키 (뒤쪽은 `fields`를 생략했을 때의 인라인 필드 키).
const DID_KEYS: &[&str] = &[
    "did", "name", "note", "len", "fields", "type", "byte", "bits", "endian", "factor", "offset", "unit", "digits",
    "enum", "values", "hide",
];
/// 필드 항목에서 받아들이는 키.
const FIELD_KEYS: &[&str] = &[
    "name", "type", "byte", "len", "bits", "endian", "factor", "offset", "unit", "digits", "enum", "values", "hide",
];

/// 경로를 달고 다니는 경고 수집기.
#[derive(Default)]
struct Ctx {
    warnings: Vec<String>,
}

impl Ctx {
    fn warn(&mut self, path: &str, message: impl std::fmt::Display) {
        if path.is_empty() {
            self.warnings.push(message.to_string());
        } else {
            self.warnings.push(format!("{path}: {message}"));
        }
    }

    /// 모르는 키를 경고로 남긴다. `_`로 시작하는 키는 사람이 의도적으로 남긴 메모로 보고 넘긴다.
    fn check_keys(&mut self, path: &str, obj: &Map<String, Value>, allowed: &[&str]) {
        for key in obj.keys() {
            if key.starts_with('_') || allowed.contains(&key.as_str()) {
                continue;
            }
            self.warn(path, format!("모르는 키 `{key}` — 무시했습니다"));
        }
    }
}

/// JSON5는 모든 숫자를 f64로 넘긴다. 정수로 쓸 수 있을 때만 받는다.
fn as_u64(value: &Value) -> Option<u64> {
    if let Some(n) = value.as_u64() {
        return Some(n);
    }
    let f = value.as_f64()?;
    if f.fract() == 0.0 && f >= 0.0 && f <= u64::MAX as f64 {
        Some(f as u64)
    } else {
        None
    }
}

fn as_i64(value: &Value) -> Option<i64> {
    if let Some(n) = value.as_i64() {
        return Some(n);
    }
    let f = value.as_f64()?;
    if f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
        Some(f as i64)
    } else {
        None
    }
}

/// `"0x1A"` / `"1A"`(hex 가정) / `"26"`(10진수) 중 무엇으로 읽을지는 호출부가 정한다.
fn parse_int_literal(text: &str, bare_is_hex: bool) -> Option<i64> {
    let text = text.trim();
    let (sign, body) = match text.strip_prefix('-') {
        Some(rest) => (-1i64, rest.trim()),
        None => (1i64, text),
    };
    let magnitude = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()?
    } else if bare_is_hex {
        i64::from_str_radix(body, 16).ok()?
    } else {
        body.parse::<i64>().ok()?
    };
    Some(sign * magnitude)
}

fn get_str(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("`{key}`는 문자열이어야 합니다")),
    }
}

fn get_usize(obj: &Map<String, Value>, key: &str) -> Result<Option<usize>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let n = as_u64(value).ok_or_else(|| format!("`{key}`는 0 이상의 정수여야 합니다"))?;
            Ok(Some(n as usize))
        }
    }
}

fn get_f64(obj: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let n = value.as_f64().ok_or_else(|| format!("`{key}`는 숫자여야 합니다"))?;
            Ok(Some(n))
        }
    }
}

fn get_bool(obj: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(format!("`{key}`는 true/false여야 합니다")),
    }
}

/// `did` 값. **숫자는 쓴 그대로**(`0xF190`도 `61840`도 된다), **문자열은 언제나 16진수**다
/// (`"F190"`, `"0xF190"`) — 진단 문서가 DID를 10진수로 적는 일이 없기 때문이다.
fn parse_did_number(value: Option<&Value>) -> Result<u16, String> {
    let value = value.ok_or_else(|| "`did`가 없습니다".to_owned())?;
    let number = match value {
        Value::String(text) => parse_int_literal(text, true)
            .ok_or_else(|| format!("`did`를 16진수로 읽을 수 없습니다: \"{text}\" (예: \"F190\" 또는 \"0xF190\")"))?,
        other => as_i64(other).ok_or_else(|| "`did`는 정수여야 합니다".to_owned())?,
    };
    u16::try_from(number).map_err(|_| format!("`did`가 2바이트 범위를 벗어납니다: {number}"))
}

fn parse_enums(value: &Value, ctx: &mut Ctx) -> HashMap<String, Arc<ValueTable>> {
    let mut out = HashMap::new();
    let Some(obj) = value.as_object() else {
        ctx.warn("enums", "객체여야 합니다 — 값 표를 모두 무시했습니다");
        return out;
    };
    for (name, table_value) in obj {
        let path = format!("enums.{name}");
        match parse_value_table(table_value, &path, ctx) {
            Some(table) => {
                out.insert(name.clone(), Arc::new(table));
            }
            None => ctx.warn(&path, "값 표를 읽지 못해 무시했습니다"),
        }
    }
    out
}

/// `{ "0": "꺼짐", "0x0F": "미확정" }`. 키는 **10진수가 기본이고 hex는 `0x`를 붙인다** —
/// `"10"`이 10인지 16인지 헷갈리지 않게 하려는 것이다.
fn parse_value_table(value: &Value, path: &str, ctx: &mut Ctx) -> Option<ValueTable> {
    let obj = value.as_object()?;
    let mut table = ValueTable::new();
    for (key, label) in obj {
        let Some(raw) = parse_int_literal(key, false) else {
            ctx.warn(path, format!("값 표의 키 `{key}`를 숫자로 읽을 수 없어 건너뜁니다"));
            continue;
        };
        let Some(text) = label.as_str() else {
            ctx.warn(path, format!("값 표의 `{key}` 항목이 문자열이 아니라 건너뜁니다"));
            continue;
        };
        table.insert(raw, text.to_owned());
    }
    Some(table)
}

fn parse_did(
    value: &Value,
    enums: &HashMap<String, Arc<ValueTable>>,
    path: &str,
    ctx: &mut Ctx,
) -> Result<DidDef, String> {
    let obj = value.as_object().ok_or_else(|| "객체여야 합니다".to_owned())?;
    let did = parse_did_number(obj.get("did"))?;
    let name = get_str(obj, "name")?;
    let note = get_str(obj, "note")?;

    let (fields, declared_len) = if let Some(fields_value) = obj.get("fields") {
        ctx.check_keys(path, obj, DID_KEYS);
        for key in ["type", "bits", "factor", "enum", "values"] {
            if obj.contains_key(key) {
                ctx.warn(path, format!("`fields`가 있으면 `{key}`는 무시됩니다"));
            }
        }
        let list = fields_value
            .as_array()
            .ok_or_else(|| "`fields`는 배열이어야 합니다".to_owned())?;
        (parse_fields(list, enums, path, ctx)?, get_usize(obj, "len")?)
    } else {
        // 인라인 단일 필드: `{ did: 0xF190, name: "VIN", type: "ascii" }`
        ctx.check_keys(path, obj, DID_KEYS);
        let default_name = name.clone().unwrap_or_else(|| format!("DID {did:04X}"));
        let mut cursor = 0usize;
        let field = parse_field(obj, path, ctx, &mut cursor, enums, Some(default_name))?;
        // 인라인일 때 `len`은 곧 필드 길이라 따로 볼 것이 없다.
        (vec![field], None)
    };

    if fields.is_empty() {
        return Err("필드가 하나도 없습니다".to_owned());
    }

    let len = resolve_len(&fields, declared_len, path, ctx);
    Ok(DidDef {
        did,
        name,
        note,
        fields,
        len,
    })
}

fn parse_fields(
    list: &[Value],
    enums: &HashMap<String, Arc<ValueTable>>,
    path: &str,
    ctx: &mut Ctx,
) -> Result<Vec<FieldDef>, String> {
    let mut fields: Vec<FieldDef> = Vec::with_capacity(list.len());
    let mut cursor = 0usize;
    for (index, item) in list.iter().enumerate() {
        let field_path = format!("{path}.fields[{index}]");
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`fields[{index}]`가 객체가 아닙니다"))?;

        // 가변 필드는 "남은 전부"를 먹는다. 뒤에 뭔가 더 있으면 겹칠 수밖에 없으므로 막는다.
        if fields.last().is_some_and(|last| last.bit_len.is_none()) {
            return Err(format!(
                "`{}`은(는) 길이가 정해지지 않아 마지막 필드여야 합니다 (뒤에 `fields[{index}]`가 있습니다). \
                 `len`을 적어 주세요",
                fields.last().expect("바로 위에서 확인했다").name
            ));
        }

        let field = parse_field(obj, &field_path, ctx, &mut cursor, enums, None)
            .map_err(|reason| format!("`fields[{index}]` — {reason}"))?;
        fields.push(field);
    }
    Ok(fields)
}

fn parse_field(
    obj: &Map<String, Value>,
    path: &str,
    ctx: &mut Ctx,
    cursor: &mut usize,
    enums: &HashMap<String, Arc<ValueTable>>,
    default_name: Option<String>,
) -> Result<FieldDef, String> {
    if default_name.is_none() {
        ctx.check_keys(path, obj, FIELD_KEYS);
    }

    let name = match (get_str(obj, "name")?, default_name) {
        (Some(name), _) => name,
        (None, Some(fallback)) => fallback,
        (None, None) => return Err("`name`이 없습니다".to_owned()),
    };

    let type_text = get_str(obj, "type")?.ok_or_else(|| "`type`이 없습니다".to_owned())?;
    let (kind, type_bits) = parse_type(&type_text)?;

    // 위치: `byte`를 적으면 그 자리로 점프하고, 아니면 앞 필드 바로 뒤에 이어 붙는다.
    let bit_at = match get_usize(obj, "byte")? {
        Some(byte) => byte * 8,
        None => *cursor,
    };

    let bit_len = resolve_bit_len(obj, kind, type_bits, &type_text)?;
    if let Some(len) = bit_len {
        if len == 0 {
            return Err(format!("`{name}`의 길이가 0입니다"));
        }
    }

    let endian = match get_str(obj, "endian")?.as_deref() {
        None => Endian::Big,
        Some("big") => Endian::Big,
        Some("little") => Endian::Little,
        Some(other) => return Err(format!("`endian`은 \"big\" 또는 \"little\"이어야 합니다: \"{other}\"")),
    };
    if endian == Endian::Little && (bit_at % 8 != 0 || bit_len.is_none_or(|len| len % 8 != 0)) {
        return Err(format!(
            "`{name}`은(는) 바이트 경계에 맞지 않아 `endian: \"little\"`을 쓸 수 없습니다"
        ));
    }
    // 바이트 열은 바이트 경계에서 시작해야 한다. 정수/비트는 어디서 시작하든 읽을 수 있다.
    if matches!(kind, ValueKind::Ascii | ValueKind::Hex) && bit_at % 8 != 0 {
        return Err(format!("`{name}`({type_text})은(는) 바이트 경계에서 시작해야 합니다"));
    }

    let values = resolve_values(obj, path, ctx, enums, kind, &type_text);

    let field = FieldDef {
        name,
        kind,
        bit_at,
        bit_len,
        endian,
        factor: get_f64(obj, "factor")?.unwrap_or(1.0),
        offset: get_f64(obj, "offset")?.unwrap_or(0.0),
        digits: get_usize(obj, "digits")?,
        unit: get_str(obj, "unit")?,
        values,
        hide: get_bool(obj, "hide")?.unwrap_or(false),
    };

    *cursor = field.bit_end().unwrap_or(usize::MAX);
    Ok(field)
}

/// 타입 이름 → (성격, 기본 비트 수). 비트 수가 `None`이면 다른 키에서 정해야 한다.
fn parse_type(text: &str) -> Result<(ValueKind, Option<usize>), String> {
    let parsed = match text {
        "u8" => (ValueKind::Uint, Some(8)),
        "u16" => (ValueKind::Uint, Some(16)),
        "u24" => (ValueKind::Uint, Some(24)),
        "u32" => (ValueKind::Uint, Some(32)),
        "i8" => (ValueKind::Int, Some(8)),
        "i16" => (ValueKind::Int, Some(16)),
        "i24" => (ValueKind::Int, Some(24)),
        "i32" => (ValueKind::Int, Some(32)),
        "bool" => (ValueKind::Uint, Some(1)),
        // 길이를 다른 키에서 받는 것들
        "bits" => (ValueKind::Uint, None),
        "ascii" => (ValueKind::Ascii, None),
        "hex" | "bytes" => (ValueKind::Hex, None),
        other => {
            return Err(format!(
                "모르는 `type`입니다: \"{other}\" (u8/u16/u24/u32, i8/i16/i24/i32, bool, bits, ascii, hex)"
            ))
        }
    };
    Ok(parsed)
}

fn resolve_bit_len(
    obj: &Map<String, Value>,
    kind: ValueKind,
    type_bits: Option<usize>,
    type_text: &str,
) -> Result<Option<usize>, String> {
    if let Some(bits) = type_bits {
        if obj.contains_key("bits") || obj.contains_key("len") {
            return Err(format!(
                "`{type_text}`은(는) 길이가 정해져 있어 `bits`/`len`을 쓸 수 없습니다"
            ));
        }
        return Ok(Some(bits));
    }
    match kind {
        // `bits`는 비트 수를 반드시 적어야 한다 — 생략하면 "남은 전부"인지 1비트인지 알 수 없다.
        ValueKind::Uint => {
            let bits = get_usize(obj, "bits")?.ok_or_else(|| "`bits`가 없습니다 (예: `bits: 3`)".to_owned())?;
            if bits > 64 {
                return Err(format!("`bits`는 64 이하여야 합니다: {bits}"));
            }
            Ok(Some(bits))
        }
        // ascii/hex는 `len`을 생략하면 "남은 전부"다.
        _ => Ok(get_usize(obj, "len")?.map(|len| len * 8)),
    }
}

fn resolve_values(
    obj: &Map<String, Value>,
    path: &str,
    ctx: &mut Ctx,
    enums: &HashMap<String, Arc<ValueTable>>,
    kind: ValueKind,
    type_text: &str,
) -> Option<Arc<ValueTable>> {
    let inline = obj.get("values").and_then(|value| {
        let table = parse_value_table(value, path, ctx);
        if table.is_none() {
            ctx.warn(path, "`values`는 객체여야 합니다 — 무시했습니다");
        }
        table.map(Arc::new)
    });
    let named = obj.get("enum").and_then(|value| match value.as_str() {
        Some(name) => match enums.get(name) {
            Some(table) => Some(Arc::clone(table)),
            None => {
                ctx.warn(
                    path,
                    format!("`enums`에 `{name}`이(가) 없습니다 — 값 표 없이 표시합니다"),
                );
                None
            }
        },
        None => {
            ctx.warn(path, "`enum`은 `enums`의 이름(문자열)이어야 합니다");
            None
        }
    });

    if inline.is_some() && obj.contains_key("enum") {
        ctx.warn(path, "`values`와 `enum`을 함께 썼습니다 — `values`를 씁니다");
    }
    let table = inline.or(named);
    if table.is_some() && matches!(kind, ValueKind::Ascii | ValueKind::Hex) {
        ctx.warn(path, format!("`{type_text}`에는 값 표를 적용하지 않습니다"));
        return None;
    }
    // bool은 값 표를 안 적어도 사람이 읽을 수 있어야 한다.
    if table.is_none() && type_text == "bool" {
        return Some(Arc::new(ValueTable::from([
            (0, "거짓".to_owned()),
            (1, "참".to_owned()),
        ])));
    }
    table
}

/// DID의 총 바이트 길이를 정한다.
fn resolve_len(fields: &[FieldDef], declared: Option<usize>, path: &str, ctx: &mut Ctx) -> Option<usize> {
    // 가변 필드가 하나라도 있으면 총 길이를 알 수 없다.
    if fields.iter().any(|field| field.bit_len.is_none()) {
        if let Some(len) = declared {
            ctx.warn(
                path,
                format!("길이가 정해지지 않은 필드가 있어 `len: {len}`을 쓸 수 없습니다"),
            );
        }
        return None;
    }
    let end_bits = fields.iter().filter_map(FieldDef::bit_end).max().unwrap_or(0);
    let computed = end_bits.div_ceil(8);
    match declared {
        Some(len) if len < computed => {
            // 선언 길이를 그대로 믿으면 뒤쪽 필드를 읽을 수 없게 된다. 넓은 쪽을 쓰고 알린다.
            ctx.warn(
                path,
                format!("`len: {len}`보다 필드가 더 멉니다 ({computed}바이트) — {computed}바이트로 봅니다"),
            );
            Some(computed)
        }
        Some(len) => Some(len),
        None => Some(computed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> DidDb {
        DidDb::parse(text).expect("해석에 성공해야 한다")
    }

    #[test]
    fn json5_niceties_that_people_actually_type_are_accepted() {
        // 주석 · 0x 리터럴 · 후행 쉼표 · 따옴표 없는 키 — 손으로 쓸 때 편하라고 고른 포맷이다.
        let db = parse(
            r#"{
                version: 1,
                name: "테스트",
                dids: [
                    // 부품번호
                    { did: 0xF187, name: "부품번호", type: "ascii", len: 3, },
                ],
            }"#,
        );
        assert_eq!(db.len(), 1);
        assert_eq!(db.name(), Some("테스트"));
        assert!(db.warnings().is_empty(), "경고: {:?}", db.warnings());

        let def = db.get(0xF187).expect("F187이 있어야 한다");
        assert_eq!(def.len, Some(3));
        assert_eq!(def.fields.len(), 1);
        assert_eq!(def.fields[0].name, "부품번호");
        assert_eq!(def.fields[0].kind, ValueKind::Ascii);
    }

    #[test]
    fn a_did_can_be_written_as_a_number_or_a_hex_string() {
        let db = parse(
            r#"{ dids: [
                { did: 0xF190, name: "A", type: "ascii" },
                { did: "F191", name: "B", type: "ascii" },
                { did: "0xF192", name: "C", type: "ascii" },
                { did: 61843, name: "D", type: "ascii" },
            ] }"#,
        );
        assert_eq!(db.len(), 4);
        for did in [0xF190, 0xF191, 0xF192, 0xF193] {
            assert!(db.get(did).is_some(), "{did:04X}가 있어야 한다");
        }
    }

    #[test]
    fn fields_stack_up_in_order_unless_a_byte_is_given() {
        let db = parse(
            r#"{ dids: [{ did: 0x1234, fields: [
                { name: "a", type: "u8" },
                { name: "b", type: "u16" },
                { name: "c", type: "bits", bits: 4 },
                { name: "d", type: "bits", bits: 4 },
                { name: "e", type: "hex", byte: 8, len: 2 },
            ] }] }"#,
        );
        let def = db.get(0x1234).expect("정의가 있어야 한다");
        let at: Vec<usize> = def.fields.iter().map(|f| f.bit_at).collect();
        assert_eq!(at, vec![0, 8, 24, 28, 64], "앞 필드 뒤에 이어 붙고 byte는 점프한다");
        assert_eq!(def.len, Some(10), "가장 먼 필드의 끝이 총 길이다");
    }

    #[test]
    fn a_variable_length_field_makes_the_whole_did_variable() {
        let db = parse(r#"{ dids: [{ did: 0xF190, name: "VIN", type: "ascii" }] }"#);
        assert_eq!(db.get(0xF190).expect("정의").len, None, "len 없는 ascii는 가변이다");
    }

    #[test]
    fn a_variable_field_must_be_last_or_the_did_is_dropped() {
        let db = parse(
            r#"{ dids: [{ did: 0x1234, fields: [
                { name: "a", type: "ascii" },
                { name: "b", type: "u8" },
            ] }] }"#,
        );
        assert!(db.is_empty(), "겹칠 수밖에 없으므로 이 DID는 버린다");
        assert!(
            db.warnings().iter().any(|w| w.contains("마지막 필드")),
            "경고: {:?}",
            db.warnings()
        );
    }

    #[test]
    fn one_broken_did_does_not_take_the_rest_of_the_file_down() {
        // 손으로 쓰는 파일이라 이게 가장 중요하다.
        let db = parse(
            r#"{ dids: [
                { did: 0xF187, name: "정상", type: "ascii", len: 2 },
                { did: 0x1111, name: "타입 오타", type: "u9" },
                { did: 0x2222, name: "did 없음 아님", type: "ascii", len: 1 },
                { name: "did 자체가 없음", type: "ascii" },
            ] }"#,
        );
        assert_eq!(db.len(), 2, "멀쩡한 둘은 살아남아야 한다");
        assert!(db.get(0xF187).is_some());
        assert!(db.get(0x2222).is_some());
        assert_eq!(db.warnings().len(), 2, "경고: {:?}", db.warnings());
        assert!(db.warnings().iter().any(|w| w.contains("u9")));
    }

    #[test]
    fn a_typo_in_a_key_is_reported_instead_of_being_swallowed() {
        let db = parse(r#"{ dids: [{ did: 0x1234, name: "온도", type: "u8", facter: 0.5 }] }"#);
        assert_eq!(db.len(), 1, "값은 살리되");
        assert!(
            db.warnings().iter().any(|w| w.contains("facter")),
            "오타를 짚어 줘야 한다: {:?}",
            db.warnings()
        );
        // `_`로 시작하는 키는 사람이 일부러 남긴 메모다.
        let quiet = parse(r#"{ dids: [{ did: 0x1234, type: "u8", name: "온도", _todo: "확인 필요" }] }"#);
        assert!(quiet.warnings().is_empty(), "경고: {:?}", quiet.warnings());
    }

    #[test]
    fn a_duplicate_did_keeps_the_first_definition_and_says_so() {
        let db = parse(
            r#"{ dids: [
                { did: 0xF187, name: "먼저", type: "ascii", len: 1 },
                { did: 0xF187, name: "나중", type: "ascii", len: 1 },
            ] }"#,
        );
        assert_eq!(db.len(), 1);
        assert_eq!(db.get(0xF187).expect("정의").name.as_deref(), Some("먼저"));
        assert!(db.warnings().iter().any(|w| w.contains("중복")));
    }

    #[test]
    fn a_shared_value_table_is_looked_up_by_name() {
        let db = parse(
            r#"{
                enums: { OnOff: { "0": "꺼짐", "1": "켜짐" }, Gear: { "0x0F": "미확정" } },
                dids: [{ did: 0x1234, fields: [
                    { name: "펌프", type: "bits", bits: 1, enum: "OnOff" },
                    { name: "기어", type: "bits", bits: 7, enum: "Gear" },
                ] }],
            }"#,
        );
        let def = db.get(0x1234).expect("정의");
        let pump = def.fields[0].values.as_ref().expect("값 표가 붙어야 한다");
        assert_eq!(pump.get(&1).map(String::as_str), Some("켜짐"));
        let gear = def.fields[1].values.as_ref().expect("값 표가 붙어야 한다");
        assert_eq!(
            gear.get(&15).map(String::as_str),
            Some("미확정"),
            "0x 접두어는 16진수다"
        );
    }

    #[test]
    fn a_missing_enum_reference_warns_but_keeps_the_field() {
        let db = parse(r#"{ dids: [{ did: 0x1234, name: "x", type: "u8", enum: "없는표" }] }"#);
        assert_eq!(db.len(), 1);
        assert!(db.get(0x1234).expect("정의").fields[0].values.is_none());
        assert!(db.warnings().iter().any(|w| w.contains("없는표")));
    }

    #[test]
    fn bool_reads_as_words_without_a_value_table() {
        let db = parse(r#"{ dids: [{ did: 0x1234, name: "플래그", type: "bool" }] }"#);
        let field = &db.get(0x1234).expect("정의").fields[0];
        assert_eq!(field.bit_len, Some(1));
        assert_eq!(
            field.values.as_ref().and_then(|t| t.get(&1)).map(String::as_str),
            Some("참")
        );
    }

    #[test]
    fn a_declared_len_never_hides_a_field_that_reaches_past_it() {
        let db = parse(
            r#"{ dids: [{ did: 0x1234, len: 2, fields: [
                { name: "a", type: "u8" },
                { name: "b", type: "u32" },
            ] }] }"#,
        );
        assert_eq!(db.get(0x1234).expect("정의").len, Some(5), "넓은 쪽을 쓴다");
        assert!(db.warnings().iter().any(|w| w.contains("len: 2")));
    }

    #[test]
    fn broken_syntax_fails_the_whole_file_with_a_location() {
        let err = DidDb::parse("{ dids: [ { did: } ] }").expect_err("문법 오류여야 한다");
        assert!(matches!(err, UdsError::DbSyntax(_)), "{err}");
    }

    #[test]
    fn an_unsupported_version_is_refused_outright() {
        let err = DidDb::parse(r#"{ version: 99, dids: [] }"#).expect_err("버전 오류여야 한다");
        assert_eq!(
            err,
            UdsError::DbVersion {
                found: 99,
                supported: SUPPORTED_VERSION
            }
        );
    }

    /// 문서에 실린 예시가 실제로 깨끗하게 읽히는지 확인한다. 예시가 썩으면 이 기능을 처음 쓰는
    /// 사람이 가장 먼저 밟는다.
    #[test]
    fn the_example_file_shipped_with_the_docs_loads_without_a_single_warning() {
        let db = parse(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/test_data/diag_db.example.json5"
        )));
        assert!(db.warnings().is_empty(), "예시 파일 경고: {:?}", db.warnings());
        assert_eq!(db.len(), 7);
        assert_eq!(db.get(0xF190).expect("VIN").len, None, "len 없는 ascii는 가변이다");
        assert_eq!(db.get(0x1234).expect("냉각 상태").len, Some(11));
    }

    #[test]
    fn plain_json_is_read_by_the_same_parser() {
        // JSON ⊂ JSON5. 확장자가 .json이어도 그대로 읽힌다.
        let db = parse(r#"{"version": 1, "dids": [{"did": "F190", "name": "VIN", "type": "ascii"}]}"#);
        assert_eq!(db.len(), 1);
    }
}
