//! A2L 객체의 ECU 주소를 ELF 심볼로 맞춘다.
//!
//! # 계산과 반영이 나뉘어 있다
//! [`plan`]이 "무엇을 어떻게 바꿀지"를 목록([`UpdatePlan`])으로 만들고, [`apply`]가 그 목록을
//! 반영한다. 나눈 이유는 셋이다:
//! 1. 사람이 표에서 확인한 **바로 그 목록**이 적용돼야 한다.
//! 2. 화면이 매 프레임 다시 계산하면 안 된다 — A2L 객체는 수만 개가 흔하다.
//! 3. 저장하지 않고 **대조만** 하는 것이 그 자체로 쓸모 있다 (빌드가 A2L과 맞는지 보는 일).
//!
//! # 갱신하는 자리
//! | 블록 | 필드 | 비고 |
//! |---|---|---|
//! | `CHARACTERISTIC` | `address` | 필수 필드라 항상 있다 |
//! | `AXIS_PTS` | `address` | 필수 |
//! | `BLOB` | `start_address` | A2L 1.70+ |
//! | `INSTANCE` | `start_address` | A2L 1.70+ |
//! | `MEASUREMENT` | `ECU_ADDRESS` | **선택 블록** — 없으면 새로 만든다 |
//!
//! ⚠️ **`IF_DATA`(XCP/CANape 확장) 안의 주소는 건드리지 않는다.** 해석하려면 파일마다 다른
//! A2ML 스펙이 필요하다. 이번 범위 밖이라는 사실은 화면에 한 줄로 적는다 — 조용히 빼면
//! "갱신했는데 계측 도구가 옛 주소를 읽는" 상황을 아무도 설명하지 못한다. 이 결정이 왕복까지
//! 성립하는지는 테스트 픽스처 `test_data/TestPrj.a2l`의 MODULE 레벨 `IF_DATA XCP`(ASAM XCP
//! Part 3의 CAN transport 부분 — CAN ID 등)와 `a2l::loader`의
//! `the_xcp_if_data_survives_apply_untouched`가 지킨다.
//!
//! # ELF 없이 목록만 보기
//! [`plan`]의 심볼 표는 **`Option`**이다. `None`이면 대조를 하지 않고 A2L에 적힌 그대로를
//! 목록으로 만든다([`ItemStatus::NotCompared`]) — A2L 하나만 열어 "이 파일에 무엇이 몇 개
//! 들었는가"를 보는 일이 그 자체로 흔하기 때문이다. 이때 [`UpdateSummary::writes`]는 0이라
//! [`apply`]가 할 일도, 저장 버튼이 눌릴 일도 없다: **대조하지 않은 것을 쓰지 않는다.**
//!
//! # 배열 원소 표기
//! A2L 도구는 배열 원소를 `MATRIX_DIM` 없이 객체마다 적기도 한다. 그 표기는 툴마다 다르고
//! 우리 `sym`은 `.`과 `[n]`만 알기 때문에, [`super::symbol_path`]가 `_1_`/끝자리 숫자를
//! `[1]`로 옮긴다. **원문 그대로 먼저 찾고**(`teststruct2` 같은 이름을 지키기 위해) 실패했을
//! 때만 변환하며, 변환해서 찾았으면 [`UpdateItem::normalized`]에 남겨 화면이 보여 준다.

use std::fmt;

use a2lfile::{A2lFile, A2lObject, A2lObjectName, EcuAddress, Module, SymbolLink};

use crate::sym::table::{ResolveError, ResolvedSymbol, SymbolTable};

use super::symbol_path;

/// 주소를 가진 A2L 블록의 종류.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ObjectKind {
    Characteristic,
    Measurement,
    AxisPts,
    Blob,
    Instance,
}

impl fmt::Display for ObjectKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Characteristic => "CHARACTERISTIC",
            Self::Measurement => "MEASUREMENT",
            Self::AxisPts => "AXIS_PTS",
            Self::Blob => "BLOB",
            Self::Instance => "INSTANCE",
        };
        f.write_str(text)
    }
}

/// 이 항목을 어떻게 할 것인가.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItemStatus {
    /// 주소가 달라졌다.
    Changed { from: u32, to: u32 },
    /// 이미 맞다. 건드릴 것이 없다.
    Same(u32),
    /// 주소 항목 자체가 없던 `MEASUREMENT`. `ECU_ADDRESS`를 새로 만든다.
    Added(u32),
    /// 심볼을 찾지 못했다. **주소는 그대로 둔다** — 사유가 여기 담긴다.
    NotFound(String),
    /// 심볼 주소가 32비트를 넘는다. A2L의 주소 필드는 `ulong`(u32)이라 담을 수가 없다.
    OutOfRange(u64),
    /// **대조하지 않았다** — ELF 없이 A2L만 열어 목록을 만든 경우다.
    ///
    /// `NotFound`와 구별하는 이유는 사람이 할 일이 정반대라서다. `못 찾음`은 이름이 틀렸거나
    /// ELF가 옛것이라는 뜻이라 손을 대야 하지만, 이쪽은 **아직 아무것도 물어보지 않았다**는
    /// 뜻일 뿐이다. 둘을 같은 칸에 적으면 멀쩡한 A2L이 통째로 고장 난 것처럼 보인다.
    NotCompared,
}

impl ItemStatus {
    /// 이 항목이 파일을 바꾸는가.
    pub fn writes(&self) -> bool {
        matches!(self, Self::Changed { .. } | Self::Added(_))
    }

    /// 표의 "새 주소" 열. 바꿀 것이 없으면 `None`이다.
    pub fn new_address(&self) -> Option<u32> {
        match self {
            Self::Changed { to, .. } | Self::Added(to) => Some(*to),
            _ => None,
        }
    }

    /// 표의 "상태" 열에 그대로 쓰는 짧은 말.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Changed { .. } => "변경",
            Self::Same(_) => "동일",
            Self::Added(_) => "추가",
            Self::NotFound(_) => "못 찾음",
            Self::OutOfRange(_) => "범위 초과",
            Self::NotCompared => "대조 안 함",
        }
    }

    /// 툴팁에 붙일 자세한 사유. 없으면 빈 문자열.
    pub fn detail(&self) -> String {
        match self {
            Self::NotFound(reason) => reason.clone(),
            Self::OutOfRange(address) => {
                format!("심볼 주소 0x{address:X}는 32비트를 넘어 A2L에 담을 수 없습니다")
            }
            Self::NotCompared => "ELF를 열고 «주소 대조»를 누르면 새 주소가 채워집니다".to_owned(),
            _ => String::new(),
        }
    }
}

/// 갱신 항목 하나.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateItem {
    /// 어느 `MODULE`의 것인가. [`apply`]가 이름으로 되찾는다.
    pub module: String,
    pub kind: ObjectKind,
    /// A2L 객체 이름.
    pub name: String,
    /// 실제로 찾아본 심볼 경로. `SYMBOL_LINK`가 있으면 그쪽이다.
    pub symbol: String,
    /// `SYMBOL_LINK`의 offset. 새 주소는 `심볼 주소 + offset`이다 — 화면이 심볼 열에
    /// **0이 아닐 때만** 붙여 보여 준다(10진수, A2L 파일 표기와 같다).
    pub offset: i64,
    /// 지금 A2L에 적힌 주소. `MEASUREMENT`에 `ECU_ADDRESS`가 없으면 `None`.
    pub current: Option<u32>,
    /// A2L의 배열 원소 표기(`_1_`, 끝자리 숫자)를 `[n]`으로 옮겨 찾은 경우 그 경로.
    ///
    /// 예: `teststruct.arr._1_` → `teststruct.arr[1]`. 변환 없이 찾았으면 `None`.
    /// 화면이 툴팁에 보여 주는 근거다 — 이 해석은 우리가 만든 **추측**이므로, 사람이
    /// 저장 전에 무엇으로 읽었는지 확인할 수 있어야 한다.
    pub normalized: Option<String>,
    /// 배열 원소로 인식된 경우 **루트를 뺀** 경로(`arr[1]`, `testfield[1].arr[2]`).
    ///
    /// 화면의 상태 배지가 이걸 그대로 쓴다. `plan()`에서 한 번만 만들어 들고 다니므로
    /// 그리는 쪽은 경로를 다시 파싱하지 않는다. 배열이 아니면 `None`이다.
    pub element_path: Option<String>,
    pub status: ItemStatus,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UpdateSummary {
    pub changed: usize,
    pub same: usize,
    pub added: usize,
    pub not_found: usize,
    pub out_of_range: usize,
    /// 대조하지 않고 목록만 만든 항목 수(ELF 없이 A2L만 연 경우).
    pub not_compared: usize,
}

impl UpdateSummary {
    pub fn total(&self) -> usize {
        self.changed + self.same + self.added + self.not_found + self.out_of_range + self.not_compared
    }

    /// 실제로 파일을 바꾸는 항목 수.
    pub fn writes(&self) -> usize {
        self.changed + self.added
    }
}

/// 한 번의 대조 결과. 화면이 표로 그리고, 그대로 [`apply`]에 넘긴다.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpdatePlan {
    pub items: Vec<UpdateItem>,
    pub summary: UpdateSummary,
    /// 심볼 표와 실제로 맞춰 봤는가. `false`면 A2L에 적힌 그대로의 목록이다.
    ///
    /// 항목을 훑어 알아낼 수도 있지만(전부 `NotCompared`), 빈 A2L에서는 그 계산이
    /// "대조했다"와 "안 했다"를 구별하지 못한다. 화면이 표 머리말과 버튼 문구를 이걸로
    /// 고르므로 애매하게 두지 않는다.
    pub compared: bool,
}

/// A2L의 모든 주소 항목을 심볼 표와 대조한다. **순수 함수** — 파일도 A2L 트리도 바꾸지 않는다.
///
/// `symbols`가 `None`이면 대조하지 않고 **목록만** 만든다(모듈 머리말 §"ELF 없이 목록만 보기").
pub fn plan(a2l: &A2lFile, symbols: Option<&SymbolTable>) -> UpdatePlan {
    let mut items = Vec::new();

    for module in &a2l.project.module {
        let module_name = module.get_name().to_owned();
        collect_module(module, &module_name, symbols, &mut items);
    }

    // 종류 → 이름 순으로 정리한다. A2L 안의 순서는 툴이 쓴 대로라 사람이 훑기 어렵다.
    items.sort_by(|a, b| a.kind.cmp(&b.kind).then_with(|| a.name.cmp(&b.name)));

    let mut summary = UpdateSummary::default();
    for item in &items {
        match &item.status {
            ItemStatus::Changed { .. } => summary.changed += 1,
            ItemStatus::Same(_) => summary.same += 1,
            ItemStatus::Added(_) => summary.added += 1,
            ItemStatus::NotFound(_) => summary.not_found += 1,
            ItemStatus::OutOfRange(_) => summary.out_of_range += 1,
            ItemStatus::NotCompared => summary.not_compared += 1,
        }
    }

    UpdatePlan {
        items,
        summary,
        compared: symbols.is_some(),
    }
}

fn collect_module(module: &Module, module_name: &str, symbols: Option<&SymbolTable>, items: &mut Vec<UpdateItem>) {
    for object in &module.characteristic {
        // 가상 특성(VIRTUAL_CHARACTERISTIC)은 다른 값에서 계산되는 것이라 메모리에 없다.
        // 목록에 올리면 사람이 고칠 수 없는 "못 찾음"만 늘어난다.
        if object.virtual_characteristic.is_some() {
            continue;
        }
        items.push(build(
            module_name,
            ObjectKind::Characteristic,
            object.get_name(),
            object.symbol_link.as_ref(),
            Some(object.address),
            symbols,
        ));
    }

    for object in &module.measurement {
        if object.var_virtual.is_some() {
            continue;
        }
        items.push(build(
            module_name,
            ObjectKind::Measurement,
            object.get_name(),
            object.symbol_link.as_ref(),
            object.ecu_address.as_ref().map(|a| a.address),
            symbols,
        ));
    }

    for object in &module.axis_pts {
        items.push(build(
            module_name,
            ObjectKind::AxisPts,
            object.get_name(),
            object.symbol_link.as_ref(),
            Some(object.address),
            symbols,
        ));
    }

    for object in &module.blob {
        items.push(build(
            module_name,
            ObjectKind::Blob,
            object.get_name(),
            object.symbol_link.as_ref(),
            Some(object.start_address),
            symbols,
        ));
    }

    for object in &module.instance {
        items.push(build(
            module_name,
            ObjectKind::Instance,
            object.get_name(),
            object.symbol_link.as_ref(),
            Some(object.start_address),
            symbols,
        ));
    }
}

/// 항목 하나의 상태를 정한다.
///
/// **심볼 이름은 `SYMBOL_LINK`가 이긴다.** A2L 1.6+가 "이 객체가 가리키는 실제 심볼"을 적으라고
/// 만든 자리라, 객체 이름과 다를 때는 이쪽이 옳다. `offset`도 함께 더한다.
fn build(
    module: &str,
    kind: ObjectKind,
    name: &str,
    symbol_link: Option<&SymbolLink>,
    current: Option<u32>,
    symbols: Option<&SymbolTable>,
) -> UpdateItem {
    let (symbol, offset) = match symbol_link {
        Some(link) => (link.symbol_name.clone(), i64::from(link.offset)),
        None => (name.to_owned(), 0),
    };

    // ELF가 없으면 아무것도 묻지 않는다 — 심볼 이름과 지금 주소만 그대로 싣는다.
    let Some(symbols) = symbols else {
        return UpdateItem {
            module: module.to_owned(),
            kind,
            name: name.to_owned(),
            symbol,
            offset,
            current,
            normalized: None,
            element_path: None,
            status: ItemStatus::NotCompared,
        };
    };

    let lookup = resolve_a2l(symbols, &symbol);
    let status = match lookup.result {
        Ok(found) => {
            let address = found.address as i64 + offset;
            match u32::try_from(address.max(0) as u64) {
                Ok(new) if address >= 0 => match current {
                    Some(old) if old == new => ItemStatus::Same(old),
                    Some(old) => ItemStatus::Changed { from: old, to: new },
                    None => ItemStatus::Added(new),
                },
                // SYMBOL_LINK의 음수 offset이 주소를 0 아래로 밀었거나 32비트를 넘었다.
                _ => ItemStatus::OutOfRange(found.address),
            }
        }
        Err(err) => ItemStatus::NotFound(err.to_string()),
    };

    UpdateItem {
        module: module.to_owned(),
        kind,
        name: name.to_owned(),
        symbol,
        offset,
        current,
        normalized: lookup.normalized,
        element_path: lookup.element_path,
        status,
    }
}

/// 심볼 조회 결과와, 화면이 쓸 파생 정보.
struct SymbolLookup {
    /// 찾은 주소 또는 실패 이유.
    result: Result<ResolvedSymbol, ResolveError>,
    /// A2L 표기를 `[n]`으로 옮겨 찾은 경우 그 **전체** 경로. 툴팁용이다.
    normalized: Option<String>,
    /// 배열 원소로 인식된 경우 루트를 뺀 경로(`arr[1]`). 상태 배지용이다.
    element_path: Option<String>,
}

/// 심볼 하나를 찾는다. A2L의 배열 원소 표기를 풀어 보고, **어느 경로로 찾았는지**도 함께 준다.
///
/// 순서가 중요하다 (`symbol_path`의 머리말 참고):
///
/// 1. **A2L에 적힌 그대로** 먼저 찾는다. `teststruct2`처럼 끝자리 숫자가 **이름의 일부**인
///    심볼이 실제로 있으므로, 변환은 그다음이다. 여기서 성공하면 `normalized`는 `None`이다.
/// 2. 밑줄 표기(`_1_`)를 `[1]`로 옮겨 다시 찾는다. 실패해도 `NotAnArray`/`IndexOutOfRange`는
///    채택한다 — 무엇이 잘못됐는지가 그 오류에 담겨 있다.
/// 3. 밑줄 없는 끝자리 숫자(`arr2`)는 **성공했을 때만** 채택한다. 실패를 채택하면 오타 하나가
///    "배열 범위 초과"라는 그럴듯한 거짓말이 되고, 무엇보다 `arr2`라는 이름을 가진 심볼을
///    놓치게 만든다.
/// 4. 그래도 안 되면 1의 오류를 그대로 돌려준다(이름이 틀렸는지 ELF가 옛것인지가 남는다).
fn resolve_a2l(symbols: &SymbolTable, symbol: &str) -> SymbolLookup {
    match symbols.resolve(symbol) {
        Ok(found) => {
            let element_path = element_path_for(&found, symbol);
            SymbolLookup {
                result: Ok(found),
                normalized: None,
                element_path,
            }
        }
        Err(original_error) => {
            if let Some(alternative) = symbol_path::underscore_form(symbol) {
                match symbols.resolve(&alternative) {
                    Ok(found) => {
                        let element_path = element_path_for(&found, &alternative);
                        return SymbolLookup {
                            result: Ok(found),
                            normalized: Some(alternative),
                            element_path,
                        };
                    }
                    Err(err @ (ResolveError::NotAnArray { .. } | ResolveError::IndexOutOfRange { .. })) => {
                        // 범위를 넘은 것은 **배열로는 인식했다** — 배지를 남긴다.
                        // `NotAnArray`는 반대다(배열이 아니라고 나온 것이라 배지가 거짓말이 된다).
                        let element_path = matches!(err, ResolveError::IndexOutOfRange { .. })
                            .then(|| symbol_path::relative_to_root(&alternative));
                        return SymbolLookup {
                            result: Err(err),
                            normalized: Some(alternative),
                            element_path,
                        };
                    }
                    Err(_) => {}
                }
            }

            if let Some(alternative) = symbol_path::bare_digits_form(symbol)
                && let Ok(found) = symbols.resolve(&alternative)
            {
                let element_path = element_path_for(&found, &alternative);
                return SymbolLookup {
                    result: Ok(found),
                    normalized: Some(alternative),
                    element_path,
                };
            }

            // 직접 `[n]`으로 적혔는데 범위를 넘은 경우도 배지를 남긴다.
            let element_path = matches!(original_error, ResolveError::IndexOutOfRange { .. })
                .then(|| symbol_path::relative_to_root(symbol));
            SymbolLookup {
                result: Err(original_error),
                normalized: None,
                element_path,
            }
        }
    }
}

/// 성공한 조회가 배열 원소까지 내려갔으면 배지용 상대 경로를 만든다.
///
/// `index_depth > 0`이면 해석기가 세그먼트 파서를 실제로 탔다는 뜻이라
/// "첫 세그먼트 = 루트"가 보장된다(exact-root 빠른 경로는 깊이를 0으로 돌려준다).
fn element_path_for(found: &ResolvedSymbol, used_path: &str) -> Option<String> {
    (found.index_depth > 0).then(|| symbol_path::relative_to_root(used_path))
}

/// 계획을 A2L 트리에 반영한다. 바꾸는 것은 주소뿐이다.
///
/// ⚠️ **못 찾은 항목은 건드리지 않는다.** 0으로 덮지도, 지우지도 않는다 — 옛 주소는 최소한
/// "언젠가 맞았던 값"이지만 0으로 덮으면 되돌릴 근거가 사라진다.
///
/// 항목을 **이름으로** 되찾는 이유는 인덱스가 썩지 않게 하기 위해서다. 계획을 만든 뒤 A2L을
/// 다시 읽었다면 인덱스는 엉뚱한 객체를 가리키지만, 이름은 그렇지 않다(없으면 조용히 건너뛴다).
pub fn apply(a2l: &mut A2lFile, plan: &UpdatePlan) -> usize {
    let mut applied = 0;

    for item in &plan.items {
        let Some(new) = item.status.new_address() else { continue };
        let Some(module) = a2l.project.module.get_mut(&item.module) else {
            continue;
        };

        let done = match item.kind {
            ObjectKind::Characteristic => module.characteristic.get_mut(&item.name).map(|o| o.address = new),
            ObjectKind::AxisPts => module.axis_pts.get_mut(&item.name).map(|o| o.address = new),
            ObjectKind::Blob => module.blob.get_mut(&item.name).map(|o| o.start_address = new),
            ObjectKind::Instance => module.instance.get_mut(&item.name).map(|o| o.start_address = new),
            ObjectKind::Measurement => module
                .measurement
                .get_mut(&item.name)
                .map(|o| match &mut o.ecu_address {
                    Some(existing) => existing.address = new,
                    // `ECU_ADDRESS`가 없던 MEASUREMENT. 여기서 처음 생긴다.
                    slot @ None => *slot = Some(new_ecu_address(new)),
                }),
        };

        if done.is_some() {
            applied += 1;
        }
    }

    applied
}

/// 새 `ECU_ADDRESS` 블록을 **16진수 표기로** 만든다.
///
/// ⚠️ `EcuAddress::new`만 쓰면 `ECU_ADDRESS 1879048354`처럼 **10진수로** 썼진다.
/// 주소를 10진수로 적은 A2L은 맵 파일이나 디버거와 눈으로 대조할 수가 없고, 바로 위아래
/// 줄은 `0x...`인데 이 줄만 다른 모양이 된다. 기존 항목은 읽을 때의 표기가 `BlockInfo`에
/// 남아 그대로 따라가므로(그것이 서식 보존이다), **새로 만드는 이쪽만** 손을 대면 된다.
fn new_ecu_address(address: u32) -> EcuAddress {
    let mut block = EcuAddress::new(address);
    // `item_location`의 `(줄바꿈 오프셋, 16진수인가)` 중 뒤쪽.
    block.get_layout_mut().item_location.0.1 = true;
    block
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::sym::loader::load_blocking as load_elf;

    const TEST_ELF: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.elf");
    const TEST_A2L: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.a2l");

    fn fixtures() -> (A2lFile, SymbolTable) {
        let (a2l, _, _) = crate::a2l::loader::load_blocking(Path::new(TEST_A2L)).expect("A2L 해석 실패");
        let (symbols, _) = load_elf(Path::new(TEST_ELF)).expect("ELF 해석 실패");
        (a2l, symbols)
    }

    fn item<'a>(plan: &'a UpdatePlan, name: &str) -> &'a UpdateItem {
        plan.items
            .iter()
            .find(|i| i.name == name)
            .unwrap_or_else(|| panic!("{name} 항목이 없다"))
    }

    #[test]
    fn a_symbol_that_moved_is_reported_as_changed() {
        let (a2l, symbols) = fixtures();
        let plan = plan(&a2l, Some(&symbols));

        // 예시 A2L은 일부러 틀린 주소를 담고 있다.
        assert_eq!(
            item(&plan, "TestStruct_B").status,
            ItemStatus::Changed {
                from: 0x7000_0000,
                to: 0x7000_00A0
            }
        );
        // 이미 맞는 것은 손대지 않는다.
        assert_eq!(item(&plan, "Abc").status, ItemStatus::Same(0x7000_0098));
        assert!(plan.summary.changed > 0);
    }

    #[test]
    fn an_unresolvable_name_leaves_the_old_address_untouched() {
        let (mut a2l, symbols) = fixtures();
        let plan = plan(&a2l, Some(&symbols));
        assert!(matches!(item(&plan, "GoneVariable").status, ItemStatus::NotFound(_)));

        apply(&mut a2l, &plan);

        // 0으로 덮이지도, 지워지지도 않아야 한다.
        let module = &a2l.project.module[0];
        let gone = module.measurement.get("GoneVariable").expect("항목이 사라졌다");
        assert_eq!(gone.ecu_address.as_ref().map(|a| a.address), Some(0xDEAD_BEEF));
    }

    #[test]
    fn a_measurement_without_ecu_address_gets_one() {
        let (mut a2l, symbols) = fixtures();
        let plan = plan(&a2l, Some(&symbols));

        let added = item(&plan, "TestStruct_C");
        assert_eq!(added.current, None);
        assert_eq!(added.status, ItemStatus::Added(0x7000_00A2));

        apply(&mut a2l, &plan);
        let module = &a2l.project.module[0];
        let measurement = module.measurement.get("TestStruct_C").unwrap();
        assert_eq!(measurement.ecu_address.as_ref().map(|a| a.address), Some(0x7000_00A2));
    }

    #[test]
    fn symbol_link_wins_over_the_object_name() {
        let (a2l, symbols) = fixtures();
        let plan = plan(&a2l, Some(&symbols));

        // `LinkedName`은 A2L 이름과 심볼 이름이 다르고, SYMBOL_LINK offset이 +2다.
        let linked = item(&plan, "LinkedName");
        assert_eq!(linked.symbol, "teststruct");
        assert_eq!(linked.offset, 2);
        assert_eq!(linked.status.new_address(), Some(0x7000_009E));
        // offset 0인 SYMBOL_LINK(멤버 경로 조회)는 조용해야 한다 — 화면이 +0을 그리지 않는 근거.
        assert_eq!(item(&plan, "TestStruct_B").offset, 0);
    }

    #[test]
    fn a_virtual_characteristic_is_not_listed_at_all() {
        let (a2l, symbols) = fixtures();
        let plan = plan(&a2l, Some(&symbols));
        // 메모리에 없는 것을 "못 찾음"으로 올리면 사람이 고칠 수 없는 경고만 쌓인다.
        assert!(plan.items.iter().all(|i| i.name != "VirtualValue"));
    }

    /// ELF 없이 A2L만 열었을 때 — 대조는 하지 않되 **항목은 전부 보여야 한다.**
    #[test]
    fn without_an_elf_every_object_is_still_listed() {
        let (a2l, symbols) = fixtures();
        let listed = plan(&a2l, None);
        let compared = plan(&a2l, Some(&symbols));

        assert!(!listed.compared);
        assert!(compared.compared);
        // 대조 여부와 상관없이 목록에 오르는 항목은 같아야 한다.
        assert_eq!(listed.items.len(), compared.items.len());
        assert_eq!(listed.summary.total(), compared.summary.total());
        assert_eq!(listed.summary.not_compared, listed.items.len());

        // A2L에 적힌 주소는 그대로 실린다 — 대조하지 않았을 뿐 못 찾은 것이 아니다.
        let moved = item(&listed, "TestStruct_B");
        assert_eq!(moved.status, ItemStatus::NotCompared);
        assert_eq!(moved.current, Some(0x7000_0000));
        // SYMBOL_LINK는 대조와 무관하게 읽는다.
        assert_eq!(item(&listed, "LinkedName").symbol, "teststruct");
        // offset도 마찬가지다 — ELF 결과가 아니라 A2L 파일에 적힌 값이다.
        assert_eq!(item(&listed, "LinkedName").offset, 2);
        // ECU_ADDRESS가 없던 항목은 주소 칸이 비어 있다.
        assert_eq!(item(&listed, "TestStruct_C").current, None);
    }

    /// ⚠️ **대조하지 않은 계획은 파일을 바꾸지 않는다.** 여기가 뚫리면 ELF도 안 열고 저장한
    /// A2L이 나온다.
    #[test]
    fn an_uncompared_plan_writes_nothing() {
        let (mut a2l, _) = fixtures();
        let listed = plan(&a2l, None);

        assert_eq!(listed.summary.writes(), 0);
        assert!(listed.items.iter().all(|i| !i.status.writes()));
        assert_eq!(apply(&mut a2l, &listed), 0);

        // 트리도 그대로여야 한다.
        let module = &a2l.project.module[0];
        let b = module.measurement.get("TestStruct_B").unwrap();
        assert_eq!(b.ecu_address.as_ref().map(|a| a.address), Some(0x7000_0000));
        assert!(module.measurement.get("TestStruct_C").unwrap().ecu_address.is_none());
    }

    #[test]
    fn a_written_file_reads_back_with_the_new_addresses() {
        let (mut a2l, symbols) = fixtures();
        let first = plan(&a2l, Some(&symbols));
        let applied = apply(&mut a2l, &first);
        assert_eq!(applied, first.summary.writes());

        // 왕복: 써 낸 글자를 다시 읽어 같은 값이 나오는지.
        let text = a2l.write_to_string();
        let (reloaded, _) = a2lfile::load_from_string(&text, None, false).expect("다시 읽지 못했다");

        let second = plan(&reloaded, Some(&symbols));
        // 두 번째 대조에서는 바꿀 것이 없어야 한다(멱등). 못 찾은 것만 그대로 남는다.
        assert_eq!(second.summary.changed, 0, "두 번째 대조에 변경이 남았다");
        assert_eq!(second.summary.added, 0, "두 번째 대조에 추가가 남았다");
        assert_eq!(second.summary.not_found, first.summary.not_found);
        assert_eq!(second.summary.same, first.summary.same + first.summary.writes());
    }

    // ── 배열 원소 표기 ────────────────────────────────────────────────────────
    // `teststruct.arr`은 `unsigned int[4]`(+8, 원소 4바이트), `teststruct2.testfield`는
    // `T_TestType[2]`(+0, 원소 24바이트)다. 0-based이므로 `_1_`은 두 번째 원소다.

    #[test]
    fn an_underscore_element_notation_resolves_to_the_element_address() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct.arr._1_");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00A8);
        assert_eq!(lookup.normalized.as_deref(), Some("teststruct.arr[1]"));
        // 배지는 루트를 뺀 멤버 경로 + 첨자다 — 구조체 안의 배열이면 둘이 함께 보인다.
        assert_eq!(lookup.element_path.as_deref(), Some("arr[1]"));
    }

    #[test]
    fn an_attached_underscore_notation_resolves_the_same_way() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct.arr_3_");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00B0);
        assert_eq!(lookup.normalized.as_deref(), Some("teststruct.arr[3]"));
        assert_eq!(lookup.element_path.as_deref(), Some("arr[3]"));
    }

    /// ⚠️ `teststruct2`는 진짜 전역 구조체다. 끝자리 숫자를 먼저 인덱스로 읽으면
    /// `teststruct[2]`(=0x7000_00AC)라는 **엉뚱한 주소**가 조용히 나온다.
    #[test]
    fn an_exact_symbol_name_is_never_reread_as_an_index() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct2");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00B4);
        assert_eq!(lookup.normalized, None);
        assert_eq!(lookup.element_path, None);
    }

    #[test]
    fn a_member_with_digits_in_its_name_is_not_an_array_element() {
        // `teststruct2.testfield2`는 +48의 `int` 멤버다. `testfield[2]`가 아니다.
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct2.testfield2");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00E4);
        assert_eq!(lookup.normalized, None);
        assert_eq!(lookup.element_path, None);
    }

    #[test]
    fn a_bare_trailing_digit_is_used_only_when_the_name_itself_does_not_exist() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct.arr2");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00AC);
        assert_eq!(lookup.normalized.as_deref(), Some("teststruct.arr[2]"));
        assert_eq!(lookup.element_path.as_deref(), Some("arr[2]"));
    }

    #[test]
    fn an_element_of_a_struct_array_resolves_through_the_nested_path() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct2.testfield._1_.arr._2_");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00DC);
        assert_eq!(lookup.normalized.as_deref(), Some("teststruct2.testfield[1].arr[2]"));
        // [1]은 testfield의 첨자, [2]는 arr의 첨자다. 어느 멤버인지 경로에 그대로 남는다.
        assert_eq!(lookup.element_path.as_deref(), Some("testfield[1].arr[2]"));
    }

    /// A2L이 처음부터 `[n]`으로 적은 항목도 **배지 대상**이다. 변환은 없지만
    /// 첨자를 실제로 적용했으므로 배지가 붙어야 한다.
    #[test]
    fn a_direct_index_notation_is_also_marked_as_an_array_element() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct.arr[1]");
        assert_eq!(lookup.result.unwrap().address, 0x7000_00A8);
        assert_eq!(lookup.normalized, None);
        assert_eq!(lookup.element_path.as_deref(), Some("arr[1]"));
    }

    #[test]
    fn an_index_past_the_end_is_reported_with_a_reason() {
        let (_, symbols) = fixtures();
        // `arr`은 원소 4개다. 0-based이므로 첨자 4는 범위 밖이다.
        let lookup = resolve_a2l(&symbols, "teststruct.arr._4_");
        assert_eq!(
            lookup.result,
            Err(ResolveError::IndexOutOfRange {
                at: "teststruct.arr".to_owned(),
                index: 4,
                count: 4
            })
        );
        assert_eq!(lookup.normalized.as_deref(), Some("teststruct.arr[4]"));
        // 실패해도 "배열로 인식은 했다"는 사실은 남긴다.
        assert_eq!(lookup.element_path.as_deref(), Some("arr[4]"));
    }

    /// 배열이 아니라고 나온 것에 `배열` 배지를 붙이면 거짓말이 된다.
    #[test]
    fn a_non_array_element_notation_gets_no_badge() {
        let (_, symbols) = fixtures();
        let lookup = resolve_a2l(&symbols, "teststruct._1_");
        assert!(matches!(lookup.result, Err(ResolveError::NotAnArray { .. })));
        assert_eq!(lookup.normalized.as_deref(), Some("teststruct[1]"));
        assert_eq!(lookup.element_path, None);
    }

    /// A2L 파일에 실제로 적힌 항목이 배열 원소로 풀려야 한다 — 사용자가 넣어 둔 두 형태.
    #[test]
    fn the_shipped_array_items_are_listed_with_their_element_addresses() {
        let (a2l, symbols) = fixtures();
        let plan = plan(&a2l, Some(&symbols));

        let attached = item(&plan, "TestStruct_arr_1_");
        assert_eq!(
            attached.status,
            ItemStatus::Changed {
                from: 0x7000_0000,
                to: 0x7000_00A8
            }
        );
        assert_eq!(attached.normalized.as_deref(), Some("teststruct.arr[1]"));
        assert_eq!(attached.element_path.as_deref(), Some("arr[1]"));

        let bare = item(&plan, "TestStruct_arr2");
        assert_eq!(
            bare.status,
            ItemStatus::Changed {
                from: 0x7000_0000,
                to: 0x7000_00AC
            }
        );
        assert_eq!(bare.normalized.as_deref(), Some("teststruct.arr[2]"));
        assert_eq!(bare.element_path.as_deref(), Some("arr[2]"));

        // 구조체 일반 멤버는 배열이 아니다 — 배지가 붙으면 안 된다.
        assert_eq!(item(&plan, "TestStruct_B").element_path, None);
    }
}
