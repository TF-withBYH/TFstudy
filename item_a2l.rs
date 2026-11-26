//! **A2L 주소 갱신 화면.** ELF 하나와 A2L 하나를 열어 대조하고, 결과를 확인한 뒤 다른 이름으로
//! 저장한다.
//!
//! 해석은 전부 [`sym`](crate::sym)과 [`a2l`](crate::a2l)이 하고 여기에는 표시 규칙(색·배치·
//! 필터)만 있다 — `item_reprog_ucb`가 `ucb::decode`의 결과를 그리기만 하는 것과 같은 나눔이다.
//!
//! # 리프로그래밍 화면과 왜 나눴나
//! 굽는 이미지(HEX)와 계측용 기술 파일(A2L)은 쓰는 사람도, 보는 때도 다르다. `item_reprog`는
//! 이미 1,400줄이 넘고 이 화면과 상태를 하나도 공유하지 않는다. 파일 열기 관용구와 주소
//! 포맷터만 그쪽에서 빌려 쓴다(`pub(crate)`로 올려 둔 것들).
//!
//! # A2L 하나만 열어도 목록은 보인다
//! ELF가 없으면 대조 대신 **A2L에 적힌 그대로**를 목록으로 만든다(`update::plan(.., None)`).
//! "이 파일에 무엇이 몇 개 들었나"를 보는 일이 그 자체로 흔한데, 그때마다 아무 ELF나 열게
//! 하면 **엉뚱한 빌드로 만든 주소가 표에 뜬다.** 대조하지 않은 계획은 바꿀 것이 0건이라
//! 저장 버튼도 잠긴 채다 — 대조하지 않은 것을 쓰지 않는다.
//!
//! # 대조는 버튼을 눌렀을 때만
//! [`UpdatePlan`]을 매 프레임 다시 만들지 않는다. A2L 객체는 수만 개가 흔해서 프레임마다
//! 훑으면 화면이 멎고, 무엇보다 **사람이 표에서 확인한 목록과 저장되는 목록이 갈라진다.**
//! 로그 창 검색이 "Enter를 눌렀을 때만 실행하고 결과를 고정"하는 것과 같은 규칙이다.

use egui::{RichText, Ui};
use egui_extras::{Column, TableBuilder};

use crate::AppState;
use crate::a2l::loader::A2lLoadState;
use crate::a2l::update::{self, ItemStatus, UpdatePlan};
use crate::sym::loader::SymLoadState;
use crate::ui_layout::item_reprog::{OVERLAP_COLOR, address, file_name_of, monospace_row_height};

/// 파일 다이얼로그에 걸 확장자.
///
/// `.out`은 TI, `.axf`는 ARM(Keil/DS-5), `.abs`는 옛 툴체인이 쓰는 ELF 확장자다 —
/// 안에 든 것은 전부 ELF라 우리 파서에는 차이가 없다.
const ELF_EXTENSIONS: &[&str] = &["elf", "out", "axf", "abs"];
const A2L_EXTENSIONS: &[&str] = &["a2l"];

/// 결과 표가 쪼그라들 수 있는 하한선.
const RESULT_TABLE_MIN_HEIGHT: f32 = 160.0;

/// 화면 하나의 지역 상태. `PanelCenterState`가 소유한다.
#[derive(Default)]
pub struct A2lViewState {
    /// 마지막으로 만든 대조 결과. **버튼을 눌렀을 때만** 채워진다(모듈 머리말 참고).
    plan: Option<UpdatePlan>,
    /// **이 프레임에서 저장이 성공했다.** `save()`는 위젯 클릭 속(프레임 도중)에서 돌기
    /// 때문에 여기서 바로 `plan`을 내리면 같은 프레임의 뒷부분 — 요약·아래 표 — 이
    /// `None`을 만나 패닉한다(실제로 그렇게 터졌다). 그래서 지우는 시점을 다음 프레임
    /// 머리(`item_a2l_ui` 출입구)로 미룬다. `app_log`의 `clear_clicked` 지연 패턴과
    /// 같은 왜다.
    stale: bool,
    /// 변경/추가만 보기.
    only_writes: bool,
    /// 못 찾은 것만 보기.
    only_missing: bool,
    /// 마지막 저장 결과. 성공/실패 모두 한 줄로 남긴다.
    last_save: Option<Result<String, String>>,
    /// 필터를 통과한 항목의 인덱스. 표가 그리는 행 목록이다.
    rows: Vec<usize>,
    /// [`rows`](Self::rows)를 만들 때 걸려 있던 필터. 이것이 지금 필터와 같으면 다시 만들지 않는다.
    ///
    /// 항목 자체를 복제하지 않고 인덱스만 모으는 것도, 그 인덱스를 캐시하는 것도 같은 이유다 —
    /// A2L 객체는 수만 개가 흔해서 프레임마다 훑으면 그만큼의 비교와 할당이 초당 60번 일어난다
    /// (`ReprogState.preview_key` / `UcbViewState.report`와 같은 관용구).
    rows_key: Option<(bool, bool)>,
}

impl A2lViewState {
    /// 파일이 바뀌었으니 결과를 버린다.
    ///
    /// ⚠️ **남겨 두면 이전 ELF로 만든 계획을 새 A2L에 적용하게 된다.**
    /// `item_reprog`가 파일을 열 때 미리보기 캐시와 UCB 창을 되돌리는 것과 같은 이유다.
    fn invalidate(&mut self) {
        self.drop_applied_plan();
        self.stale = false;
        self.last_save = None;
    }

    /// 이미 반영에 쓰인 계획과 그 파생물만 내린다. 저장 결과 줄(`last_save`)은
    /// 지우지 않는다 — 방금 무슨 일이 일어났는지가 화면에 남아야 한다.
    fn drop_applied_plan(&mut self) {
        self.plan = None;
        self.rows.clear();
        self.rows_key = None;
    }

    /// 지금 필터로 그릴 행 목록을 준비한다. 이미 맞으면 아무것도 하지 않는다.
    fn ensure_rows(&mut self) {
        let key = (self.only_writes, self.only_missing);
        if self.rows_key == Some(key) {
            return;
        }
        let Some(plan) = &self.plan else { return };

        let (only_writes, only_missing) = key;
        self.rows = plan
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                let writes = item.status.writes();
                let missing = matches!(item.status, ItemStatus::NotFound(_) | ItemStatus::OutOfRange(_));
                (!only_writes || writes) && (!only_missing || missing)
            })
            .map(|(index, _)| index)
            .collect();
        self.rows_key = Some(key);
    }
}

pub fn item_a2l_ui(state: &mut A2lViewState, ui: &mut Ui, app_state: &mut AppState) {
    // ⚠️ save()가 세운 stale은 **여기서만** 옮긴다 — 표를 그리기 전이라 아래의
    // expect들이 유효하고, 내려간 뒤는 plan이 None이라는 자리표기가 이어 받는다.
    // last_save는 그대로 남아 저장 결과 한 줄이 다음 자리표기 옆에서 보인다.
    if state.stale {
        state.drop_applied_plan();
        state.stale = false;
    }

    render_elf_row(state, ui, app_state);
    render_a2l_row(state, ui, app_state);

    if app_state.can.is_running() {
        ui.label(
            RichText::new("⚠ CAN 수신 중입니다 — 파일 선택 창이 열려 있는 동안 화면이 멈춰 유실이 날 수 있습니다.")
                .small()
                .weak(),
        );
    }

    ui.separator();
    render_compare_row(state, ui, app_state);

    // ⚠️ 저장에 성공하면 save()는 다음 프레임에서 `plan`을 내린다(`A2lViewState::stale`).
    // 계획을 새로 만들기 위한 자리표기지만, 방금 저장의 결과 줄은 **여기서도** 남아야 한다 —
    // save()가 `last_save`를 지우지 않는 이유가 그것이다. 표시 모양은 `render_save_row`와
    // 같게(✔ 접두어, 오류는 빨강) 유지한다.
    if state.plan.is_none() {
        render_placeholder(ui, app_state);
        match &state.last_save {
            Some(Ok(message)) => {
                ui.add_space(4.0);
                ui.label(RichText::new(format!("✔ {message}")).small());
            }
            Some(Err(message)) => {
                ui.colored_label(ui.visuals().error_fg_color, message);
            }
            None => {}
        }
        return;
    }
    state.ensure_rows();

    // 저장 행은 **표 위에** 둔다 — TableBuilder(내부 ScrollArea)가 남은 세로 공간을 통째로
    // 차지하기 때문에 표 아래에 두면 저장 행이 패널 하단 밖으로 밀려나 아예 보이지 않는다.
    // ⚠️ `state.plan`은 표를 그리는 끝까지 불변 borrow(`state.rows`와 함께)로 쓰이므로,
    // 그 사이에 `state.last_save`를 고치는 render_save_row의 **가변 borrow**와 겹친다(E0502).
    // 요약은 블록 스코프 안에서 borrow를 끝내고, 저장 행에는 필요한 값 두 개만 미리 **복사해** 넘긴다.
    let (save_writes, save_compared) = state
        .plan
        .as_ref()
        .map_or((0, false), |p| (p.summary.writes(), p.compared));

    {
        let plan = state.plan.as_ref().expect("옵션이 None이면 위에서 return했다");
        render_summary(ui, plan);
    }
    ui.add_space(4.0);
    render_save_row(state, save_writes, save_compared, ui, app_state);
    ui.add_space(4.0);
    let plan = state.plan.as_ref().expect("옵션이 None이면 위에서 return했다");
    render_result_table(ui, plan, &state.rows);
}

// ── 파일 줄 ──────────────────────────────────────────────────────────────────

fn render_elf_row(state: &mut A2lViewState, ui: &mut Ui, app_state: &mut AppState) {
    let loading = app_state.sym.is_loading();

    ui.horizontal(|ui| {
        if ui
            .add_enabled(!loading, egui::Button::new("ELF 열기"))
            .on_hover_text("빌드 산출물 ELF (.elf/.out/.axf/.abs). 심볼과 DWARF 타입 정보를 읽습니다.")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("ELF 실행 파일", ELF_EXTENSIONS)
                .add_filter("모든 파일", &["*"])
                .pick_file()
        {
            // ⚠️ HEX와 달리 **워커 스레드로 보낸다.** DWARF 전체 순회는 `FwLoader`가 동기로
            // 읽는 근거(4MiB에 74ms)가 성립하지 않는 작업이다 (§`sym::loader` 머리말).
            app_state.sym.start(path, ui.ctx());
            state.invalidate();
        }

        match app_state.sym.state() {
            SymLoadState::Loading { path } => {
                ui.add(egui::Spinner::new());
                ui.label(format!("{} 읽는 중…", file_name_of(path)));
            }
            SymLoadState::Failed(err) => {
                ui.colored_label(ui.visuals().error_fg_color, err.to_string());
            }
            SymLoadState::Loaded => {
                if let (Some(info), Some(table)) = (app_state.sym.info(), app_state.sym.table()) {
                    let stats = *table.stats();
                    ui.label(RichText::new(&info.file_name).strong());
                    ui.label(
                        RichText::new(format!("{} · 심볼 {}개", info.summary(), table.len()))
                            .monospace()
                            .weak(),
                    );
                    // 디버그 정보가 없으면 구조체 멤버를 못 푼다 — 감추지 않고 그 자리에서 알린다.
                    if stats.has_debug_info {
                        let version = stats.dwarf_version.map_or_else(String::new, |v| format!(" {v}"));
                        ui.label(
                            RichText::new(format!("DWARF{version} · CU {}개", stats.cu_count))
                                .small()
                                .weak(),
                        );
                    } else {
                        ui.colored_label(
                            OVERLAP_COLOR,
                            RichText::new("⚠ 디버그 정보 없음 — 구조체 멤버(a.b)는 풀 수 없습니다").small(),
                        );
                    }
                }
                if ui.button("닫기").clicked() {
                    app_state.sym.clear();
                    state.invalidate();
                }
            }
            SymLoadState::Idle => {}
        }
    });
}

fn render_a2l_row(state: &mut A2lViewState, ui: &mut Ui, app_state: &mut AppState) {
    let loading = app_state.a2l.is_loading();

    ui.horizontal(|ui| {
        if ui
            .add_enabled(!loading, egui::Button::new("A2L 열기"))
            .on_hover_text("ASAM MCD-2 MC 기술 파일 (.a2l). 원본은 저장할 때도 건드리지 않습니다.")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("A2L", A2L_EXTENSIONS)
                .add_filter("모든 파일", &["*"])
                .pick_file()
        {
            app_state.a2l.start(path, ui.ctx());
            state.invalidate();
        }

        match app_state.a2l.state() {
            A2lLoadState::Loading { path } => {
                ui.add(egui::Spinner::new());
                ui.label(format!("{} 읽는 중…", file_name_of(path)));
            }
            A2lLoadState::Failed(err) => {
                ui.colored_label(ui.visuals().error_fg_color, err.to_string());
            }
            A2lLoadState::Loaded => {
                if let Some(info) = app_state.a2l.info() {
                    ui.label(RichText::new(&info.file_name).strong());
                    ui.label(RichText::new(info.summary()).monospace().weak());
                }
                let warnings = app_state.a2l.warnings();
                if !warnings.is_empty() {
                    // 목록을 툴팁에 담는다 — 화면에 펼치면 표가 밀린다. 상한을 두는 이유는
                    // 경고 수천 건짜리 파일에서 툴팁이 화면을 덮기 때문이다.
                    let preview: Vec<&str> = warnings.iter().take(10).map(String::as_str).collect();
                    let mut text = preview.join("\n");
                    if warnings.len() > preview.len() {
                        text.push_str(&format!("\n… 그 밖에 {}건", warnings.len() - preview.len()));
                    }
                    ui.colored_label(OVERLAP_COLOR, format!("⚠ 확인할 경고 {}건", warnings.len()))
                        .on_hover_text(text);
                }
                if ui.button("닫기").clicked() {
                    app_state.a2l.clear();
                    state.invalidate();
                }
            }
            A2lLoadState::Idle => {}
        }
    });
}

// ── 대조 ─────────────────────────────────────────────────────────────────────

fn render_compare_row(state: &mut A2lViewState, ui: &mut Ui, app_state: &mut AppState) {
    // **A2L 하나면 누를 수 있다.** ELF가 있으면 대조까지 하고, 없으면 목록만 만든다 —
    // 버튼 문구가 그 차이를 미리 말한다(눌러 보고 알게 하지 않는다).
    let has_a2l = app_state.a2l.file().is_some();
    let has_elf = app_state.sym.table().is_some();

    ui.horizontal(|ui| {
        let label = if has_elf {
            "↻ 주소 대조"
        } else {
            "≡ 항목 목록"
        };
        let response = ui.add_enabled(has_a2l, egui::Button::new(label));
        // **감추지 않고 잠근다.** 왜 못 누르는지가 툴팁에 나와야 한다
        // (`item_reprog::render_ucb_row`와 같은 방침).
        let response = if has_a2l {
            response.on_hover_text(if has_elf {
                "A2L의 모든 주소 항목을 ELF 심볼과 맞춰 봅니다. 파일은 아직 바뀌지 않습니다."
            } else {
                "A2L에 적힌 그대로 모든 항목을 보여 줍니다. ELF를 열면 새 주소까지 맞춰 봅니다."
            })
        } else {
            response.on_disabled_hover_text(missing_input_hint(app_state))
        };

        if response.clicked() {
            compare(state, app_state);
        }

        // 필터는 대조 결과에만 뜻이 있다 — 목록만 만든 표에서는 아예 내지 않는다.
        if state.plan.as_ref().is_some_and(|p| p.compared) {
            ui.separator();
            ui.checkbox(&mut state.only_writes, "변경만");
            ui.checkbox(&mut state.only_missing, "못 찾음만");
        }
    });
}

/// 지금 열려 있는 두 파일로 대조 결과를 만든다.
///
/// 버튼 핸들러에서 떼어 둔 이유는 둘이다: 테스트가 클릭 이벤트 없이 이 경로를 밟을 수 있고,
/// "언제 계산하는가"가 한 곳에 모여 있어야 매 프레임 도는 경로가 실수로 생기지 않는다.
fn compare(state: &mut A2lViewState, app_state: &AppState) {
    let Some(file) = app_state.a2l.file() else { return };

    // ELF가 없으면 대조하지 않고 목록만 만든다 (모듈 머리말 §"A2L 하나만 열어도 목록은 보인다").
    let plan = update::plan(file, app_state.sym.table());
    if !plan.compared {
        tracing::info!("A2L 항목 목록: {}건 — ELF가 없어 대조하지 않았습니다", plan.items.len());
        state.plan = Some(plan);
        state.last_save = None;
        // 대조 결과에만 뜻이 있는 필터다. 켜 둔 채로 목록을 만들면 표가 통째로 빈다.
        state.only_writes = false;
        state.only_missing = false;
        state.rows_key = None;
        return;
    }

    let summary = plan.summary;
    tracing::info!(
        "A2L 주소 대조: 변경 {}건 · 추가 {}건 · 동일 {}건 (전체 {}건)",
        summary.changed,
        summary.added,
        summary.same,
        summary.total()
    );
    // ⚠️ 못 찾은 것을 조용히 넘기지 않는다 — 표를 안 보고 저장하는 사람이 있기 때문이다.
    if summary.not_found > 0 {
        tracing::warn!(
            "심볼을 찾지 못한 항목 {}건 — 주소를 그대로 두었습니다",
            summary.not_found
        );
    }
    if summary.out_of_range > 0 {
        tracing::warn!(
            "주소가 32비트를 넘는 항목 {}건 — A2L의 주소 칸에 담을 수 없습니다",
            summary.out_of_range
        );
    }

    state.plan = Some(plan);
    state.last_save = None;
    // 새 계획이니 행 목록도 다시 만들게 한다 — 필터가 그대로여도 가리키는 항목이 달라졌다.
    state.rows_key = None;
}

/// 왜 버튼이 잠겨 있는지. **A2L만 있으면 열린다** — 잠기는 이유는 하나뿐이다.
fn missing_input_hint(app_state: &AppState) -> String {
    if app_state.a2l.file().is_some() {
        String::new()
    } else {
        "A2L을 먼저 여세요.".to_owned()
    }
}

fn render_placeholder(ui: &mut Ui, app_state: &AppState) {
    ui.add_space(8.0);
    ui.label("ELF와 A2L을 열고 «↻ 주소 대조»를 누르면, 바뀔 주소를 먼저 목록으로 보여 줍니다.");
    ui.label(
        RichText::new("A2L만 열면 «≡ 항목 목록»으로 파일에 적힌 그대로를 볼 수 있습니다 — 대조는 하지 않습니다.")
            .small()
            .weak(),
    );
    ui.label(
        RichText::new("원본 A2L은 어느 경우에도 덮어쓰지 않습니다 — 저장은 항상 다른 이름으로 합니다.")
            .small()
            .weak(),
    );
    if app_state.a2l.file().is_some() {
        ui.add_space(4.0);
        let ready = if app_state.sym.table().is_some() {
            "두 파일이 준비됐습니다."
        } else {
            "A2L이 준비됐습니다 — ELF 없이 목록만 볼 수 있습니다."
        };
        ui.label(RichText::new(ready).small());
    }
}

fn render_summary(ui: &mut Ui, plan: &UpdatePlan) {
    let s = plan.summary;
    // 대조하지 않은 목록에 변경 0 · 추가 0 · 동일 0을 늘어놓으면 "아무것도 안 바뀐다"로 읽힌다.
    // 실제로는 **아직 물어보지 않았다**는 뜻이라, 그 말만 한 줄로 한다.
    if !plan.compared {
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("항목 {}건", s.total())).strong());
            ui.label(
                RichText::new("· 대조하지 않았습니다 (ELF 없음)")
                    .color(OVERLAP_COLOR)
                    .small(),
            );
        });
        ui.label(
            RichText::new("ELF를 열고 «↻ 주소 대조»를 누르면 새 주소와 바뀔 항목이 채워집니다.")
                .small()
                .weak(),
        );
        return;
    }

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("변경 {}", s.changed))
                .color(OVERLAP_COLOR)
                .strong(),
        );
        ui.label("·");
        ui.label(RichText::new(format!("추가 {}", s.added)).color(OVERLAP_COLOR));
        ui.label("·");
        ui.label(RichText::new(format!("동일 {}", s.same)).weak());
        if s.not_found > 0 {
            ui.label("·");
            ui.label(RichText::new(format!("못 찾음 {}", s.not_found)).color(ui.visuals().error_fg_color));
        }
        if s.out_of_range > 0 {
            ui.label("·");
            ui.label(RichText::new(format!("범위 초과 {}", s.out_of_range)).color(ui.visuals().error_fg_color));
        }
        ui.label(RichText::new(format!("(전체 {}건)", s.total())).weak());
    });
    ui.label(
        RichText::new("※ IF_DATA(XCP) 안의 주소는 갱신하지 않습니다 — 파일마다 다른 A2ML 스펙이 필요합니다.")
            .small()
            .weak(),
    );
}

// ── 결과 표 ──────────────────────────────────────────────────────────────────

/// `rows`는 필터를 통과한 항목의 인덱스이며 [`A2lViewState::ensure_rows`]가 만들어 둔 것이다 —
/// 여기서 매 프레임 다시 거르지 않는다.
fn render_result_table(ui: &mut Ui, plan: &UpdatePlan, rows: &[usize]) {
    let row_height = monospace_row_height(ui) + 4.0;

    TableBuilder::new(ui)
        .id_salt("a2l_update_items")
        .min_scrolled_height(RESULT_TABLE_MIN_HEIGHT)
        .striped(true)
        .resizable(true)
        .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
        .columns(Column::auto(), 5)
        .column(Column::remainder())
        .header(row_height, |mut header| {
            for title in ["종류", "A2L(항목)", "A2L(SYMBOL_LINK)", "현재 주소", "새 주소", "상태"] {
                header.col(|ui| {
                    ui.label(RichText::new(title).strong());
                });
            }
        })
        .body(|body| {
            // ⚠️ 세그먼트 표(`body.row()`)와 달리 **가상 스크롤**을 쓴다. 세그먼트는 많아야
            // 수십 개지만 A2L 객체는 수만 개가 흔해서, 다 그리면 프레임이 그대로 멎는다.
            body.rows(row_height, rows.len(), |mut row| {
                let Some(item) = rows.get(row.index()).and_then(|i| plan.items.get(*i)) else {
                    return;
                };
                // 종류
                row.col(|ui| {
                    ui.label(RichText::new(item.kind.to_string()).monospace().weak());
                });
                // a2l 항목
                row.col(|ui| {
                    ui.label(RichText::new(&item.name).monospace());
                });
                // 심볼
                row.col(|ui| {
                    // 심볼 이름이 객체 이름과 다르면(SYMBOL_LINK) 눈에 띄어야 한다.
                    let text = RichText::new(&item.symbol).monospace();
                    let text = if item.symbol == item.name { text.weak() } else { text };
                    let response = ui.label(text);
                    // A2L의 배열 원소 표기(`_1_`, 끝자리 숫자)는 우리가 `[n]`으로 **해석한**
                    // 것이라, 무엇으로 읽었는지 저장 전에 확인할 수 있어야 한다.
                    if let Some(normalized) = &item.normalized {
                        response.on_hover_text(format!("A2L 표기 해석: {normalized}"));
                    }
                    // SYMBOL_LINK의 offset은 **0이 아닐 때만** 붙인다 — 이 정보를 갖는 항목은
                    // 극소수라 별도 열을 내면 대다수 행이 비어 보인다. 물들이지도 않는다 —
                    // 주황·빨강은 상태 열의 의미(변경/수정 대상)가 이미 차지하고 있다.
                    // 10진수는 A2L 파일에 `SYMBOL_LINK "…" 2`로 적힌 표기와 같다.
                    if item.offset != 0 {
                        ui.label(RichText::new(format!("{:+}", item.offset)).monospace().weak());
                    }
                });
                // 현재 주소
                row.col(|ui| {
                    let text = match item.current {
                        Some(value) => address(value),
                        None => "     —     ".to_owned(),
                    };
                    ui.label(RichText::new(text).monospace().weak());
                });
                // 새 주소
                row.col(|ui| {
                    let text = match item.status.new_address() {
                        Some(value) => address(value),
                        None => "     —     ".to_owned(),
                    };
                    ui.label(RichText::new(text).monospace().color(status_color(ui, &item.status)));
                });
                // 상태
                row.col(|ui| {
                    ui.horizontal(|ui| {
                        let label = ui.label(RichText::new(item.status.label()).color(status_color(ui, &item.status)));
                        // 사유는 툴팁에 둔다 — 열에 펼치면 긴 문장이 표를 밀어낸다.
                        let detail = item.status.detail();
                        if !detail.is_empty() {
                            label.on_hover_text(detail);
                        }
                        // 배열 원소로 해석된 항목이다. 루트를 뺀 멤버 경로 + 첨자를 함께 보여 준다
                        // (`배열 arr[1]`, 중첩이면 `배열 testfield[1].arr[2]`). plan()이 미리
                        // 만들어 둔 문자열이라 그리는 쪽은 다시 파싱하지 않는다.
                        if let Some(element) = &item.element_path {
                            let text = if element.starts_with('[') {
                                format!("배열{element}")
                            } else {
                                format!("배열 {element}")
                            };
                            ui.label(RichText::new(text).weak());
                        }
                    });
                });
            });
        });
}

/// 상태별 글자색.
///
/// `변경`/`추가`가 빨강이 아니라 주황인 것은 **오류가 아니기 때문이다** — 이 기능이 하려는 일
/// 바로 그것이다. 빨강은 사람이 손을 대야 하는 것(못 찾음·범위 초과)에만 쓴다.
/// `동일`은 아무 색도 얹지 않는다(`None`) — 대개 이쪽이 다수라, 물들이면 표가 온통 색이 된다.
fn status_color(ui: &Ui, status: &ItemStatus) -> egui::Color32 {
    match status {
        ItemStatus::Changed { .. } | ItemStatus::Added(_) => OVERLAP_COLOR,
        ItemStatus::NotFound(_) | ItemStatus::OutOfRange(_) => ui.visuals().error_fg_color,
        ItemStatus::Same(_) | ItemStatus::NotCompared => ui.visuals().weak_text_color(),
    }
}

// ── 저장 ─────────────────────────────────────────────────────────────────────

fn render_save_row(
    state: &mut A2lViewState,
    // `state.plan`에서 미리 뽑아 놓은 값 — `plan` borrow와 `last_save` 가변 borrow가 겹치지 않게 한다.
    writes: usize,
    compared: bool,
    ui: &mut Ui,
    app_state: &mut AppState,
) {
    ui.horizontal(|ui| {
        let response = ui.add_enabled(writes > 0, egui::Button::new("다른 이름으로 저장"));
        let response = if writes > 0 {
            response.on_hover_text(format!("{writes}건을 반영해 새 파일로 씁니다. 원본은 그대로 둡니다."))
        } else if compared {
            response.on_disabled_hover_text("바꿀 주소가 없습니다.")
        } else {
            response.on_disabled_hover_text("대조하지 않았습니다 — ELF를 열고 «주소 대조»를 누르세요.")
        };

        if response.clicked() {
            save(state, app_state);
        }

        // ⚠️ 대조하지 않은 목록에서는 **왜** 저장할 수 없는지가 달라진다 — "바꿀 주소가 없다"로
        // 읽히면 A2L이 이미 최신이라는 뜻이 돼 버린다.
        if writes == 0 && !compared {
            ui.label(
                RichText::new("목록만 본 상태입니다 — 저장하려면 ELF를 열고 대조하세요.")
                    .small()
                    .weak(),
            );
        }

        match &state.last_save {
            Some(Ok(message)) => {
                ui.label(RichText::new(format!("✔ {message}")).small());
            }
            Some(Err(message)) => {
                ui.colored_label(ui.visuals().error_fg_color, message);
            }
            None => {}
        }
    });
}

/// 계획을 반영해 새 파일로 쓴다.
///
/// ⚠️ **원본 경로를 기본값으로 내밀지 않는다.** 다이얼로그의 기본 이름은 `…_updated.a2l`이라
/// 실수로 Enter를 쳐도 원본을 덮지 않는다.
fn save(state: &mut A2lViewState, app_state: &mut AppState) {
    let Some(plan) = state.plan.clone() else { return };
    let Some(info) = app_state.a2l.info().cloned() else {
        return;
    };

    let suggested = info
        .path
        .file_stem()
        .map_or_else(|| "updated".to_owned(), |s| format!("{}_updated", s.to_string_lossy()));

    let mut dialog = rfd::FileDialog::new()
        .add_filter("A2L", A2L_EXTENSIONS)
        .set_file_name(format!("{suggested}.a2l"));
    if let Some(parent) = info.path.parent() {
        dialog = dialog.set_directory(parent);
    }
    let Some(path) = dialog.save_file() else { return };

    if path == info.path {
        // 사용자가 굳이 원본을 고른 경우. 막는 이유는 이 기능의 전제가 "되돌릴 근거를 남긴다"라서다.
        state.last_save = Some(Err("원본 파일에는 덮어쓰지 않습니다 — 다른 이름을 고르세요.".to_owned()));
        tracing::warn!("A2L 저장 취소: 원본과 같은 경로가 선택됐습니다 ({})", path.display());
        return;
    }

    // 배너에 날짜를 넣지 않는다 — 이 프로젝트에는 벽시계 포맷터가 없고, 그것 하나를
    // 위해 크레이트를 늘릴 일도 아니다. 정작 필요한 것은 **어느 ELF를 기준으로 갱신했는가**이고,
    // 시각은 파일 시스템의 수정 시각이 이미 답해 준다.
    let elf_name = app_state
        .sym
        .info()
        .map_or_else(|| "ELF".to_owned(), |i| i.file_name.clone());
    let banner = format!("주소 갱신: {elf_name} 기준");

    let Some(file) = app_state.a2l.file_mut() else { return };
    let applied = update::apply(file, &plan);
    let result = crate::a2l::loader::write(file, &path, Some(&banner));

    match result {
        Ok(()) => {
            let name = file_name_of(&path);
            tracing::info!("A2L 저장 완료: {} — {applied}건 갱신", path.display());
            state.last_save = Some(Ok(format!("{name} — {applied}건 갱신")));
            // 반영이 끝났으니 계획은 내려서 "다시 적용해도 전부 동일"인 버튼이 남지 않게 한다.
            // ⚠️ 그러나 **내리는 시점은 다음 프레임 머리다**(A2lViewState::stale). 위젯
            // 클릭 속에서 plan을 지우면 같은 프레임 뒷부분의 요약·표가 None을 만나 패닉한다
            // — 실제로 그렇게 터진 경로다. "`state.plan`은 표를 그리는 끝까지 Some"이라는
            // 이 화면의 불변식을 지키는 지점이 stale이다.
            // (저장 결과 줄은 지우지 않는다 — 방금 무슨 일이 일어났는지가 화면에 남아야 한다.)
            state.stale = true;
        }
        Err(err) => {
            tracing::warn!("A2L 저장 실패: {err}");
            state.last_save = Some(Err(err.to_string()));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use super::*;

    const TEST_ELF: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.elf");
    const TEST_A2L: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.a2l");

    /// 두 파일을 **실제 배선**(워커 스레드 → `poll`)으로 읽어 둔 `AppState`.
    ///
    /// 로더를 우회해 값을 밀어 넣지 않는 이유는, 이 경로가 끊겨 있으면 단위 테스트가 전부
    /// 통과해도 화면이 영영 "읽는 중…"에서 멎기 때문이다.
    fn loaded_app_state() -> crate::AppState {
        let mut app = crate::AppState::default();
        let (tx, rx) = std::sync::mpsc::channel();
        let tx_a2l = tx.clone();

        app.sym.start_with_notify(PathBuf::from(TEST_ELF), move || {
            let _ = tx.send(());
        });
        app.a2l.start_with_notify(PathBuf::from(TEST_A2L), move || {
            let _ = tx_a2l.send(());
        });

        for _ in 0..2 {
            rx.recv_timeout(Duration::from_secs(120)).expect("로딩이 끝나지 않았다");
        }
        app.sym.poll();
        app.a2l.poll();

        assert!(app.sym.table().is_some(), "ELF가 실리지 않았다: {:?}", app.sym.error());
        assert!(app.a2l.file().is_some(), "A2L이 실리지 않았다: {:?}", app.a2l.error());
        app
    }

    /// **A2L만** 실려 있는 `AppState`. ELF 없이 목록만 보는 경로가 이것이다.
    fn a2l_only_app_state() -> crate::AppState {
        let mut app = crate::AppState::default();
        let (tx, rx) = std::sync::mpsc::channel();
        app.a2l.start_with_notify(PathBuf::from(TEST_A2L), move || {
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(120)).expect("로딩이 끝나지 않았다");
        app.a2l.poll();

        assert!(app.a2l.file().is_some(), "A2L이 실리지 않았다: {:?}", app.a2l.error());
        assert!(app.sym.table().is_none(), "ELF가 실려 있으면 이 테스트가 뜻이 없다");
        app
    }

    /// 헤드리스로 몇 프레임 그리고, 그려진 글자를 모아 준다.
    ///
    /// ⚠️ `FullOutput`을 `let _ =`로 버리면 처리되지 않은 `textures_delta`에 epaint가 패닉해
    /// **테스트 프로세스가 통째로 죽는다**(egui 0.36). 반드시 도형을 꺼낸 뒤
    /// `drop_without_applying_deltas()`로 버릴 것 — `item_reprog_ucb`의 `drawn_text`와 같은 형태.
    fn drawn_text(state: &mut A2lViewState, app_state: &mut crate::AppState) -> String {
        let ctx = egui::Context::default();
        let mut text = String::new();
        // 표 폭이 첫 프레임에 수렴하지 않는다 — 같은 `Context`로 몇 번 돌려야 셀이 실제로 그려진다.
        // 세로 2400px인 이유: TestPrj.a2l에 시연용 MEASUREMENT 50건(SampleSignal001~050)이 늘어나
        // 항목이 59건이다. 가상 스크롤(`body.rows`)은 뷰포트에 들어오는 행만 그리므로, 900px
        // 화면으로는 ~35행만 그려져 `TestStruct_B` 같은 특정 행이 화면 밖으로 밀려난다.
        // 그려졌는지를 보려는 테스트의 취지를 지키려면 헤드리스 표면이 전체 행을 다 넣을 만큼 커야 한다.
        for _ in 0..4 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1400.0, 2400.0))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui: &mut egui::Ui| {
                item_a2l_ui(state, ui, app_state);
            });
            let shapes = std::mem::take(&mut output.shapes);
            output.drop_without_applying_deltas();

            text = String::new();
            for clipped in &shapes {
                collect_text(std::slice::from_ref(&clipped.shape), &mut text);
            }
        }
        text
    }

    fn collect_text(shapes: &[egui::Shape], out: &mut String) {
        for shape in shapes {
            match shape {
                egui::Shape::Text(t) => {
                    out.push_str(t.galley.text());
                    out.push('\n');
                }
                egui::Shape::Vec(inner) => collect_text(inner, out),
                _ => {}
            }
        }
    }

    /// 대조를 누르기 전에는 목록이 없어야 한다 — 매 프레임 계산하지 않는다는 규칙의 확인이다.
    #[test]
    fn nothing_is_compared_until_the_button_is_pressed() {
        let mut app = loaded_app_state();
        let mut state = A2lViewState::default();

        let text = drawn_text(&mut state, &mut app);
        assert!(state.plan.is_none(), "버튼을 누르지 않았는데 계획이 생겼다");
        assert!(text.contains("↻ 주소 대조"), "대조 버튼:\n{text}");
        assert!(text.contains("다른 이름으로"), "안내 문구:\n{text}");
        // 아직 표가 없으므로 항목 이름이 화면에 있으면 안 된다.
        assert!(
            !text.contains("TestStruct_B"),
            "누르지도 않았는데 표가 그려졌다:\n{text}"
        );
    }

    /// 사람이 봐야 하는 값이 실제로 화면에 나오는지 — 해석기 테스트가 통과해도 배선이 끊겨
    /// 있으면 표는 비어 있다.
    #[test]
    fn the_table_shows_the_new_addresses_for_the_shipped_fixtures() {
        let mut app = loaded_app_state();
        let mut state = A2lViewState::default();
        compare(&mut state, &app);

        let text = drawn_text(&mut state, &mut app);

        // 파일 줄 요약.
        assert!(text.contains("TestPrj.elf"), "ELF 이름:\n{text}");
        assert!(text.contains("TriCore"), "기계 종류:\n{text}");
        assert!(text.contains("DWARF 3"), "DWARF 버전:\n{text}");
        assert!(text.contains("TestPrj.a2l"), "A2L 이름:\n{text}");

        // 표 내용 — 구조체 멤버가 실제 주소로 풀려 나와야 한다.
        assert!(text.contains("TestStruct_B"), "항목 이름:\n{text}");
        assert!(text.contains("teststruct.b"), "심볼 경로:\n{text}");
        assert!(text.contains("7000_00A0"), "새 주소:\n{text}");
        // SYMBOL_LINK의 offset은 0이 아닐 때만 심볼 옆에 붙는다(LinkedName이 +2).
        assert!(text.contains("+2"), "SYMBOL_LINK offset 표기:\n{text}");
        assert!(!text.contains("+0"), "offset 0은 조용해야 한다:\n{text}");
        assert!(text.contains("변경"), "상태:\n{text}");
        assert!(text.contains("못 찾음"), "찾지 못한 항목도 숨기지 않는다:\n{text}");
        // 배열 원소로 해석된 항목은 상태 옆에 **멤버 경로 + 첨자**가 드러난다 — 조용히
        // 넘어가면 `arr_1_`이 `arr[1]`로 읽혔는지 저장 전에 확인할 방법이 없다.
        assert!(text.contains("배열 arr[1]"), "배열 원소 배지:\n{text}");
        assert!(text.contains("배열 arr[2]"), "배열 원소 배지:\n{text}");
        assert!(text.contains("IF_DATA"), "범위 밖이라는 안내:\n{text}");
        assert!(text.contains("다른 이름으로 저장"), "저장 버튼:\n{text}");
    }

    /// 필터는 표에 실제로 걸려야 한다.
    #[test]
    fn the_missing_filter_hides_everything_that_resolved() {
        let mut app = loaded_app_state();
        let mut state = A2lViewState::default();
        compare(&mut state, &app);

        state.only_missing = true;
        let text = drawn_text(&mut state, &mut app);

        assert!(text.contains("GoneVariable"), "못 찾은 항목은 남아야 한다:\n{text}");
        assert!(!text.contains("TestStruct_B"), "풀린 항목이 걸러지지 않았다:\n{text}");
    }

    /// 행 목록은 필터가 바뀌었을 때만 다시 만든다 — 매 프레임 수만 개를 거르지 않는다는 규칙.
    #[test]
    fn the_row_list_is_rebuilt_only_when_the_filter_changes() {
        let app = loaded_app_state();
        let mut state = A2lViewState::default();
        compare(&mut state, &app);

        // 새 계획이니 아직 행 목록은 없다.
        assert_eq!(state.rows_key, None);

        state.ensure_rows();
        let all = state.rows.len();
        assert_eq!(state.rows_key, Some((false, false)));
        assert_eq!(all, state.plan.as_ref().unwrap().items.len());

        // 필터가 그대로면 다시 만들지 않는다 — 목록을 손으로 비워 두고 확인한다.
        state.rows.clear();
        state.ensure_rows();
        assert!(state.rows.is_empty(), "필터가 같은데 다시 만들었다");

        // 필터가 바뀌면 다시 만든다.
        state.only_writes = true;
        state.ensure_rows();
        assert_eq!(state.rows_key, Some((true, false)));
        assert!(!state.rows.is_empty());
        assert!(state.rows.len() < all, "변경만 보기가 걸리지 않았다");
        assert_eq!(state.rows.len(), state.plan.as_ref().unwrap().summary.writes());
    }

    /// ⚠️ 파일을 새로 열면 계획을 버려야 한다 — 남겨 두면 **이전 ELF로 만든 목록을 새 A2L에**
    /// 적용하게 된다.
    #[test]
    fn opening_another_file_drops_the_previous_plan() {
        let app = loaded_app_state();
        let mut state = A2lViewState::default();
        compare(&mut state, &app);
        assert!(state.plan.is_some());

        state.invalidate();
        assert!(state.plan.is_none());
        assert!(state.last_save.is_none());
    }

    /// A2L 하나만 열어도 **모든 항목이 표에 나와야 한다.** 대조는 하지 않는다.
    #[test]
    fn an_a2l_alone_lists_every_object_without_comparing() {
        let mut app = a2l_only_app_state();
        let mut state = A2lViewState::default();
        compare(&mut state, &app);

        let plan = state.plan.as_ref().expect("목록이 만들어지지 않았다");
        assert!(!plan.compared);
        assert_eq!(plan.summary.writes(), 0, "대조도 안 했는데 바꿀 것이 생겼다");

        let text = drawn_text(&mut state, &mut app);

        assert!(
            text.contains("TestPrj.a2l"),
            "A2L 이름:
{text}"
        );
        // 표에 항목이 실제로 그려져야 한다 — 여기가 비면 기능 자체가 없는 것과 같다.
        assert!(
            text.contains("TestStruct_B"),
            "항목 이름:
{text}"
        );
        assert!(
            text.contains("GoneVariable"),
            "항목 이름:
{text}"
        );
        assert!(
            text.contains("teststruct"),
            "심볼 경로:
{text}"
        );
        assert!(
            text.contains("7000_0000"),
            "A2L에 적힌 현재 주소:
{text}"
        );
        assert!(
            text.contains("대조"),
            "대조하지 않았다는 안내:
{text}"
        );
        // 대조 결과에만 뜻이 있는 것들은 나오면 안 된다.
        assert!(
            !text.contains("변경만"),
            "필터가 남아 있다:
{text}"
        );
        assert!(
            !text.contains("못 찾음"),
            "묻지도 않고 못 찾았다고 한다:
{text}"
        );
    }

    /// ELF가 없을 때 버튼은 **잠기지 않고 문구가 바뀐다.**
    #[test]
    fn the_button_offers_a_plain_listing_when_no_elf_is_open() {
        let mut app = a2l_only_app_state();
        let mut state = A2lViewState::default();

        let text = drawn_text(&mut state, &mut app);
        assert!(
            text.contains("≡ 항목 목록"),
            "목록 버튼:
{text}"
        );
        // 안내문에는 «↻ 주소 대조»가 나오지만(ELF를 열면 그렇게 된다는 설명), 그것이
        // 버튼일 수는 없다 — 지금 눌리는 것은 목록 쪽 하나뿐이다.
        assert!(
            text.contains("ELF 없이 목록만"),
            "A2L만으로 무엇을 할 수 있는지 알려야 한다:
{text}"
        );
        assert_eq!(missing_input_hint(&app), "", "A2L만 있어도 눌려야 한다");

        // A2L조차 없으면 그때만 잠긴다.
        let empty = crate::AppState::default();
        assert_eq!(missing_input_hint(&empty), "A2L을 먼저 여세요.");
    }

    /// 버튼은 A2L이 없을 때만 잠긴다. **감추지 않고 잠그며**, 왜 못 누르는지를 말한다.
    #[test]
    fn the_compare_button_says_which_file_is_missing() {
        let empty = crate::AppState::default();
        assert_eq!(missing_input_hint(&empty), "A2L을 먼저 여세요.");

        let both = loaded_app_state();
        assert_eq!(missing_input_hint(&both), "");

        // 입력이 없으면 계획도 생기지 않는다(버튼이 잠겨 있어도 경로 자체가 안전해야 한다).
        let mut state = A2lViewState::default();
        compare(&mut state, &empty);
        assert!(state.plan.is_none());
    }

    /// **저장 성공의 프레임 경계.** 실물에서 패닉이 났던 경로다: `save()`의 Ok 갈래가
    /// 위젯 클릭 속(프레임 도중)에서 `plan`을 지우면, 같은 프레임의 뒷부분 — 요약·아래
    /// 표 — 이 `expect`로 None을 만나 죽는다. 그래서 `save()`는 `stale`
    /// 플래그만 세우고, 내리는 시점은 **다음 프레임 머리**다(`item_a2l_ui` 출입구).
    ///
    /// 다이얼로그(`rfd`)는 헤드리스로 누를 수 없으므로 여기서는 `save()`의 Ok 갈래가
    /// 하는 일을 그 순간의 상태로 흉내 낸다 — 이것이 `stale`의 계약 전부다.
    #[test]
    fn a_saved_plan_is_dropped_only_at_the_next_frame() {
        let mut app = loaded_app_state();
        let mut state = A2lViewState::default();
        compare(&mut state, &app);
        assert!(state.plan.is_some(), "대조가 계획을 만들지 못했다");

        // save()의 Ok 갈래가 하는 일: 결과 줄은 남기고 stale만 세운다.
        state.last_save = Some(Ok("가상 저장 — 42건 갱신".to_owned()));
        state.stale = true;

        // 프레임 머리에서 내려가는지 — 이 프레임 그리기가 패닉 없이 끝나야 한다.
        let text = drawn_text(&mut state, &mut app);
        assert!(state.plan.is_none(), "stale인데도 계획이 남아 있다");
        assert!(!state.stale, "stale을 소비하지 않았다");
        // 방금 저장한 줄은 버려진 계획과 함께 사라지면 안 된다.
        assert!(
            text.contains("가상 저장 — 42건"),
            "저장 결과 줄이 자리표기 옆에 남아야 한다:
{text}"
        );
        // 계획이 내렸으니 표가 아닌 자리표기가 그려진다.
        assert!(
            text.contains("두 파일이 준비됐습니다."),
            "계획이 없는데 자리표기가 아니다:
{text}"
        );
    }
}
