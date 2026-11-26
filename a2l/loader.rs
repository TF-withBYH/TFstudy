//! A2L 파일 하나를 읽는 일과, 그것을 **UI 스레드 밖에서** 하기 위한 상태머신.
//! [`SymLoader`](crate::sym::loader::SymLoader)와 같은 모양이다.
//!
//! # 경고를 버리지 않는다
//! `a2lfile`은 **읽기는 성공했지만 미심쩍은 것**을 `Vec<A2lError>`로 함께 돌려준다. 그것을
//! [`warnings`](A2lLoader::warnings)에 그대로 들고 있다가 화면이 `⚠ 확인할 경고 N건`으로
//! 보여 준다 — 진단 DB(`DidDb::warnings`)와 같은 방침이다. 조용히 버리면 "이 파일 그대로
//! 믿어도 되는가"에 답할 근거가 사라진다.
//!
//! # `strict_parsing = false`인 이유
//! 켜면 대부분의 경고가 오류가 되어 **파일 전체를 못 읽는다.** A2L은 툴마다 조금씩 다르게
//! 쓰는 것이 현실이고, 우리가 하려는 일(주소 갱신)은 미심쩍은 항목 하나와 무관하게 성립한다.
//! 문제가 있다는 사실은 경고 목록으로 이미 드러난다.

use std::path::{Path, PathBuf};

use a2lfile::A2lFile;
use crossbeam_channel::{Receiver, TryRecvError, bounded};

use crate::a2l::error::A2lError;

/// 읽어 들일 A2L 크기의 상한. A2L은 텍스트라 항목 수만 개면 수십 MB가 된다.
pub const MAX_A2L_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// 파일 자체에 대한 사실. 화면 요약 줄이 그대로 보여 준다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A2lInfo {
    pub file_name: String,
    pub path: PathBuf,
    pub file_bytes: u64,
    /// `ASAP2_VERSION 1 71` → `"1.71"`. 없으면 `None`(구형 파일에는 이 블록이 없다).
    pub version: Option<String>,
    pub module_count: usize,
    /// 주소를 가진 객체 수 (CHARACTERISTIC + MEASUREMENT + AXIS_PTS + BLOB + INSTANCE).
    pub object_count: usize,
}

impl A2lInfo {
    /// `1.71 · 객체 128개` 꼴의 한 줄.
    pub fn summary(&self) -> String {
        match &self.version {
            Some(version) => format!("{version} · 객체 {}개", self.object_count),
            None => format!("객체 {}개", self.object_count),
        }
    }
}

type LoadResult = Result<(A2lFile, A2lInfo, Vec<String>), A2lError>;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum A2lLoadState {
    #[default]
    Idle,
    Loading {
        path: PathBuf,
    },
    Loaded,
    Failed(A2lError),
}

/// A2L 하나의 로딩 상태와 결과. `AppState`가 소유하고 A2L 화면이 읽는다.
#[derive(Default)]
pub struct A2lLoader {
    state: A2lLoadState,
    rx: Option<Receiver<LoadResult>>,
    file: Option<A2lFile>,
    info: Option<A2lInfo>,
    warnings: Vec<String>,
}

impl A2lLoader {
    pub fn state(&self) -> &A2lLoadState {
        &self.state
    }

    pub fn is_loading(&self) -> bool {
        matches!(self.state, A2lLoadState::Loading { .. })
    }

    pub fn file(&self) -> Option<&A2lFile> {
        self.file.as_ref()
    }

    /// 갱신을 반영할 때만 쓴다. 화면은 [`file`](Self::file)로 읽기만 한다.
    pub fn file_mut(&mut self) -> Option<&mut A2lFile> {
        self.file.as_mut()
    }

    pub fn info(&self) -> Option<&A2lInfo> {
        self.info.as_ref()
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn error(&self) -> Option<&A2lError> {
        match &self.state {
            A2lLoadState::Failed(err) => Some(err),
            _ => None,
        }
    }

    pub fn start(&mut self, path: PathBuf, ctx: &egui::Context) {
        let ctx = ctx.clone();
        self.start_with_notify(path, move || ctx.request_repaint());
    }

    /// 깨우기를 클로저로 주입하는 버전. 헤드리스 테스트용이다.
    pub fn start_with_notify(&mut self, path: PathBuf, notify: impl FnOnce() + Send + 'static) {
        if self.is_loading() {
            return;
        }

        self.file = None;
        self.info = None;
        self.warnings.clear();
        self.state = A2lLoadState::Loading { path: path.clone() };

        let (tx, rx) = bounded::<LoadResult>(1);
        let spawned = std::thread::Builder::new().name("a2l-load".to_owned()).spawn(move || {
            let result = load_blocking(&path);
            let _ = tx.send(result);
            notify();
        });

        match spawned {
            Ok(_handle) => self.rx = Some(rx),
            Err(err) => {
                self.state = A2lLoadState::Failed(A2lError::Io(format!("로딩 스레드를 시작하지 못했습니다: {err}")));
            }
        }
    }

    pub fn poll(&mut self) {
        let Some(rx) = &self.rx else { return };

        match rx.try_recv() {
            Ok(result) => {
                self.rx = None;
                self.finish(result);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.rx = None;
                self.finish(Err(A2lError::Io("로딩 스레드가 중단됐습니다".to_owned())));
            }
        }
    }

    fn finish(&mut self, result: LoadResult) {
        match result {
            Ok((file, info, warnings)) => {
                tracing::info!("A2L 로딩 완료: {} — {}", info.file_name, info.summary());
                if !warnings.is_empty() {
                    tracing::warn!("A2L 경고 {}건 — 첫 줄: {}", warnings.len(), warnings[0]);
                }
                self.file = Some(file);
                self.info = Some(info);
                self.warnings = warnings;
                self.state = A2lLoadState::Loaded;
            }
            Err(err) => {
                tracing::warn!("A2L 로딩 실패: {err}");
                self.file = None;
                self.info = None;
                self.warnings.clear();
                self.state = A2lLoadState::Failed(err);
            }
        }
    }

    pub fn clear(&mut self) {
        self.state = A2lLoadState::Idle;
        self.rx = None;
        self.file = None;
        self.info = None;
        self.warnings.clear();
    }
}

/// 파일 하나를 읽어 A2L 트리와 요약을 만든다. **블로킹**이므로 UI 스레드에서 부르지 말 것.
pub fn load_blocking(path: &Path) -> LoadResult {
    let metadata = std::fs::metadata(path).map_err(|e| A2lError::Io(e.to_string()))?;
    let file_bytes = metadata.len();
    if file_bytes > MAX_A2L_FILE_BYTES {
        return Err(A2lError::TooLarge {
            bytes: file_bytes,
            limit: MAX_A2L_FILE_BYTES,
        });
    }

    // A2ML 스펙은 넘기지 않는다 — `IF_DATA` 안은 이번 범위가 아니다(§`a2l::update`).
    // `strict_parsing = false`인 이유는 이 모듈 머리말 참고.
    let (file, messages) = a2lfile::load(path, None, false).map_err(|e| A2lError::Parse(e.to_string()))?;

    if file.project.module.is_empty() {
        return Err(A2lError::NoModule);
    }

    let info = describe(&file, path, file_bytes);
    let warnings = messages.into_iter().map(|m| m.to_string()).collect();
    Ok((file, info, warnings))
}

/// 이미 읽은 트리에서 요약을 만든다. 저장 뒤 다시 요약할 때도 쓴다.
pub fn describe(file: &A2lFile, path: &Path, file_bytes: u64) -> A2lInfo {
    let object_count = file
        .project
        .module
        .iter()
        .map(|m| m.characteristic.len() + m.measurement.len() + m.axis_pts.len() + m.blob.len() + m.instance.len())
        .sum();

    A2lInfo {
        file_name: path
            .file_name()
            .map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned()),
        path: path.to_path_buf(),
        file_bytes,
        version: file
            .asap2_version
            .as_ref()
            .map(|v| format!("{}.{}", v.version_no, v.upgrade_no)),
        module_count: file.project.module.len(),
        object_count,
    }
}

const UTF8_BOM: char = '\u{feff}';

fn strip_leading_utf8_bom(text: &str) -> &str {
    text.trim_start_matches(UTF8_BOM)
}

fn ensure_utf8_bom(text: &mut String) {
    if !text.starts_with(UTF8_BOM) {
        text.insert(0, UTF8_BOM);
    }
}

/// 갱신한 트리를 **다른 경로에** 쓴다.
///
/// ⚠️ 원본 경로를 넘기지 말 것. 화면은 `rfd::FileDialog::save_file()`로 받은 경로만 준다 —
/// 되돌릴 근거를 남기는 것이 이 기능의 전제다(§`a2l` 머리말).
pub fn write(file: &A2lFile, path: &Path, banner: Option<&str>) -> Result<(), A2lError> {
    // `a2lfile` currently returns UTF-8 without a BOM. Strip any leading BOMs from its
    // serialization first so a future version that adds one still produces exactly one BOM,
    // before the optional banner and the A2L content.
    let file_text = file.write_to_string();
    let file_text = strip_leading_utf8_bom(&file_text);

    let mut output = if let Some(banner_text) = banner {
        let mut output = format!("/* {banner_text} */");
        // Match `a2lfile::A2lFile::write`: use the initial empty line when present,
        // otherwise put the banner on its own line.
        if !file_text.starts_with('\n') {
            output.push('\n');
        }
        output.push_str(file_text);
        output
    } else {
        file_text.to_owned()
    };

    // The BOM belongs before the banner too. The serializer BOM was normalized above,
    // so this always leaves exactly one leading UTF-8 BOM.
    ensure_utf8_bom(&mut output);

    std::fs::write(path, output).map_err(|e| A2lError::Write(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_A2L: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.a2l");

    #[test]
    fn a_serializer_bom_is_not_duplicated() {
        // `a2lfile` may include a BOM in a future version. Normalize its prefix before
        // composing the banner, then ensure the final text still has exactly one BOM.
        let serialized = "\u{feff}\u{feff}A2L";
        let mut output = strip_leading_utf8_bom(serialized).to_owned();
        ensure_utf8_bom(&mut output);
        assert_eq!(output, "\u{feff}A2L");
    }

    #[test]
    fn the_shipped_test_a2l_loads_and_is_summarised() {
        let (file, info, warnings) = load_blocking(Path::new(TEST_A2L)).expect("A2L 해석 실패");
        assert_eq!(info.module_count, 1);
        assert!(info.object_count > 0);
        assert_eq!(info.version.as_deref(), Some("1.71"));
        // 예시 파일은 경고 없이 읽혀야 한다 — 처음 쓰는 사람이 가장 먼저 밟는 파일이다.
        assert!(warnings.is_empty(), "예시 A2L에 경고가 있다: {warnings:?}");
        assert!(!file.project.module.is_empty());
    }

    /// 저장한 파일을 원본과 비교해 **주소 줄만 바뀌었는지** 본다.
    ///
    /// `a2lfile`을 고른 이유가 바로 이것이다 — 서식을 다시 짜는 라이브러리를 쓰면 diff가 파일
    /// 전체로 번져 **사람이 검토할 수 없다.** 버전을 올리다 조용히 깨질 수 있는 성질이라
    /// 여기서 마드리를 박아 둔다.
    ///
    /// 눈으로 본 실제 diff는 주소 줄 + 배너 한 줄뿐이었다:
    /// ```text
    /// -      0x11223344            +      0x7000009C
    /// -      ECU_ADDRESS 0x70000000 +      ECU_ADDRESS 0x700000A0
    /// ```
    #[test]
    fn writing_back_changes_only_the_address_lines() {
        use crate::a2l::update;
        use crate::sym::loader::load_blocking as load_elf;

        let elf = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.elf");
        let (symbols, _) = load_elf(Path::new(elf)).expect("ELF 해석 실패");
        let (mut file, info, _) = load_blocking(Path::new(TEST_A2L)).expect("A2L 해석 실패");

        let plan = update::plan(&file, Some(&symbols));
        let applied = update::apply(&mut file, &plan);
        assert_eq!(applied, plan.summary.writes());

        let out = std::env::temp_dir().join(format!("nwg_gui_a2l_{}.a2l", std::process::id()));
        write(&file, &out, Some("테스트 배너")).expect("저장 실패");
        let before = std::fs::read_to_string(&info.path).expect("원본을 읽지 못했다");
        let after = std::fs::read_to_string(&out).expect("저장한 파일을 읽지 못했다");

        assert!(after.starts_with('\u{feff}'), "저장 파일에 UTF-8 BOM이 없다");
        assert!(!after.starts_with("\u{feff}\u{feff}"), "UTF-8 BOM이 중복됐다");

        // 다시 읽혀야 하고, 두 번째 대조에는 바꿀 것이 없어야 한다(멱등).
        let (reloaded, _, _) = load_blocking(&out).expect("저장한 파일을 다시 읽지 못했다");
        let _ = std::fs::remove_file(&out);
        assert_eq!(
            update::plan(&reloaded, Some(&symbols)).summary.writes(),
            0,
            "멱등하지 않다"
        );

        // 배너는 맨 앞에 한 줄 생긴다.
        assert!(
            after.lines().next().unwrap().contains("테스트 배너"),
            "배너가 첫 줄에 없다"
        );

        // 주소가 아닌 줄은 그대로 있어야 한다. 주석·블록 구조를 표본으로 고른다.
        for line in [
            "  TestPrj.a2l — ELF 심볼 → A2L 주소 갱신 기능의 시험용 파일.",
            "/begin PROJECT TestPrj \"ELF 주소 갱신 시험용 프로젝트\"",
            "      SYMBOL_LINK \"teststruct.b\" 0",
            "       주소가 완전히 엉뚱해서 갱신 대상이 된다 → 0x7000_009C                     */",
            "      /begin VIRTUAL_CHARACTERISTIC \"X1 * 2\"",
            // ⚠️ IF_DATA(CANAPE_EXT) 안의 LINK_MAP도 그대로여야 한다 — 그 안의 주소는
            // 갱신의 범위 밖이라는 결정(§AGENTS "IF_DATA(XCP)")에 왕복까지 눈이 가야 한다.
            // a2lfile은 16진수 포맷 토큰을 `(value, is_hex)`로 기억해 다시 쓸 때 `0x6FFFE000`
            // 그대로 재현하므로 이 앵커가 원본과 저장본 양쪽에서 성립해야 한다.
            "\"teststruct\" 0x6FFFE000 0 0 0 0 0",
        ] {
            assert!(before.contains(line), "원본에 없는 줄을 기준으로 잡았다: {line}");
            assert!(after.contains(line), "주소가 아닌 줄이 바뀌거나 사라졌다: {line}");
        }

        // 바뀌어야 하는 줄은 실제로 바뀌었는가.
        assert!(
            before.contains("      0x11223344"),
            "원본의 틀린 주소가 없어졌다 — 테스트가 무의미해졌다"
        );
        assert!(!after.contains("      0x11223344"), "갱신되지 않았다");
        assert!(after.contains("      0x7000009C"), "새 주소가 없다");

        // ⚠️ 새로 만든 ECU_ADDRESS도 **16진수**여야 한다.
        // `EcuAddress::new`만 쓰면 `ECU_ADDRESS 1879048354`처럼 10진수로 썼진다
        // (§`update::new_ecu_address`).
        assert!(
            after.contains("ECU_ADDRESS 0x700000A2"),
            "새 ECU_ADDRESS가 16진수가 아니다:
{after}"
        );
        assert!(
            !after.contains("1879048354"),
            "10진수로 썼다:
{after}"
        );
    }

    /// ⚠️ TestPrj.a2l에는 **MODULE 레벨의 `IF_DATA XCP`**(ASAM XCP Part 3 §4.1–4.2의 transport
    /// layer 부분 — `CAN_ID_MASTER`/`CAN_ID_SLAVE` 등)가 있다. 실물 파일에서는 주소 데이터와
    /// 통신 설정이 한 파일에 섞여 오는데, 테스트 파일에 이것이 없으면 "주소 갱신이 IF_DATA를
    /// 안 건드린다"는 결정(§`a2l::update`)이 MEASUREMENT 안의 CANAPE_EXT(LINK_MAP) 하나로만
    /// 검증된다. 여기서는 **블록 전체 텍스트**를 원본·저장본 사이에서 대조해, 주소 줄 바깥
    /// 어떤 것도 브로드캐스트·DAQ 목록까지 통째로 남는다는 것을 고정한다.
    ///
    /// ⚠️ 왕복에서 **바뀌는 서식이 있고, 그것은 a2lfile의 한계로 문서화한다**:
    /// ① 줄바꿈이 LF로 통일된다(원본이 CRLF여도). ② IF_DATA generic 토큰 영역의 주석은
    /// 사라진다 — 그래서 픽스처는 주석을 블록 바깥에 두고, **hex 선행 0도 없다**(`0x0100` →
    /// `0x100`). 값·태그·들여쓰기·블록 구조는 그대로다(위 두 가지는 이 맥락에서는 내용이
    /// 아니라 표기). 정규화는 줄바꿈만 하고 나머지는 그대로 대조한다.
    ///
    /// 매치는 `contains` 기반이다 — 배너 한 줄이 처음에 끼어도 XCP 블록의 상대 위치는 무관하다.
    #[test]
    fn the_xcp_if_data_survives_apply_untouched() {
        use crate::a2l::update;
        use crate::sym::loader::load_blocking as load_elf;

        let elf = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.elf");
        let (symbols, _) = load_elf(Path::new(elf)).expect("ELF 해석 실패");
        let (mut file, info, warnings) = load_blocking(Path::new(TEST_A2L)).expect("A2L 해석 실패");

        // 스펙을 넘기지 않는(a2l::loader 머리말) 이상 IF_DATA는 generic 토큰으로 다뤄진다.
        // 그렇기에 읽기 단계에서 경고가 새는 일도 없어야 한다.
        assert!(warnings.is_empty(), "예시 A2L에 경고가 있다: {warnings:?}");

        let plan = update::plan(&file, Some(&symbols));
        let applied = update::apply(&mut file, &plan);
        assert_eq!(applied, plan.summary.writes());

        let out = std::env::temp_dir().join(format!("nwg_gui_a2l_xcp_{}.a2l", std::process::id()));
        write(&file, &out, Some("테스트 배너")).expect("저장 실패");
        let before = std::fs::read_to_string(&info.path).expect("원본을 읽지 못했다");
        let after = std::fs::read_to_string(&out).expect("저장한 파일을 읽지 못했다");
        let _ = std::fs::remove_file(&out);

        // XCP 블록 안에는 IF_DATA가 중첩돼 있지 않다(XCP_ON_CAN·DAQ_LIST_CAN_ID는 일반 블록) —
        // 그래서 다음 /end IF_DATA까지의 naive 훑기로 블록 전체가 얻어진다.
        let strip = |text: &str| {
            let text = text.replace("\r\n", "\n"); // 위 ①의 정규화
            const HEAD: &str = "/begin IF_DATA XCP";
            const TAIL: &str = "/end IF_DATA";
            let start = text.find(HEAD).expect("IF_DATA XCP가 없다 — 테스트 대상이 사라졌다");
            let end = text[start..].find(TAIL).expect("/end IF_DATA가 없다");
            text[start..start + end + TAIL.len()].to_owned()
        };
        let original = strip(&before);
        let persisted = strip(&after);

        assert!(
            original.contains("CAN_ID_MASTER 0x200") && original.contains("CAN_ID_SLAVE 0x300"),
            "원본의 XCP 헤더에 CAN ID가 없다 — 테스트가 무의미해졌다"
        );
        assert_eq!(
            original, persisted,
            "주소 갱신 경로가 IF_DATA XCP(통신 설정)를 건드렸다"
        );
    }

    #[test]
    fn a_missing_file_fails_with_an_io_error() {
        assert!(matches!(
            load_blocking(Path::new("없는_파일.a2l")),
            Err(A2lError::Io(_))
        ));
    }

    #[test]
    fn a_file_that_is_not_a2l_fails_with_a_parse_error() {
        let hex = concat!(env!("CARGO_MANIFEST_DIR"), "/test_data/TestPrj.hex");
        assert!(matches!(load_blocking(Path::new(hex)), Err(A2lError::Parse(_))));
    }
}
