//! 진단 DB 파일의 로딩 상태. `AppState`가 소유하고 진단 화면이 읽는다.
//!
//! [`FwLoader`](crate::fw::loader::FwLoader)와 같은 모양이지만 **워커 스레드가 없다.** 진단 DB는
//! 수십 KB짜리 텍스트라 읽고 해석하는 데 밀리초도 안 걸리고, 어차피 이 함수를 부르게 만드는
//! `rfd` 파일 다이얼로그가 모달이라 그보다 훨씬 오래 프레임을 멈춘다. 펌웨어 쪽이 비동기 경로를
//! 남겨 둔 것은 수 MiB HEX를 다루기 때문이다.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::db::DidDb;
use super::error::UdsError;

/// 읽어 들일 진단 DB 파일 크기의 상한.
///
/// 잘못 고른 파일 하나(로그 덤프 등)를 통째로 문자열에 올리지 않기 위한 방어선이다. DID 수천
/// 개짜리 DB도 수백 KB를 넘지 않으므로 8MiB면 충분히 넉넉하다.
pub const MAX_DB_FILE_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum DbLoadState {
    #[default]
    Idle,
    Loaded,
    Failed(UdsError),
}

/// 진단 DB 하나의 로딩 상태와 결과.
///
/// # DB를 `Arc`로 들고 있는 이유
/// 해석하는 주체가 UI 스레드만이 아니다 — [`DiagService`](crate::diag_service::DiagService)의 워커
/// 스레드가 응답을 풀 때도 같은 정의가 필요하다. 통째로 복제하면 DID 수천 개짜리 DB가 스레드마다
/// 앉게 되고, 참조로 빌려주면 로더의 수명에 워커가 묶인다. **로딩은 여전히 UI 스레드에서 하고**
/// (파일 다이얼로그가 거기 있다), 새 DB가 생길 때마다 `Arc` 하나를 워커에 건네는 형태다.
#[derive(Debug, Default)]
pub struct DidDbLoader {
    state: DbLoadState,
    /// 실패하면 비어 있는 DB가 된다 — "지금 해석에 쓰이는 것이 무엇인가"가 늘 하나로 정해진다.
    db: Arc<DidDb>,
    path: Option<PathBuf>,
}

impl DidDbLoader {
    pub fn state(&self) -> &DbLoadState {
        &self.state
    }

    /// 지금 해석에 쓰이는 DB. 아직 안 불렀으면 **빈 DB**를 준다 — 호출부에 `Option` 분기가
    /// 생기지 않게 하려는 것으로, 빈 DB로 해석하면 모든 DID가 "정의 없음"이 될 뿐이다.
    pub fn db(&self) -> &DidDb {
        &self.db
    }

    /// 다른 스레드에 건넬 수 있는 손잡이. 내용은 [`db`](Self::db)와 같은 것을 가리킨다.
    pub fn db_arc(&self) -> Arc<DidDb> {
        Arc::clone(&self.db)
    }

    pub fn is_loaded(&self) -> bool {
        matches!(self.state, DbLoadState::Loaded)
    }

    pub fn error(&self) -> Option<&UdsError> {
        match &self.state {
            DbLoadState::Failed(err) => Some(err),
            _ => None,
        }
    }

    /// 해석은 됐지만 사람이 고쳐야 할 것들.
    pub fn warnings(&self) -> &[String] {
        self.db.warnings()
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// 화면에 쓸 짧은 이름.
    pub fn file_name(&self) -> Option<String> {
        self.path
            .as_ref()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned())
    }

    /// 파일을 **지금 이 자리에서** 읽는다.
    pub fn load_now(&mut self, path: PathBuf) {
        let result = load_blocking(&path);
        self.path = Some(path);
        self.finish(result);
    }

    /// 같은 파일을 다시 읽는다. 에디터에서 DB를 고치고 앱은 켜 둔 채로 확인하는 흐름이라
    /// 이 버튼이 실제로 가장 많이 눌린다. 연 적이 없으면 아무것도 하지 않는다.
    pub fn reload(&mut self) {
        let Some(path) = self.path.clone() else { return };
        self.load_now(path);
    }

    /// 성공/실패를 한 곳에서 상태에 반영한다 (로그와 상태 전이가 갈라지지 않게).
    fn finish(&mut self, result: Result<DidDb, UdsError>) {
        match result {
            Ok(db) => {
                let warnings = db.warnings().len();
                if warnings > 0 {
                    tracing::warn!("진단 DB 로딩 완료: DID {}개, 확인할 경고 {}건", db.len(), warnings);
                } else {
                    tracing::info!("진단 DB 로딩 완료: DID {}개", db.len());
                }
                self.db = Arc::new(db);
                self.state = DbLoadState::Loaded;
            }
            Err(err) => {
                tracing::warn!("진단 DB 로딩 실패: {err}");
                // 실패했으면 이전 DB가 남아 있으면 안 된다 — 화면의 해석이 어느 파일에서 나온
                // 것인지 알 수 없게 된다.
                self.db = Arc::new(DidDb::default());
                self.state = DbLoadState::Failed(err);
            }
        }
    }

    /// 불러온 DB를 버린다.
    pub fn clear(&mut self) {
        self.state = DbLoadState::Idle;
        self.db = Arc::new(DidDb::default());
        self.path = None;
    }
}

/// 파일 하나를 읽어 DB로 만든다.
pub fn load_blocking(path: &Path) -> Result<DidDb, UdsError> {
    let metadata = std::fs::metadata(path).map_err(|err| UdsError::DbIo(err.to_string()))?;
    if metadata.len() > MAX_DB_FILE_BYTES {
        return Err(UdsError::DbIo(format!(
            "파일이 너무 큽니다: {} 바이트 (상한 {MAX_DB_FILE_BYTES} 바이트)",
            metadata.len()
        )));
    }
    let bytes = std::fs::read(path).map_err(|err| UdsError::DbIo(err.to_string()))?;
    // 한글 이름을 쓰는 파일이라 인코딩 사고가 잦다. "깨진 글자"가 아니라 원인을 알려 준다.
    let text = String::from_utf8(bytes)
        .map_err(|_| UdsError::DbIo("UTF-8 파일이 아닙니다 — 편집기에서 UTF-8로 저장해 주세요".to_owned()))?;
    DidDb::parse(&text)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    /// 테스트마다 겹치지 않는 임시 파일 경로.
    fn temp_path(tag: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("nwg_gui_diagdb_{tag}_{}_{unique}.json5", std::process::id()))
    }

    fn write(tag: &str, text: &str) -> PathBuf {
        let path = temp_path(tag);
        std::fs::write(&path, text).expect("임시 파일을 써야 한다");
        path
    }

    #[test]
    fn a_file_on_disk_becomes_a_usable_db() {
        let path = write(
            "ok",
            r#"{ version: 1, dids: [{ did: 0xF187, name: "부품번호", type: "ascii" }] }"#,
        );
        let mut loader = DidDbLoader::default();
        loader.load_now(path.clone());

        assert!(loader.is_loaded(), "상태: {:?}", loader.state());
        assert_eq!(loader.db().len(), 1);
        assert!(loader.error().is_none());
        assert!(loader
            .file_name()
            .is_some_and(|name| name.starts_with("nwg_gui_diagdb_ok")));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_broken_file_leaves_no_stale_definitions_behind() {
        let good = write("stale_good", r#"{ dids: [{ did: 0xF187, name: "a", type: "ascii" }] }"#);
        let bad = write("stale_bad", "{ dids: [ { did: } ] }");

        let mut loader = DidDbLoader::default();
        loader.load_now(good.clone());
        assert_eq!(loader.db().len(), 1);

        loader.load_now(bad.clone());
        assert!(
            matches!(loader.error(), Some(UdsError::DbSyntax(_))),
            "{:?}",
            loader.state()
        );
        assert!(loader.db().is_empty(), "실패했으면 이전 DB가 남으면 안 된다");

        let _ = std::fs::remove_file(good);
        let _ = std::fs::remove_file(bad);
    }

    #[test]
    fn a_missing_file_is_reported_as_io_rather_than_syntax() {
        let mut loader = DidDbLoader::default();
        loader.load_now(temp_path("missing"));
        assert!(
            matches!(loader.error(), Some(UdsError::DbIo(_))),
            "{:?}",
            loader.state()
        );
    }

    #[test]
    fn reload_picks_up_edits_made_outside_the_app() {
        // 에디터에서 고치고 앱에서 다시 읽는 흐름이 이 기능의 실제 사용법이다.
        let path = write("reload", r#"{ dids: [{ did: 0xF187, name: "a", type: "ascii" }] }"#);
        let mut loader = DidDbLoader::default();
        loader.load_now(path.clone());
        assert_eq!(loader.db().len(), 1);

        std::fs::write(
            &path,
            r#"{ dids: [
                { did: 0xF187, name: "a", type: "ascii" },
                { did: 0xF188, name: "b", type: "ascii" },
            ] }"#,
        )
        .expect("임시 파일을 다시 써야 한다");
        loader.reload();
        assert_eq!(loader.db().len(), 2, "다시 읽으면 늘어난 정의가 보여야 한다");

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn reload_without_a_file_does_nothing() {
        let mut loader = DidDbLoader::default();
        loader.reload();
        assert_eq!(*loader.state(), DbLoadState::Idle);
    }

    #[test]
    fn warnings_travel_with_the_loaded_db() {
        let path = write(
            "warn",
            r#"{ dids: [{ did: 0x1234, name: "온도", type: "u8", facter: 2 }] }"#,
        );
        let mut loader = DidDbLoader::default();
        loader.load_now(path.clone());

        assert!(loader.is_loaded(), "경고는 실패가 아니다");
        assert_eq!(loader.warnings().len(), 1, "{:?}", loader.warnings());
        let _ = std::fs::remove_file(path);
    }
}
