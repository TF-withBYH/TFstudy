/// A2L 파일을 읽고 쓰는 도중 나올 수 있는 오류.
///
/// [`FwError`](crate::fw::error::FwError)·[`SymError`](crate::sym::error::SymError)와 같은
/// 방침이다 — `thiserror`가 속성에서 `Display`/`std::error::Error`를 생성한다. `a2lfile`이
/// 자기 오류 타입에 `thiserror`를 쓰지만 그것을 화면까지 올리지 않고 여기서 문자열로 눌러 담는다:
/// [`A2lLoadState`](crate::a2l::loader::A2lLoadState)에 담기려면 `Clone + PartialEq`여야 한다.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum A2lError {
    /// 파일을 열거나 읽지 못했다.
    #[error("파일을 읽지 못했습니다: {0}")]
    Io(String),
    /// 방어 상한을 넘는 크기.
    #[error("파일이 너무 큽니다: {bytes} 바이트 (상한 {limit} 바이트)")]
    TooLarge { bytes: u64, limit: u64 },
    /// 문법 오류 등으로 파일 전체를 읽지 못했다.
    #[error("A2L을 해석하지 못했습니다: {0}")]
    Parse(String),
    /// `PROJECT`에 `MODULE`이 하나도 없다. 주소를 적을 자리가 없다는 뜻이다.
    #[error("MODULE이 없습니다 — 주소를 갱신할 대상이 없습니다")]
    NoModule,
    /// 저장하지 못했다.
    #[error("파일을 저장하지 못했습니다: {0}")]
    Write(String),
}
