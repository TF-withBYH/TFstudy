/// UDS 계층에서 나올 수 있는 오류.
///
/// [`FwError`](crate::fw::error::FwError)/[`IsoTpError`](crate::isotp::error::IsoTpError)와 같은
/// 방침이다 — 평범한 enum이라 UI는 `to_string()`만 하면 되고, `Box<dyn Error>`가 화면까지
/// 올라오지 않는다.
///
/// # 여기 없는 것
/// **응답 내용이 DB와 어긋나는 상황은 오류가 아니다.** 모르는 DID나 정의보다 짧은 데이터는
/// [`RdbiResponse::stop`](crate::uds::rdbi::RdbiResponse::stop)으로 알린다 — 그 앞까지 제대로 읽은
/// 값을 버리면 화면에서 사라져 버리는데, 사람이 보고 싶은 것은 대개 그 앞부분이다.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UdsError {
    /// 페이로드가 비어 있다.
    #[error("응답이 비어 있습니다")]
    EmptyPdu,
    /// 기대한 서비스의 응답이 아니다. 둘 다 SID 원본 바이트다(긍정 응답이면 요청 SID + 0x40).
    #[error("기대한 서비스 응답이 아닙니다 (0x{expected:02X} 자리에 0x{got:02X})")]
    UnexpectedService { expected: u8, got: u8 },
    /// 부정 응답(`7F <SID> <NRC>`)인데 형식이 3바이트가 아니다.
    #[error("부정 응답 형식이 아닙니다 (7F SID NRC 3바이트여야 합니다)")]
    MalformedNegative,
    /// 긍정 응답인데 DID 한 개조차 들어 있지 않다 (`62`만 오거나 1바이트만 붙어 온 경우).
    #[error("응답에 데이터 식별자(DID)가 없습니다")]
    NoIdentifier,
    /// 진단 DB 파일을 읽지 못했다.
    #[error("진단 DB를 읽지 못했습니다: {0}")]
    DbIo(String),
    /// 진단 DB 파일의 문법이 깨졌다. 사람이 손으로 쓰는 파일이라 **위치를 반드시 담는다**.
    #[error("진단 DB 문법 오류: {0}")]
    DbSyntax(String),
    /// 진단 DB의 구조가 틀렸다 (최상위가 객체가 아니다, `dids`가 배열이 아니다 등).
    #[error("진단 DB 구조 오류: {0}")]
    DbSchema(String),
    /// 이 도구가 읽을 수 없는 `version`이다.
    #[error("지원하지 않는 진단 DB 버전입니다: {found} (이 도구는 {supported})")]
    DbVersion { found: u64, supported: u64 },
}
