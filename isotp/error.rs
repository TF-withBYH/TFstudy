//! ISO-TP 계층에서 나올 수 있는 오류.

use crate::can::error::CanError;

/// 어느 타이머가 만료됐는지.
///
/// ISO 15765-2의 이름을 그대로 쓴다 — 로그를 규격 문서와 대조할 수 있어야 하고, 우리 식으로
/// 고쳐 부르면 그 대조가 불가능해진다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TimerKind {
    /// `N_Bs` — FF/블록 마지막 CF를 보낸 뒤 상대의 FC를 기다리는 시간.
    #[error("N_Bs(흐름 제어 대기)")]
    FlowControl,
    /// `N_Cr` — 재조립 중 다음 CF를 기다리는 시간.
    #[error("N_Cr(연속 프레임 대기)")]
    Consecutive,
    /// 요청을 보낸 뒤 **첫 응답 프레임**을 기다리는 시간. 규격의 타이머가 아니라 호출부(UDS의
    /// P2_server)가 정하는 값이라 따로 둔다.
    #[error("응답 대기")]
    Response,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IsoTpError {
    /// 타이머가 만료됐다. 어느 타이머인지가 곧 "상대가 어디서 멈췄는가"다.
    #[error("ISO-TP 타임아웃: {0}")]
    Timeout(TimerKind),
    /// CF 순번이 어긋났다. **이어 붙이지 않고 즉시 중단한다** — 빠진 조각이 있는 데이터를 위로
    /// 올리면 UDS가 그것을 정상 응답으로 해석한다.
    #[error("CF 순번이 어긋났습니다 (기대 {expected}, 수신 {got})")]
    UnexpectedSequence { expected: u8, got: u8 },
    /// 상대 FC가 `OVFLW`였다. 상대 버퍼가 우리 요청보다 작다는 뜻이라 재시도해도 소용없다.
    #[error("상대가 버퍼 부족(OVFLW)을 알렸습니다")]
    Overflow,
    /// FC `WAIT`를 [`WFT_MAX`](super::socket::WFT_MAX)회 넘게 받았다. 무한정 기다리면 호출부가
    /// 영원히 돌아오지 않는다.
    #[error("상대가 대기(WAIT)만 반복합니다")]
    WaitLimitExceeded,
    /// 해석할 수 없는 PCI 바이트.
    #[error("해석할 수 없는 PCI 바이트: 0x{0:02X}")]
    BadPci(u8),
    /// 프레임에 담긴 것보다 PCI가 더 긴 데이터를 가리킨다 (잘린 프레임).
    #[error("프레임이 PCI가 가리키는 길이보다 짧습니다")]
    Truncated,
    /// 한 번에 보낼 수 있는 상한([`FF_DL_MAX_12BIT`](super::pdu::FF_DL_MAX_12BIT), 4095바이트)을
    /// 넘었다. 호출부가 블록을 더 잘게 쪼개야 한다.
    #[error("한 번에 보낼 수 있는 크기를 넘었습니다: {0}바이트")]
    TooLarge(usize),
    /// 상대가 4095바이트를 넘는 전송(FF의 32비트 escape)을 시작했다. 우리는 그 형식을 구현하지
    /// 않았으므로 받아들일 수 없다.
    #[error("4095바이트를 넘는 전송(32비트 길이)은 지원하지 않습니다")]
    EscapeNotSupported,
    /// 빈 페이로드는 보낼 수 없다 — SF의 길이 필드가 0이면 규격상 무효 PDU다.
    #[error("빈 페이로드는 보낼 수 없습니다")]
    EmptyPayload,
    /// 흐름 도중 엉뚱한 PDU가 왔다 (재조립 중에 SF/FF가 오는 등). 상대가 통신을 새로 시작한
    /// 것이므로 지금 모으던 데이터는 버려야 한다.
    #[error("흐름 도중 예상하지 못한 PDU가 도착했습니다")]
    UnexpectedPdu,
    /// 송신 실패. **삼키지 않고 감싼다** — [`CanError::TxQueueFull`]은 호출부가 물러설지 정할 수
    /// 있는 정보이지 우리가 대신 판단할 것이 아니다(§[`crate::can::tx`]).
    #[error("ISO-TP 송신 실패: {0}")]
    Tx(#[from] CanError),
}
