//! 서비스 식별자(SID)와 부정 응답 코드(NRC) 이름표.
//!
//! # 왜 이건 사용자 DB가 아니라 코드에 있나
//! ISO 14229-1이 정한 **표준 값**이라 ECU마다 달라지지 않는다. 사람이 쓰는 진단 DB(`db.rs`)는
//! 차종·ECU마다 다른 것만 담아야 하고, 표준 표까지 거기 넣으면 파일마다 같은 200줄을 복사하게 된다.

/// 부정 응답을 여는 바이트.
pub const NEGATIVE_RESPONSE: u8 = 0x7F;

/// DiagnosticSessionControl 요청 SID.
pub const SID_DIAGNOSTIC_SESSION_CONTROL: u8 = 0x10;

/// ECUReset 요청 SID.
pub const SID_ECU_RESET: u8 = 0x11;

/// ReadDataByIdentifier 요청 SID.
pub const SID_READ_DATA_BY_IDENTIFIER: u8 = 0x22;

/// SecurityAccess 요청 SID.
pub const SID_SECURITY_ACCESS: u8 = 0x27;

/// RoutineControl 요청 SID.
pub const SID_ROUTINE_CONTROL: u8 = 0x31;

/// TesterPresent 요청 SID. 세션 유지(S3)에 쓴다.
pub const SID_TESTER_PRESENT: u8 = 0x3E;

/// 긍정 응답 SID는 요청 SID + 0x40이다 (ISO 14229-1).
pub const POSITIVE_RESPONSE_OFFSET: u8 = 0x40;

/// ReadDataByIdentifier 긍정 응답 SID(`0x62`).
pub const SID_RDBI_POSITIVE: u8 = SID_READ_DATA_BY_IDENTIFIER + POSITIVE_RESPONSE_OFFSET;

/// 이 요청 SID에 대한 긍정 응답 SID.
///
/// 상수를 SID마다 하나씩 늘리는 대신 이 함수를 쓴다 — 요청을 보내는 쪽은 자기가 보낸 SID를
/// 이미 들고 있으므로, 짝이 되는 응답 SID를 그 자리에서 만드는 편이 어긋날 여지가 없다.
pub fn positive_response(sid: u8) -> u8 {
    sid.wrapping_add(POSITIVE_RESPONSE_OFFSET)
}

/// "정상 수신, 응답 대기" — 이것만은 오류가 아니라 **더 기다리라는 뜻**이다.
pub const NRC_RESPONSE_PENDING: u8 = 0x78;

/// 서비스 이름. 모르는 SID면 `None`.
pub fn service_name(sid: u8) -> Option<&'static str> {
    // 요청 SID 기준으로 적고, 긍정 응답(+0x40)은 호출부가 빼서 넘긴다.
    let name = match sid {
        0x10 => "DiagnosticSessionControl",
        0x11 => "ECUReset",
        0x14 => "ClearDiagnosticInformation",
        0x19 => "ReadDTCInformation",
        0x22 => "ReadDataByIdentifier",
        0x23 => "ReadMemoryByAddress",
        0x27 => "SecurityAccess",
        0x28 => "CommunicationControl",
        0x2E => "WriteDataByIdentifier",
        0x2F => "InputOutputControlByIdentifier",
        0x31 => "RoutineControl",
        0x34 => "RequestDownload",
        0x35 => "RequestUpload",
        0x36 => "TransferData",
        0x37 => "RequestTransferExit",
        0x38 => "RequestFileTransfer",
        0x3D => "WriteMemoryByAddress",
        0x3E => "TesterPresent",
        0x83 => "AccessTimingParameter",
        0x84 => "SecuredDataTransmission",
        0x85 => "ControlDTCSetting",
        0x86 => "ResponseOnEvent",
        0x87 => "LinkControl",
        _ => return None,
    };
    Some(name)
}

/// NRC 뜻(한글). 모르는 값이면 `None`.
///
/// 규격 이름을 그대로 옮기지 않고 **화면에서 바로 읽히는 문장**으로 적는다 — 옆에 코드가 늘 함께
/// 나오므로(`nrc_text`), 원문이 필요한 사람은 코드로 찾을 수 있다.
pub fn nrc_name(nrc: u8) -> Option<&'static str> {
    let name = match nrc {
        0x10 => "일반 거부",
        0x11 => "지원하지 않는 서비스",
        0x12 => "지원하지 않는 서브펑션",
        0x13 => "요청 길이/형식이 잘못됨",
        0x14 => "응답이 너무 길어 보낼 수 없음",
        0x21 => "사용 중 — 잠시 후 다시 요청",
        0x22 => "조건 불충족",
        0x24 => "요청 순서 오류",
        0x25 => "서브넷 구성요소가 응답하지 않음",
        0x26 => "고장이 있어 실행할 수 없음",
        0x31 => "요청 범위 초과",
        0x33 => "보안 접근 거부",
        0x34 => "인증 필요",
        0x35 => "키가 맞지 않음",
        0x36 => "시도 횟수 초과",
        0x37 => "요구 대기 시간이 지나지 않음",
        0x38 => "보안 데이터 전송 필요",
        0x70 => "업로드/다운로드를 받아들일 수 없음",
        0x71 => "전송이 중단됨",
        0x72 => "프로그래밍 실패",
        0x73 => "블록 순번이 잘못됨",
        0x78 => "정상 수신 — 응답 대기 중",
        0x7E => "현재 세션에서 지원하지 않는 서브펑션",
        0x7F => "현재 세션에서 지원하지 않는 서비스",
        0x81 => "엔진 회전수가 너무 높음",
        0x82 => "엔진 회전수가 너무 낮음",
        0x83 => "엔진이 돌고 있음",
        0x84 => "엔진이 정지해 있음",
        0x85 => "엔진 가동 시간이 부족함",
        0x86 => "온도가 너무 높음",
        0x87 => "온도가 너무 낮음",
        0x88 => "차속이 너무 높음",
        0x89 => "차속이 너무 낮음",
        0x8A => "스로틀/페달이 너무 열림",
        0x8B => "스로틀/페달이 너무 닫힘",
        0x8C => "변속기가 중립이 아님",
        0x8D => "기어가 물려 있지 않음",
        0x8F => "브레이크 스위치가 닫히지 않음",
        0x90 => "변속 레버가 P가 아님",
        0x91 => "토크컨버터 클러치가 잠김",
        0x92 => "전압이 너무 높음",
        0x93 => "전압이 너무 낮음",
        _ => return None,
    };
    Some(name)
}

/// 화면에 그대로 쓸 한 줄. 이름을 모르면 코드만 나온다.
pub fn nrc_text(nrc: u8) -> String {
    match nrc_name(nrc) {
        Some(name) => format!("{name} (0x{nrc:02X})"),
        None => format!("알 수 없는 NRC (0x{nrc:02X})"),
    }
}

/// 부정 응답 한 건. `7F <SID> <NRC>`를 그대로 담는다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegativeResponse {
    /// 거부당한 **요청** SID.
    pub sid: u8,
    pub nrc: u8,
}

impl NegativeResponse {
    /// 이 응답이 "조금 더 기다리라"는 뜻인가 (NRC 0x78).
    ///
    /// 나중에 UDS 워커 스레드가 생기면 이 값으로 재시도 여부를 가른다 — 다른 NRC와 달리
    /// **실패가 아니다.**
    pub fn is_response_pending(&self) -> bool {
        self.nrc == NRC_RESPONSE_PENDING
    }

    /// 화면 한 줄. `ReadDataByIdentifier(0x22) 거부 — 요청 범위 초과 (0x31)`
    pub fn describe(&self) -> String {
        let service = match service_name(self.sid) {
            Some(name) => format!("{name}(0x{:02X})", self.sid),
            None => format!("SID 0x{:02X}", self.sid),
        };
        format!("{service} 거부 — {}", nrc_text(self.nrc))
    }
}

/// PDU가 부정 응답이면 뜯어낸다. 부정 응답이 아니면 `None`(오류가 아니다).
///
/// 길이가 3이 아닌 부정 응답은 `Some(Err(..))`가 아니라 **`None`**을 준다 — 판별에 실패한 것이지
/// "부정 응답인데 깨졌다"고 단정할 근거가 없기 때문이다. 호출부는 원본 hex를 그대로 보여주면 된다.
pub fn parse_negative(pdu: &[u8]) -> Option<NegativeResponse> {
    match pdu {
        [NEGATIVE_RESPONSE, sid, nrc] => Some(NegativeResponse { sid: *sid, nrc: *nrc }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_response_is_split_into_service_and_reason() {
        let parsed = parse_negative(&[0x7F, 0x22, 0x31]).expect("부정 응답이어야 한다");
        assert_eq!(parsed.sid, 0x22);
        assert_eq!(parsed.nrc, 0x31);
        assert!(parsed.describe().contains("요청 범위 초과"));
        assert!(parsed.describe().contains("ReadDataByIdentifier"));
        assert!(!parsed.is_response_pending());
    }

    #[test]
    fn response_pending_is_marked_apart_from_real_failures() {
        let pending = parse_negative(&[0x7F, 0x34, 0x78]).expect("부정 응답이어야 한다");
        assert!(pending.is_response_pending(), "0x78은 실패가 아니라 대기다");
    }

    #[test]
    fn a_positive_response_is_not_mistaken_for_a_negative_one() {
        assert_eq!(parse_negative(&[0x62, 0xF1, 0x90]), None);
        // 길이가 어긋나면 판별하지 않는다 — 억지로 읽어 내면 엉뚱한 NRC를 보여 준다.
        assert_eq!(parse_negative(&[0x7F, 0x22]), None);
        assert_eq!(parse_negative(&[0x7F, 0x22, 0x31, 0x00]), None);
    }

    #[test]
    fn an_unknown_nrc_still_shows_its_code() {
        assert!(nrc_text(0x5A).contains("0x5A"));
    }
}
