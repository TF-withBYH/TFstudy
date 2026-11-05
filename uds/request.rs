//! UDS 요청 PDU를 **만드는** 곳. `uds::rdbi`가 응답을 읽는 쪽이라면 여기는 그 반대편이다.
//!
//! # 이 모듈이 아는 것과 모르는 것
//! 전부 **순수 함수**이고 `Vec<u8>` 하나를 돌려준다. ISO-TP도 소켓도 스레드도 세션 상태도 모른다 —
//! "지금 어떤 세션인가", "보안 잠금이 풀렸나" 같은 것은 [`crate::uds::client`]의 몫이다. 그래서
//! 이 모듈의 테스트는 바이트열 비교 하나로 끝나고, 규격서와 나란히 놓고 읽을 수 있다.
//!
//! 요청 PDU는 CAN 프레임이 아니라 **재조립 이전의 페이로드**다. 8바이트를 넘으면 ISO-TP가
//! 알아서 쪼개므로 여기서 길이를 걱정하지 않는다.
//!
//! # 되도록 `u8` 원본 값을 받는다
//! 세션 종류·리셋 종류·루틴 ID는 ISO가 일부만 정하고 **나머지 범위를 제조사에 열어 뒀다**
//! (예: 세션 0x40~0x5F). enum으로 닫으면 그 값을 쓸 수 없어 결국 우회로가 생기므로, 흔한 값만
//! 상수로 이름 붙여 두고 인자는 `u8`로 받는다.

use crate::uds::nrc::{
    SID_DIAGNOSTIC_SESSION_CONTROL, SID_ECU_RESET, SID_READ_DATA_BY_IDENTIFIER, SID_ROUTINE_CONTROL,
    SID_SECURITY_ACCESS, SID_TESTER_PRESENT,
};

/// 서브펑션 최상위 비트 = "성공했으면 응답하지 마라" (ISO 14229-1 §8.2.2, suppressPosRspMsgIndicationBit).
///
/// ⚠️ **이 비트를 세우면 왕복이 성립하지 않는다.** ECU는 성공 시 아무것도 보내지 않으므로 응답을
/// 기다리면 반드시 타임아웃이 난다(실패했을 때만 부정 응답이 온다). 그래서 이 비트를 쓰는 요청은
/// [`tester_present_suppressed`]처럼 **별도 함수로** 두고, 클라이언트가 "응답을 기다리지 않는
/// 요청"임을 함수 이름에서 알 수 있게 한다.
pub const SUPPRESS_POSITIVE_RESPONSE: u8 = 0x80;

/// 기본 세션. 진단이 끝나면 ECU가 스스로 돌아오는 자리이기도 하다.
pub const SESSION_DEFAULT: u8 = 0x01;
/// 프로그래밍 세션. 리프로그래밍(0x34/0x36/0x37)은 이 세션에서만 받아 준다.
pub const SESSION_PROGRAMMING: u8 = 0x02;
/// 확장 진단 세션. 대부분의 제조사 고유 기능이 여기서 열린다.
pub const SESSION_EXTENDED: u8 = 0x03;

/// 하드웨어 리셋(전원을 껐다 켠 것과 같다).
pub const RESET_HARD: u8 = 0x01;
/// 소프트 리셋. 애플리케이션만 다시 시작한다.
pub const RESET_SOFT: u8 = 0x03;

/// 루틴을 시작한다.
pub const ROUTINE_START: u8 = 0x01;
/// 루틴을 중단한다.
pub const ROUTINE_STOP: u8 = 0x02;
/// 루틴 결과를 읽는다.
pub const ROUTINE_REQUEST_RESULTS: u8 = 0x03;

/// DiagnosticSessionControl(0x10). `10 <session>`
pub fn session_control(session: u8) -> Vec<u8> {
    vec![SID_DIAGNOSTIC_SESSION_CONTROL, session]
}

/// ECUReset(0x11). `11 <reset_type>`
pub fn ecu_reset(reset_type: u8) -> Vec<u8> {
    vec![SID_ECU_RESET, reset_type]
}

/// ReadDataByIdentifier(0x22), DID 한 개. `22 <did_hi> <did_lo>`
pub fn read_data_by_id(did: u16) -> Vec<u8> {
    read_data_by_ids(&[did])
}

/// ReadDataByIdentifier(0x22), DID 여러 개. `22 <did1> <did2> …`
///
/// 0x22는 한 요청에 DID를 여러 개 담을 수 있고 응답도 그 순서대로 이어 붙어 온다
/// ([`parse_rdbi_response`](crate::uds::rdbi::parse_rdbi_response)가 그렇게 읽는다).
///
/// ⚠️ **DID를 많이 넣을수록 응답이 길어진다.** 응답이 ECU의 버퍼를 넘기면 NRC 0x14
/// (응답이 너무 길어 보낼 수 없음)가 오고, 4095바이트를 넘으면 ISO-TP가 아예 싣지 못한다.
///
/// 빈 목록을 주면 `22`만 나가는데 이는 규격상 잘못된 요청이라 ECU가 NRC 0x13으로 거절한다.
/// 여기서 막지 않는 이유는 **거절당하는 모습 자체가 진단 도구의 정상적인 쓰임**이기 때문이다 —
/// 사람이 일부러 잘못된 요청을 보내 ECU 반응을 보는 일이 있다.
pub fn read_data_by_ids(dids: &[u16]) -> Vec<u8> {
    let mut pdu = Vec::with_capacity(1 + dids.len() * 2);
    pdu.push(SID_READ_DATA_BY_IDENTIFIER);
    for did in dids {
        pdu.extend_from_slice(&did.to_be_bytes());
    }
    pdu
}

/// SecurityAccess(0x27) — 시드 요청. `27 <level>`
///
/// `level`은 **홀수**다(0x01, 0x03, 0x05 …). 짝수는 키를 보내는 단계라 시드 요청에 쓰면
/// ECU가 순서 오류(NRC 0x24)로 거절한다.
pub fn security_access_request_seed(level: u8) -> Vec<u8> {
    vec![SID_SECURITY_ACCESS, level]
}

/// SecurityAccess(0x27) — 키 전송. `27 <level+1> <key…>`
///
/// **시드를 요청할 때 쓴 것과 같은 `level`을 그대로 넘긴다** — 키 단계 값(+1)은 여기서 만든다.
/// 규격이 "requestSeed는 홀수, sendKey는 그 다음 짝수"로 짝을 짓는데, 호출부가 직접 더하게 두면
/// 한쪽만 고쳤을 때 조용히 어긋나기 때문이다.
pub fn security_access_send_key(level: u8, key: &[u8]) -> Vec<u8> {
    let mut pdu = Vec::with_capacity(2 + key.len());
    pdu.push(SID_SECURITY_ACCESS);
    pdu.push(level.wrapping_add(1));
    pdu.extend_from_slice(key);
    pdu
}

/// RoutineControl(0x31). `31 <action> <routine_hi> <routine_lo> <data…>`
///
/// `action`은 [`ROUTINE_START`]/[`ROUTINE_STOP`]/[`ROUTINE_REQUEST_RESULTS`] 중 하나다.
/// `data`(routineControlOptionRecord)는 루틴마다 다르며 없어도 된다.
pub fn routine_control(action: u8, routine_id: u16, data: &[u8]) -> Vec<u8> {
    let mut pdu = Vec::with_capacity(4 + data.len());
    pdu.push(SID_ROUTINE_CONTROL);
    pdu.push(action);
    pdu.extend_from_slice(&routine_id.to_be_bytes());
    pdu.extend_from_slice(data);
    pdu
}

/// TesterPresent(0x3E) — **응답을 요구하는** 형태. `3E 00`
///
/// 연결이 살아 있는지 확인할 때 쓴다. 세션 유지 목적이라면 응답이 필요 없으므로
/// [`tester_present_suppressed`] 쪽이 맞다.
pub fn tester_present() -> Vec<u8> {
    vec![SID_TESTER_PRESENT, 0x00]
}

/// TesterPresent(0x3E) — **응답을 요구하지 않는** 형태. `3E 80`
///
/// S3 타이머(기본 5초)를 되감아 확장/프로그래밍 세션이 기본 세션으로 떨어지지 않게 하는 용도라,
/// 주기적으로 계속 나간다. 매번 응답을 받으면 그 왕복이 진짜 요청과 뒤엉키므로 **억제 비트를
/// 세운다**([`SUPPRESS_POSITIVE_RESPONSE`]).
///
/// ⚠️ 이 요청을 보낸 뒤 응답을 기다리면 안 된다 — 성공 시 아무것도 오지 않는다.
pub fn tester_present_suppressed() -> Vec<u8> {
    vec![SID_TESTER_PRESENT, SUPPRESS_POSITIVE_RESPONSE]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_control_request_carries_the_session_as_its_subfunction() {
        assert_eq!(session_control(SESSION_EXTENDED), vec![0x10, 0x03]);
        assert_eq!(session_control(SESSION_PROGRAMMING), vec![0x10, 0x02]);
        // 제조사 고유 범위도 그대로 실려야 한다 — enum으로 닫지 않은 이유다.
        assert_eq!(session_control(0x4F), vec![0x10, 0x4F]);
    }

    #[test]
    fn an_ecu_reset_request_carries_the_reset_type() {
        assert_eq!(ecu_reset(RESET_HARD), vec![0x11, 0x01]);
        assert_eq!(ecu_reset(RESET_SOFT), vec![0x11, 0x03]);
    }

    /// DID는 **빅엔디안 2바이트**다. 뒤집히면 ECU가 전혀 다른 DID를 읽거나 거절한다.
    #[test]
    fn a_did_is_written_big_endian() {
        assert_eq!(read_data_by_id(0xF190), vec![0x22, 0xF1, 0x90]);
        assert_eq!(read_data_by_id(0x1234), vec![0x22, 0x12, 0x34]);
    }

    /// 0x22는 한 요청에 DID를 여러 개 담는다. 응답도 같은 순서로 이어 붙어 온다.
    #[test]
    fn several_dids_go_out_in_the_order_they_were_given() {
        assert_eq!(
            read_data_by_ids(&[0xF190, 0x1234, 0xF187]),
            vec![0x22, 0xF1, 0x90, 0x12, 0x34, 0xF1, 0x87]
        );
    }

    /// 빈 목록은 막지 않는다 — 일부러 잘못된 요청을 보내 ECU 반응을 보는 것도 진단 도구의 쓰임이다.
    #[test]
    fn an_empty_did_list_still_produces_the_bare_service_byte() {
        assert_eq!(read_data_by_ids(&[]), vec![0x22]);
    }

    /// **이 함수가 존재하는 이유**: 키 단계는 시드 단계 + 1이다. 호출부가 직접 더하게 두면
    /// 한쪽만 고쳤을 때 조용히 어긋나 NRC 0x24(요청 순서 오류)로만 드러난다.
    #[test]
    fn the_send_key_step_is_one_above_the_seed_step() {
        assert_eq!(security_access_request_seed(0x01), vec![0x27, 0x01]);
        assert_eq!(
            security_access_send_key(0x01, &[0xDE, 0xAD, 0xBE, 0xEF]),
            vec![0x27, 0x02, 0xDE, 0xAD, 0xBE, 0xEF],
            "같은 level(0x01)을 넘겼는데 키 단계가 0x02로 나가야 한다"
        );
        // 상위 레벨도 같은 규칙이다.
        assert_eq!(security_access_send_key(0x11, &[0x00]), vec![0x27, 0x12, 0x00]);
    }

    #[test]
    fn a_routine_control_request_puts_the_routine_id_after_the_action() {
        assert_eq!(
            routine_control(ROUTINE_START, 0xFF00, &[]),
            vec![0x31, 0x01, 0xFF, 0x00],
            "옵션 데이터가 없으면 4바이트로 끝난다"
        );
        assert_eq!(
            routine_control(ROUTINE_REQUEST_RESULTS, 0x0203, &[0xAA, 0xBB]),
            vec![0x31, 0x03, 0x02, 0x03, 0xAA, 0xBB]
        );
    }

    /// 세션 유지용은 **응답을 요구하지 않는다**. 이 비트를 빠뜨리면 주기적 keepalive마다 응답이
    /// 돌아와 진짜 요청의 왕복과 뒤엉킨다.
    #[test]
    fn only_the_suppressed_tester_present_sets_the_high_bit() {
        assert_eq!(tester_present(), vec![0x3E, 0x00]);
        assert_eq!(tester_present_suppressed(), vec![0x3E, 0x80]);
        assert_eq!(
            tester_present_suppressed()[1] & SUPPRESS_POSITIVE_RESPONSE,
            SUPPRESS_POSITIVE_RESPONSE
        );
        assert_eq!(
            tester_present()[1] & SUPPRESS_POSITIVE_RESPONSE,
            0,
            "응답을 요구하는 쪽에 억제 비트가 서면 영영 타임아웃만 난다"
        );
    }
}
