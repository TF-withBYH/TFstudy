//! ISO-TP의 PCI(Protocol Control Information) 인코딩·디코딩.
//!
//! 프로토콜 지식을 여기 한 곳에 모으고, [`socket`](super::socket)은 순서와 타이머만 다룬다.
//! 이 모듈은 채널도 스레드도 모르는 **순수 함수 묶음**이라 바이트 수준 오류가 타이밍 테스트에
//! 섞이지 않는다.
//!
//! # 주소 지정은 Normal만이다
//! PCI가 데이터 **0번 바이트부터** 시작한다고 가정한다. Extended/Mixed는 0번 바이트가 주소가
//! 되어 모든 오프셋이 1씩 밀리는데, 지금 그렇게 통신할 상대가 없어 넣지 않았다. 넣게 되면
//! 인코더/디코더 전체에 분기가 생기므로 **이 모듈 안에서** 처리할 것 — socket으로 새어 나가면
//! 타이머 로직과 뒤엉킨다.
//!
//! # 만드는 프레임의 길이는 8 또는 64뿐이다
//! CAN FD의 DLC는 9~11 같은 길이를 표현하지 못하고 12/16/20/24/32/48/64 스텝만 갖는다. 이
//! 계층은 그 중간 스텝을 쓰지 않기로 했으므로, **8을 넘는 프레임은 패딩 설정과 무관하게 64까지
//! 채운다.** 8 이하는 패딩 설정을 따른다(끄면 실제 길이 그대로 = Classic CAN의 흔한 방식).
//!
//! 반대로 **읽을 때는 길이에 관대하다** — 상대가 12/16/… 로 보내와도 그대로 받아들인다. 제약은
//! 우리가 만드는 쪽에만 건다.
//!
//! # 한 번에 4095바이트까지다
//! FF의 길이 필드는 12비트이고, 그보다 긴 전송을 위한 **32비트 escape는 구현하지 않았다** —
//! 보내지도 받지도 않는다([`FF_DL_MAX_12BIT`]). 리프로그래밍은 `TransferData` 블록 단위로
//! 쪼개져 오고 그 크기는 `RequestDownload` 응답이 정하므로, 이 상한에 맞춰 요청하면 된다.
//! 넣기로 한다면 인코더·디코더·가짜 ECU 세 곳에 같은 분기가 동시에 생긴다는 점을 감안할 것.

use std::time::Duration;

use crate::can::frame::CAN_MAX_DLEN;
use crate::isotp::error::IsoTpError;

/// Classic CAN 한 프레임의 데이터 길이.
pub const CLASSIC_DLEN: usize = 8;
/// CAN FD 한 프레임의 최대 데이터 길이.
pub const FD_DLEN: usize = CAN_MAX_DLEN;

/// SF 하나에 담을 수 있는 최대 페이로드 (Classic, PCI 1바이트).
pub const SF_MAX_CLASSIC: usize = CLASSIC_DLEN - 1;
/// SF 하나에 담을 수 있는 최대 페이로드 (FD escape SF, PCI 2바이트).
pub const SF_MAX_FD: usize = FD_DLEN - 2;

/// 한 번에 주고받을 수 있는 최대 페이로드 = FF의 길이 필드(12비트)가 표현할 수 있는 상한.
///
/// **32비트 escape를 쓰지 않기로 한 결과가 곧 이 상한이다**(모듈 문서 참고). 이 값이 상한이라는
/// 사실이 재조립 버퍼의 크기도 함께 묶어 준다 — 길이를 12비트밖에 못 읽으니 상대가 잘못된 FF
/// 하나로 거대한 할당을 유발하는 경로가 아예 없다.
pub const FF_DL_MAX_12BIT: usize = 4095;

/// 예약된 STmin 값이 왔을 때 대신 쓰는 값(규격이 정한 처리). 127ms.
const ST_MIN_RESERVED_FALLBACK: u64 = 0x7F;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowStatus {
    ContinueToSend,
    Wait,
    Overflow,
}

impl FlowStatus {
    const fn bits(self) -> u8 {
        match self {
            Self::ContinueToSend => 0,
            Self::Wait => 1,
            Self::Overflow => 2,
        }
    }
}

/// 한 프레임이 담고 있는 ISO-TP PDU.
///
/// 데이터는 프레임 버퍼를 그대로 빌린다 — 프레임당 `Vec`을 만들면 CF 586개짜리 버스트에서
/// 그만큼의 할당이 생긴다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pdu<'a> {
    Single {
        data: &'a [u8],
    },
    First {
        total_len: usize,
        data: &'a [u8],
    },
    Consecutive {
        sn: u8,
        /// **패딩이 붙어 있을 수 있다.** 마지막 CF는 남은 바이트 수만 유효하므로, 받는 쪽이
        /// 남은 길이만큼만 잘라 써야 한다.
        data: &'a [u8],
    },
    FlowControl {
        status: FlowStatus,
        block_size: u8,
        st_min: u8,
    },
}

/// CF 하나가 실을 수 있는 페이로드 크기.
pub const fn cf_capacity(fd: bool) -> usize {
    if fd {
        FD_DLEN - 1
    } else {
        CLASSIC_DLEN - 1
    }
}

/// SF 하나가 실을 수 있는 최대 페이로드.
pub const fn sf_capacity(fd: bool) -> usize {
    if fd {
        SF_MAX_FD
    } else {
        SF_MAX_CLASSIC
    }
}

/// STmin 원시값을 시간으로. 0x00–0x7F는 ms, 0xF1–0xF9는 100–900µs, 나머지는 예약값이라
/// 규격대로 최댓값(127ms)으로 취급한다.
pub fn st_min_to_duration(raw: u8) -> Duration {
    match raw {
        0x00..=0x7F => Duration::from_millis(raw as u64),
        0xF1..=0xF9 => Duration::from_micros((raw & 0x0F) as u64 * 100),
        _ => Duration::from_millis(ST_MIN_RESERVED_FALLBACK),
    }
}

/// 프레임을 규정 길이까지 채운다.
///
/// 8을 넘는 프레임은 **패딩 설정과 무관하게** 채운다 — 그러지 않으면 DLC로 표현할 수 없는
/// 길이가 나온다(모듈 문서 참고).
fn finish(out: &mut Vec<u8>, pad: Option<u8>) {
    if out.len() > CLASSIC_DLEN {
        out.resize(FD_DLEN, pad.unwrap_or(0));
    } else if let Some(byte) = pad {
        out.resize(CLASSIC_DLEN, byte);
    }
}

/// SingleFrame 하나를 만든다. 페이로드가 SF에 안 들어가면 [`IsoTpError::TooLarge`].
pub fn encode_single(out: &mut Vec<u8>, payload: &[u8], fd: bool, pad: Option<u8>) -> Result<(), IsoTpError> {
    if payload.is_empty() {
        return Err(IsoTpError::EmptyPayload);
    }
    if payload.len() <= SF_MAX_CLASSIC {
        out.push(payload.len() as u8);
    } else if fd && payload.len() <= SF_MAX_FD {
        // escape SF: 길이 니블을 0으로 두고 다음 바이트에 실제 길이를 싣는다.
        out.push(0x00);
        out.push(payload.len() as u8);
    } else {
        return Err(IsoTpError::TooLarge(payload.len()));
    }
    out.extend_from_slice(payload);
    finish(out, pad);
    Ok(())
}

/// FirstFrame 하나를 만든다. 반환값은 이 프레임에 실린 페이로드 바이트 수다.
///
/// FF는 항상 꽉 차므로 패딩 인자가 없다. 길이 필드가 12비트뿐이라 [`FF_DL_MAX_12BIT`]를 넘는
/// 페이로드는 실을 방법이 없다.
pub fn encode_first(out: &mut Vec<u8>, payload: &[u8], fd: bool) -> Result<usize, IsoTpError> {
    let total = payload.len();
    if total > FF_DL_MAX_12BIT {
        return Err(IsoTpError::TooLarge(total));
    }
    out.push(0x10 | ((total >> 8) as u8 & 0x0F));
    out.push(total as u8);

    let capacity = if fd { FD_DLEN } else { CLASSIC_DLEN };
    let n = (capacity - 2).min(total);
    out.extend_from_slice(&payload[..n]);
    Ok(n)
}

/// ConsecutiveFrame 하나를 만든다. `sn`은 하위 4비트만 쓰인다.
pub fn encode_consecutive(out: &mut Vec<u8>, sn: u8, chunk: &[u8], pad: Option<u8>) {
    out.push(0x20 | (sn & 0x0F));
    out.extend_from_slice(chunk);
    finish(out, pad);
}

/// FlowControl 하나를 만든다.
pub fn encode_flow_control(out: &mut Vec<u8>, status: FlowStatus, block_size: u8, st_min: u8, pad: Option<u8>) {
    out.push(0x30 | status.bits());
    out.push(block_size);
    out.push(st_min);
    finish(out, pad);
}

/// 프레임 데이터에서 PDU를 읽어낸다.
pub fn decode(data: &[u8]) -> Result<Pdu<'_>, IsoTpError> {
    let Some(&pci) = data.first() else {
        return Err(IsoTpError::Truncated);
    };

    match pci >> 4 {
        0x0 => {
            let (offset, len) = match (pci & 0x0F) as usize {
                // 길이 니블이 0이면 escape SF다. 두 번째 바이트가 실제 길이.
                0 => (2, *data.get(1).ok_or(IsoTpError::Truncated)? as usize),
                len => (1, len),
            };
            if len == 0 {
                return Err(IsoTpError::BadPci(pci));
            }
            let end = offset + len;
            if end > data.len() {
                return Err(IsoTpError::Truncated);
            }
            Ok(Pdu::Single {
                data: &data[offset..end],
            })
        }
        0x1 => {
            let low = *data.get(1).ok_or(IsoTpError::Truncated)? as usize;
            let total_len = ((pci & 0x0F) as usize) << 8 | low;
            if total_len == 0 {
                // 12비트 길이가 0이면 32비트 escape다 — 상한을 4095로 둔 이상 받지 않는다.
                // 조용히 무시하면 뒤따라오는 CF가 순번 오류로만 보여 원인이 안 드러난다.
                return Err(IsoTpError::EscapeNotSupported);
            }
            if data.len() <= 2 {
                return Err(IsoTpError::Truncated);
            }
            Ok(Pdu::First {
                total_len,
                data: &data[2..],
            })
        }
        0x2 => Ok(Pdu::Consecutive {
            sn: pci & 0x0F,
            data: &data[1..],
        }),
        0x3 => {
            let bytes = data.get(1..3).ok_or(IsoTpError::Truncated)?;
            let status = match pci & 0x0F {
                0 => FlowStatus::ContinueToSend,
                1 => FlowStatus::Wait,
                2 => FlowStatus::Overflow,
                _ => return Err(IsoTpError::BadPci(pci)),
            };
            Ok(Pdu::FlowControl {
                status,
                block_size: bytes[0],
                st_min: bytes[1],
            })
        }
        _ => Err(IsoTpError::BadPci(pci)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(f: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut out = Vec::new();
        f(&mut out);
        out
    }

    #[test]
    fn a_short_payload_becomes_a_single_frame() {
        let out = encoded(|out| encode_single(out, &[0x22, 0xF1, 0x90], false, Some(0xAA)).unwrap());

        assert_eq!(out[0], 0x03, "PCI 니블이 곧 길이다");
        assert_eq!(&out[1..4], &[0x22, 0xF1, 0x90]);
        assert_eq!(out.len(), CLASSIC_DLEN, "패딩을 켜면 8바이트로 채운다");
        assert_eq!(&out[4..], &[0xAA; 4], "패딩 바이트가 설정값이어야 한다");
    }

    /// 패딩을 끄면 Classic 프레임은 실제 길이 그대로 나간다 — 버스 부하를 줄이는 흔한 방식이다.
    #[test]
    fn padding_can_be_turned_off_for_short_frames() {
        let out = encoded(|out| encode_single(out, &[0x01, 0x02], false, None).unwrap());
        assert_eq!(out, vec![0x02, 0x01, 0x02]);
    }

    #[test]
    fn a_payload_too_big_for_a_classic_single_frame_is_rejected() {
        let mut out = Vec::new();
        assert_eq!(
            encode_single(&mut out, &[0u8; 8], false, None),
            Err(IsoTpError::TooLarge(8)),
            "Classic SF는 7바이트가 상한이다"
        );
    }

    /// FD에서는 8~62바이트도 SF 하나로 간다 (escape SF).
    #[test]
    fn an_fd_single_frame_uses_the_escape_length_field() {
        let payload = [0x5A; 20];
        let out = encoded(|out| encode_single(out, &payload, true, Some(0x00)).unwrap());

        assert_eq!(out[0], 0x00, "길이 니블이 0이어야 escape로 읽힌다");
        assert_eq!(out[1], 20);
        assert_eq!(out.len(), FD_DLEN, "8을 넘으면 64까지 채운다");

        let Pdu::Single { data } = decode(&out).unwrap() else {
            panic!("SF로 읽혀야 한다");
        };
        assert_eq!(data, &payload, "패딩이 데이터로 새면 안 된다");
    }

    /// **이번 범위의 핵심 제약**: DLC 스텝(12/16/20/24/32/48)을 만들지 않는다.
    #[test]
    fn generated_frames_are_only_ever_eight_or_sixty_four_bytes() {
        for len in 1..=SF_MAX_FD {
            let payload = vec![0x11; len];
            let sf = encoded(|out| encode_single(out, &payload, true, Some(0x00)).unwrap());
            assert!(
                sf.len() == CLASSIC_DLEN || sf.len() == FD_DLEN,
                "SF {len}바이트 → CAN_DL {}",
                sf.len()
            );
        }
        for len in 1..=cf_capacity(true) {
            let chunk = vec![0x22; len];
            // 패딩을 껐는데도 8을 넘으면 64까지 채워야 한다 — 그 사이 길이는 DLC가 없다.
            let cf = encoded(|out| encode_consecutive(out, 1, &chunk, None));
            assert!(
                cf.len() <= CLASSIC_DLEN || cf.len() == FD_DLEN,
                "CF {len}바이트 → CAN_DL {}",
                cf.len()
            );
        }
    }

    #[test]
    fn a_first_frame_carries_the_total_length_in_twelve_bits() {
        let payload = vec![0x33; 100];
        let mut out = Vec::new();
        let carried = encode_first(&mut out, &payload, false).unwrap();

        assert_eq!(out[0], 0x10, "상위 니블 1 + 길이 상위 니블 0");
        assert_eq!(out[1], 100);
        assert_eq!(carried, 6, "Classic FF는 6바이트를 싣는다");
        assert_eq!(out.len(), CLASSIC_DLEN, "FF는 항상 꽉 찬다");

        let Pdu::First { total_len, data } = decode(&out).unwrap() else {
            panic!("FF로 읽혀야 한다");
        };
        assert_eq!(total_len, 100);
        assert_eq!(data, &payload[..6]);
    }

    #[test]
    fn twelve_bit_lengths_use_both_nibble_and_byte() {
        let payload = vec![0u8; FF_DL_MAX_12BIT];
        let mut out = Vec::new();
        encode_first(&mut out, &payload, false).unwrap();

        assert_eq!(out[0], 0x1F);
        assert_eq!(out[1], 0xFF);
        let Pdu::First { total_len, .. } = decode(&out).unwrap() else {
            panic!("FF로 읽혀야 한다");
        };
        assert_eq!(total_len, FF_DL_MAX_12BIT);
    }

    /// 길이 필드가 12비트뿐이므로 4095를 넘기면 **FD에서도** 실을 방법이 없다. 조용히 잘리면
    /// 상대가 받다 만 데이터를 정상으로 오해한다.
    #[test]
    fn payloads_beyond_the_twelve_bit_limit_are_rejected_on_both_classic_and_fd() {
        let payload = vec![0u8; FF_DL_MAX_12BIT + 1];
        for fd in [false, true] {
            let mut out = Vec::new();
            assert_eq!(
                encode_first(&mut out, &payload, fd),
                Err(IsoTpError::TooLarge(FF_DL_MAX_12BIT + 1)),
                "fd={fd}"
            );
        }
    }

    /// 상대가 32비트 escape로 말을 걸어오면 **그 사실이 그대로 드러나야** 한다. 조용히 무시하면
    /// 뒤따라오는 CF가 순번 오류로만 보여 원인을 찾을 수 없다.
    #[test]
    fn an_escape_first_frame_is_reported_as_unsupported() {
        let mut ff = vec![0x10, 0x00];
        ff.extend_from_slice(&(5_000u32).to_be_bytes());
        ff.resize(FD_DLEN, 0);

        assert_eq!(decode(&ff), Err(IsoTpError::EscapeNotSupported));
    }

    #[test]
    fn consecutive_frames_carry_their_sequence_number() {
        let out = encoded(|out| encode_consecutive(out, 5, &[0x01, 0x02], Some(0xCC)));
        assert_eq!(out[0], 0x25);

        let Pdu::Consecutive { sn, data } = decode(&out).unwrap() else {
            panic!("CF로 읽혀야 한다");
        };
        assert_eq!(sn, 5);
        assert_eq!(&data[..2], &[0x01, 0x02]);
        assert_eq!(data.len(), CLASSIC_DLEN - 1, "패딩은 여기서 걸러내지 않는다");
    }

    /// SN은 15 다음 0으로 감긴다. **감김은 정상이지 오류가 아니다.**
    #[test]
    fn sequence_numbers_wrap_after_fifteen() {
        for sn in 0..=15u8 {
            let out = encoded(|out| encode_consecutive(out, sn, &[0xFF], None));
            let Pdu::Consecutive { sn: got, .. } = decode(&out).unwrap() else {
                panic!("CF로 읽혀야 한다");
            };
            assert_eq!(got, sn);
        }
        // 16은 하위 4비트만 남아 0이 된다 — 송신부의 감김과 같은 규칙이다.
        let out = encoded(|out| encode_consecutive(out, 16, &[0xFF], None));
        assert_eq!(out[0], 0x20);
    }

    #[test]
    fn flow_control_round_trips() {
        for (status, bits) in [
            (FlowStatus::ContinueToSend, 0x30),
            (FlowStatus::Wait, 0x31),
            (FlowStatus::Overflow, 0x32),
        ] {
            let out = encoded(|out| encode_flow_control(out, status, 8, 0x14, Some(0x00)));
            assert_eq!(out[0], bits);
            assert_eq!(out.len(), CLASSIC_DLEN);

            let Pdu::FlowControl {
                status: got,
                block_size,
                st_min,
            } = decode(&out).unwrap()
            else {
                panic!("FC로 읽혀야 한다");
            };
            assert_eq!(got, status);
            assert_eq!(block_size, 8);
            assert_eq!(st_min, 0x14);
        }
    }

    #[test]
    fn st_min_covers_milliseconds_microseconds_and_reserved_values() {
        assert_eq!(st_min_to_duration(0x00), Duration::ZERO);
        assert_eq!(st_min_to_duration(0x14), Duration::from_millis(20));
        assert_eq!(st_min_to_duration(0x7F), Duration::from_millis(127));
        assert_eq!(st_min_to_duration(0xF1), Duration::from_micros(100));
        assert_eq!(st_min_to_duration(0xF9), Duration::from_micros(900));
        // 예약값은 규격대로 최댓값처럼 다룬다 — 임의로 0으로 보면 상대를 밀어붙이게 된다.
        assert_eq!(st_min_to_duration(0x80), Duration::from_millis(127));
        assert_eq!(st_min_to_duration(0xFA), Duration::from_millis(127));
    }

    #[test]
    fn malformed_frames_are_rejected_instead_of_guessed() {
        assert_eq!(decode(&[]), Err(IsoTpError::Truncated));
        assert_eq!(decode(&[0x40]), Err(IsoTpError::BadPci(0x40)), "정의되지 않은 PCI");
        assert_eq!(decode(&[0x33, 0, 0]), Err(IsoTpError::BadPci(0x33)), "예약 FS");
        assert_eq!(
            decode(&[0x05, 0x01]),
            Err(IsoTpError::Truncated),
            "SF가 가리키는 길이보다 짧다"
        );
        assert_eq!(decode(&[0x10]), Err(IsoTpError::Truncated), "FF 길이 바이트가 없다");
        assert_eq!(decode(&[0x10, 0x05]), Err(IsoTpError::Truncated), "FF에 데이터가 없다");
        assert_eq!(decode(&[0x30, 0x00]), Err(IsoTpError::Truncated), "FC가 3바이트 미만");
        assert_eq!(
            decode(&[0x00, 0x00]),
            Err(IsoTpError::BadPci(0x00)),
            "길이 0인 SF는 무효"
        );
    }
}
