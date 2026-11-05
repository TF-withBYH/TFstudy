//! UDS 요청 하나를 **끝까지 왕복시키는** 곳. 요청 PDU를 받아 응답 PDU를 돌려준다.
//!
//! # 이 모듈만 `isotp`를 안다
//! `uds`의 나머지(`db`/`rdbi`/`nrc`/`request`)는 `&[u8]` PDU만 다루는 순수 계층이고, 그 성질 덕에
//! 어느 전송로에서 온 바이트든 그대로 해석할 수 있다. 그 불변식을 지키기 위해 **ISO-TP를 아는
//! 코드는 이 파일 하나로 가둔다** — 오류 타입도 [`UdsError`]에 섞지 않고 [`UdsClientError`]로
//! 따로 둔 이유가 그것이다.
//!
//! 위로는 여전히 아무것도 모른다. **스레드도 UI도 MCP도 모르고**, 블로킹 함수일 뿐이다.
//! "언제 부를 것인가"와 "누가 부를 것인가"는 [`crate::diag_service`]의 몫이다.
//!
//! # 여기서 해결하는 것
//! | 문제 | 처리 |
//! |---|---|
//! | NRC 0x78(응답 대기) | 실패가 아니라 **더 기다리라는 뜻**이라 `P2*`로 다시 기다린다 (아래) |
//! | 그 밖의 부정 응답 | [`UdsClientError::Negative`]로 올린다 — 호출부가 NRC를 그대로 볼 수 있어야 한다 |
//! | 엉뚱한 서비스의 응답 | 요청 SID + 0x40과 대조해 걸러낸다 |
//! | 직전 통신의 잔여 응답 | 보내기 **전에** 진단 채널을 비운다 (아래) |

use std::time::Duration;

use crate::isotp::error::IsoTpError;
use crate::isotp::socket::IsoTpSocket;
use crate::uds::error::UdsError;
use crate::uds::nrc::{parse_negative, positive_response, NegativeResponse};

/// 요청 왕복에 쓰는 시간값.
///
/// ISO 14229-1의 이름을 그대로 쓴다 — 규격서와 대조할 수 있어야 하기 때문이다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UdsTiming {
    /// `P2_client` — 요청을 보낸 뒤 첫 응답까지 기다리는 시간.
    ///
    /// 규격의 서버 측 기본값(`P2_server`)은 50ms지만, 그 값을 그대로 쓰면 버스가 붐비거나 ECU가
    /// 느릴 때 거짓 타임아웃이 난다. 테스터는 **서버 기본값보다 넉넉하게** 잡는 것이 관례다.
    pub p2: Duration,
    /// `P2*_client` — NRC 0x78을 받은 뒤 다음 응답까지 기다리는 시간. 규격 기본값이 5초다.
    ///
    /// 플래시 소거처럼 오래 걸리는 작업에서 ECU가 이 간격으로 0x78을 계속 보내며 시간을 번다.
    pub p2_star: Duration,
    /// 0x78을 몇 번까지 받아 줄 것인가.
    ///
    /// 상한이 없으면 ECU가 0x78만 반복하는 고장 상태에서 **영원히 돌아오지 않는다**. 기본값
    /// 30회는 최악 조건에서 `30 × p2_star`(약 150초)라, 플래시 소거는 통과하고 무한 대기는 막는다.
    pub max_pending: u32,
}

impl Default for UdsTiming {
    fn default() -> Self {
        Self {
            p2: Duration::from_millis(500),
            p2_star: Duration::from_millis(5000),
            max_pending: 30,
        }
    }
}

/// 요청 왕복이 실패하는 방식.
///
/// [`CanError`](crate::can::error::CanError)/[`IsoTpError`]/[`FwError`](crate::fw::error::FwError)와
/// 같은 방침이다 — 평범한 enum이라 UI는 `to_string()`만 하면 된다.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UdsClientError {
    /// ECU가 요청을 거부했다. **0x78은 여기 오지 않는다** — 그건 재시도로 처리된다.
    ///
    /// 이걸 오류로 올리는 것이 맞는 이유: 부정 응답은 "통신은 됐지만 이 요청은 안 된다"는 뜻이라,
    /// 값을 기대한 호출부가 빈손으로 돌아가야 한다. NRC 원본은 담아 두므로 화면은 이유를 그대로
    /// 보여 줄 수 있다([`NegativeResponse::describe`]).
    #[error("{}", .0.describe())]
    Negative(NegativeResponse),
    /// 전송 계층에서 실패했다 (타임아웃·CF 순번 오류·송신 실패 등).
    #[error("{0}")]
    Transport(#[from] IsoTpError),
    /// 0x78만 [`UdsTiming::max_pending`]회 넘게 반복해서 왔다.
    #[error("ECU가 응답 대기(0x78)만 {limit}회 반복했습니다")]
    TooManyPending { limit: u32 },
    /// 응답이 오긴 했는데 읽을 수 없다 (빈 PDU, 엉뚱한 서비스의 응답 등).
    #[error("{0}")]
    Decode(#[from] UdsError),
}

/// ISO-TP 소켓 위에서 UDS 요청을 왕복시키는 손잡이.
///
/// **블로킹이다.** 전용 스레드에서 부르는 것을 전제로 하며, UI 스레드에서 직접 부르면 응답이 올
/// 때까지 프레임이 멎는다 — 프레임이 멎으면 CAN 채널이 차서 진짜 유실이 난다
/// (§[`crate::can::rx`]). 그래서 UI는 [`crate::diag_service`]를 거친다.
pub struct UdsClient {
    socket: IsoTpSocket,
    timing: UdsTiming,
}

impl UdsClient {
    pub fn new(socket: IsoTpSocket) -> Self {
        Self {
            socket,
            timing: UdsTiming::default(),
        }
    }

    pub fn with_timing(mut self, timing: UdsTiming) -> Self {
        self.timing = timing;
        self
    }

    pub fn timing(&self) -> &UdsTiming {
        &self.timing
    }

    pub fn set_timing(&mut self, timing: UdsTiming) {
        self.timing = timing;
    }

    /// 소켓 설정(요청/응답 ID, FD, 패딩)을 바꾸려면 이쪽으로.
    pub fn socket_mut(&mut self) -> &mut IsoTpSocket {
        &mut self.socket
    }

    pub fn socket(&self) -> &IsoTpSocket {
        &self.socket
    }

    /// 요청 PDU를 보내고 **긍정 응답 PDU**를 받아 온다.
    ///
    /// `pdu`는 [`crate::uds::request`]가 만든 것이고, 돌려주는 것은 SID를 포함한 응답 PDU 전체다
    /// (`62 F1 90 …` 꼴). 그대로 [`parse_rdbi_response`](crate::uds::rdbi::parse_rdbi_response)에
    /// 넘길 수 있다.
    ///
    /// # 보내기 전에 채널을 비운다
    /// 직전 요청이 타임아웃으로 끝났다면 그 응답이 **뒤늦게** 도착해 채널에 남아 있을 수 있다.
    /// 안 비우면 이번 요청이 그것을 자기 응답으로 집어, 한 번 어긋난 뒤로는 계속 한 박자씩 밀린
    /// 값을 보게 된다 — 진단 도구에서 가장 찾기 어려운 종류의 버그다.
    ///
    /// # 0x78은 실패가 아니다
    /// ECU가 "받았고 처리 중"이라고 알리는 것이라, `P2*`로 시간을 늘려 다시 기다린다. 대기 중에
    /// ECU가 0x78을 여러 번 보내는 것도 정상이다(플래시 소거가 대표적).
    pub fn request(&mut self, pdu: &[u8]) -> Result<Vec<u8>, UdsClientError> {
        let &sid = pdu.first().ok_or(UdsError::EmptyPdu)?;
        let expected = positive_response(sid);

        self.socket.clear();
        let mut response = self.socket.request(pdu, self.timing.p2)?;

        let mut pending = 0u32;
        loop {
            match parse_negative(&response) {
                Some(neg) if neg.is_response_pending() => {
                    pending += 1;
                    if pending > self.timing.max_pending {
                        return Err(UdsClientError::TooManyPending {
                            limit: self.timing.max_pending,
                        });
                    }
                    // 보내지 않고 **받기만** 한다 — 요청을 다시 내면 ECU가 처음부터 다시 한다.
                    response = self.socket.recv(self.timing.p2_star)?;
                }
                Some(neg) => return Err(UdsClientError::Negative(neg)),
                None => break,
            }
        }

        match response.first() {
            Some(&got) if got == expected => Ok(response),
            Some(&got) => Err(UdsError::UnexpectedService { expected, got }.into()),
            None => Err(UdsError::EmptyPdu.into()),
        }
    }

    /// 응답을 요구하지 않는 요청을 내보낸다 (억제 비트가 선 요청).
    ///
    /// [`tester_present_suppressed`](crate::uds::request::tester_present_suppressed)처럼 성공 시
    /// ECU가 **아무것도 보내지 않는** 요청 전용이다. 여기서 응답을 기다리면 반드시 타임아웃이 난다.
    ///
    /// ⚠️ 실패했을 때만 부정 응답이 오는데, 그건 다음 요청의 [`request`](Self::request)가 채널을
    /// 비우면서 버린다. 세션 유지가 실패했다는 사실은 **다음 진짜 요청이 NRC 0x7F로 거부되는
    /// 것으로** 드러난다 — 그 편이 keepalive마다 오류를 올리는 것보다 조용하고 정확하다.
    pub fn send_no_response(&mut self, pdu: &[u8]) -> Result<(), UdsClientError> {
        self.socket.send(pdu)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::can::diag::{diag_channel, DiagFilter, DiagRouter};
    use crate::can::frame::{CanFrame, FrameFlags};
    use crate::can::tx::{CanTx, CanTxStats};
    use crate::isotp::socket::{IsoTpConfig, IsoTpTiming};
    use crate::uds::request;
    use crossbeam_channel::{bounded, Receiver};
    use std::sync::Arc;
    use std::thread::JoinHandle;

    const REQ: u32 = 0x7E0;
    const RES: u32 = 0x7E8;

    /// 타임아웃을 확인하는 테스트가 몇 초씩 서 있지 않게 한다.
    fn fast_timing() -> UdsTiming {
        UdsTiming {
            p2: Duration::from_millis(120),
            p2_star: Duration::from_millis(200),
            max_pending: 3,
        }
    }

    /// io 스레드 없이 클라이언트만 떼어 본다. 반환값은 (클라이언트, 우리가 보낸 프레임, 상대 통로).
    ///
    /// `isotp::socket`의 같은 이름 헬퍼와 같은 방식이다 — 라우터에 직접 프레임을 넣으므로
    /// 소스도 수신 스레드도 필요 없다.
    fn bench() -> (UdsClient, Receiver<CanFrame>, DiagRouter) {
        let (tx_send, tx_recv) = bounded(1024);
        let tx = CanTx::new(tx_send, Arc::new(CanTxStats::default()));

        let filter = Arc::new(DiagFilter::default());
        filter.set_ids(&[REQ, RES]);
        let (router, link) = diag_channel(filter);

        let cfg = IsoTpConfig::new(REQ, RES).with_timing(IsoTpTiming {
            n_bs: Duration::from_millis(80),
            n_cr: Duration::from_millis(80),
        });
        let client = UdsClient::new(IsoTpSocket::new(tx, link, cfg)).with_timing(fast_timing());

        (client, tx_recv, router)
    }

    /// 페이로드를 단일 프레임(SF)으로 감싼다. **PCI를 손으로 만든다** — 검증 대상과 같은 인코더로
    /// 시험 데이터를 만들면 인코더가 틀려도 왕복이 성립한다(`source_scripted`와 같은 이유).
    fn sf(payload: &[u8]) -> Vec<u8> {
        let mut frame = vec![payload.len() as u8];
        frame.extend_from_slice(payload);
        frame.resize(8, 0x00);
        frame
    }

    /// 요청이 실제로 나간 **뒤에** 응답들을 차례로 흘려 넣는다.
    ///
    /// `request()`가 보내기 전에 채널을 비우므로 미리 넣어 두면 지워진다 — 그 동작이 이 헬퍼가
    /// 필요한 이유이자, `a_late_reply_from_a_previous_request_is_not_read_as_this_ones`가 지키는 성질이다.
    fn reply_after_request(
        sent: Receiver<CanFrame>,
        router: DiagRouter,
        replies: Vec<Vec<u8>>,
    ) -> JoinHandle<CanFrame> {
        std::thread::spawn(move || {
            let request = sent
                .recv_timeout(Duration::from_secs(3))
                .expect("요청 프레임이 나가야 한다");
            for payload in replies {
                router.route(&[CanFrame::new(0, RES, &sf(&payload), FrameFlags::NONE, 0)]);
            }
            request
        })
    }

    #[test]
    fn a_positive_response_comes_back_whole_with_its_service_byte() {
        let (mut client, sent, router) = bench();
        let replies = vec![vec![0x62, 0xF1, 0x90, 0x41, 0x42]];
        let handle = reply_after_request(sent, router, replies);

        let response = client
            .request(&request::read_data_by_id(0xF190))
            .expect("긍정 응답이다");

        assert_eq!(
            response,
            vec![0x62, 0xF1, 0x90, 0x41, 0x42],
            "SID를 포함한 PDU 전체가 와야 한다"
        );
        let request_frame = handle.join().unwrap();
        assert_eq!(request_frame.can_id, REQ);
        assert_eq!(&request_frame.data()[..4], &[0x03, 0x22, 0xF1, 0x90]);
    }

    /// **이 클라이언트의 핵심 동작**: 0x78은 실패가 아니라 "더 기다리라"는 뜻이다.
    #[test]
    fn a_response_pending_is_waited_out_and_the_real_answer_is_returned() {
        let (mut client, sent, router) = bench();
        let replies = vec![
            vec![0x7F, 0x22, 0x78],
            vec![0x7F, 0x22, 0x78],
            vec![0x62, 0xF1, 0x90, 0x41],
        ];
        let handle = reply_after_request(sent, router, replies);

        let response = client
            .request(&request::read_data_by_id(0xF190))
            .expect("결국 답이 온다");

        assert_eq!(response, vec![0x62, 0xF1, 0x90, 0x41]);
        handle.join().unwrap();
    }

    /// 상한이 없으면 0x78만 반복하는 고장 상태에서 영원히 돌아오지 않는다.
    #[test]
    fn endless_response_pending_gives_up_at_the_limit() {
        let (mut client, sent, router) = bench();
        let replies = vec![vec![0x7F, 0x22, 0x78]; 8];
        let handle = reply_after_request(sent, router, replies);

        let err = client.request(&request::read_data_by_id(0xF190)).unwrap_err();

        assert_eq!(err, UdsClientError::TooManyPending { limit: 3 });
        handle.join().unwrap();
    }

    /// 부정 응답은 NRC를 그대로 담아 올라와야 한다 — 화면이 이유를 보여 줘야 하기 때문이다.
    #[test]
    fn a_negative_response_carries_its_reason_up() {
        let (mut client, sent, router) = bench();
        let handle = reply_after_request(sent, router, vec![vec![0x7F, 0x22, 0x31]]);

        let err = client.request(&request::read_data_by_id(0xF190)).unwrap_err();

        let UdsClientError::Negative(neg) = err else {
            panic!("부정 응답이어야 한다: {err:?}");
        };
        assert_eq!(neg.nrc, 0x31);
        assert_eq!(neg.sid, 0x22);
        assert!(neg.describe().contains("요청 범위 초과"));
        handle.join().unwrap();
    }

    /// 다른 서비스의 응답을 받아들이면 엉뚱한 바이트를 그 DID의 값으로 읽게 된다.
    #[test]
    fn a_reply_from_another_service_is_rejected() {
        let (mut client, sent, router) = bench();
        // 0x22를 물었는데 0x50(세션 제어 응답)이 왔다.
        let handle = reply_after_request(sent, router, vec![vec![0x50, 0x03]]);

        let err = client.request(&request::read_data_by_id(0xF190)).unwrap_err();

        assert_eq!(
            err,
            UdsClientError::Decode(UdsError::UnexpectedService {
                expected: 0x62,
                got: 0x50
            })
        );
        handle.join().unwrap();
    }

    /// **직전 요청의 늦은 응답을 이번 응답으로 집으면 안 된다.** 한 번 어긋나면 그 뒤로 계속
    /// 한 박자씩 밀린 값을 보게 되는데, 진단 도구에서 가장 찾기 어려운 버그다.
    #[test]
    fn a_late_reply_from_a_previous_request_is_not_read_as_this_ones() {
        let (mut client, sent, router) = bench();

        // 앞선 통신이 남기고 간 응답이 채널에 이미 앉아 있다.
        router.route(&[CanFrame::new(
            0,
            RES,
            &sf(&[0x62, 0x11, 0x11, 0xAA]),
            FrameFlags::NONE,
            0,
        )]);

        let handle = reply_after_request(sent, router, vec![vec![0x62, 0xF1, 0x90, 0xBB]]);
        let response = client
            .request(&request::read_data_by_id(0xF190))
            .expect("응답이 와야 한다");

        assert_eq!(
            response,
            vec![0x62, 0xF1, 0x90, 0xBB],
            "보내기 전에 채널을 비우지 않아 묵은 응답을 집었다"
        );
        handle.join().unwrap();
    }

    /// 아무도 답하지 않으면 P2에서 끊어야 한다 — 영원히 기다리면 워커 스레드가 멎는다.
    #[test]
    fn silence_ends_at_p2_rather_than_hanging() {
        let (mut client, _sent, _router) = bench();

        let started = std::time::Instant::now();
        let err = client.request(&request::tester_present()).unwrap_err();

        assert!(
            matches!(err, UdsClientError::Transport(IsoTpError::Timeout(_))),
            "{err:?}"
        );
        assert!(started.elapsed() >= fast_timing().p2, "P2를 기다리지 않았다");
    }

    /// 억제 비트가 선 요청은 **내보내기만** 한다. 응답을 기다리면 반드시 타임아웃이다.
    #[test]
    fn a_suppressed_request_returns_without_waiting_for_anything() {
        let (mut client, sent, _router) = bench();

        let started = std::time::Instant::now();
        client
            .send_no_response(&request::tester_present_suppressed())
            .expect("보내기만 하면 된다");

        assert!(
            started.elapsed() < fast_timing().p2,
            "응답을 기다렸다 — 억제 비트가 선 요청에는 답이 오지 않는다"
        );
        let frame = sent.try_recv().expect("한 프레임이 나가야 한다");
        assert_eq!(&frame.data()[..3], &[0x02, 0x3E, 0x80]);
    }

    #[test]
    fn an_empty_request_is_refused_before_anything_goes_out() {
        let (mut client, sent, _router) = bench();

        assert_eq!(
            client.request(&[]).unwrap_err(),
            UdsClientError::Decode(UdsError::EmptyPdu)
        );
        assert!(sent.try_recv().is_err(), "빈 요청인데 프레임이 나갔다");
    }
}
