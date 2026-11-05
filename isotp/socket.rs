//! ISO-TP 소켓 — 송신 큐와 진단 저지연 경로 위에 세그멘테이션/재조립을 얹는다.
//!
//! # 왜 블로킹인가
//! `N_Bs`/`N_Cr` 같은 타이머가 폴링 주기에 묶이면 안 되기 때문이다. [`DiagLink::recv_timeout`]이
//! 정확히 그 용도로 만들어져 있고(§[`crate::can::diag`]), 이 소켓은 **전용 스레드에서 도는 것을
//! 전제로** 한다. UI 스레드에서 부르면 창이 멈춘다 — 스레드 배치는 위 계층(UDS)의 몫이라 여기서
//! 만들지 않는다.
//!
//! # 받아들이는 프레임은 하나뿐이다
//! `can_id == response_id`이고 **TX 에코가 아닌** 프레임만 본다. 두 검사 다 실물에서만 터지는
//! 함정을 막는다 — 자세한 이유는 [`IsoTpSocket::recv_frame`] 주석 참고.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::can::diag::{DiagLink, DiagStats};
use crate::can::frame::{CanFrame, FrameFlags};
use crate::can::tx::CanTx;
use crate::isotp::error::{IsoTpError, TimerKind};
use crate::isotp::pdu::{self, FlowStatus, Pdu};

/// FC `WAIT`를 연달아 받아 줄 최대 횟수(`WFTmax`).
///
/// 상한이 없으면 상대가 WAIT만 반복하는 동안 호출부가 영원히 돌아오지 않는다. 8은 규격이 예로
/// 드는 값이며, 이만큼 기다렸는데도 CTS가 없으면 상대가 정상이 아니다.
pub const WFT_MAX: u32 = 8;

/// ISO-TP 타이머. 기본값은 ISO 15765-2가 정한 1000ms다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsoTpTiming {
    /// `N_Bs` — FF나 블록 마지막 CF를 보낸 뒤 FC를 기다리는 시간.
    pub n_bs: Duration,
    /// `N_Cr` — 재조립 중 다음 CF를 기다리는 시간.
    pub n_cr: Duration,
}

impl Default for IsoTpTiming {
    fn default() -> Self {
        Self {
            n_bs: Duration::from_millis(1000),
            n_cr: Duration::from_millis(1000),
        }
    }
}

/// 한 쌍의 진단 통신 설정.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsoTpConfig {
    /// 우리가 보낼 때 쓰는 CAN ID.
    pub request_id: u32,
    /// 상대가 보내는 CAN ID. **우리가 받아들이는 유일한 ID**이기도 하다.
    pub response_id: u32,
    /// CAN FD 프레임으로 보낼지. 켜면 SF 62바이트/CF 63바이트가 되어 같은 페이로드가 훨씬 적은
    /// 프레임으로 나간다. 전체 길이 상한(4095)은 FD에서도 같다.
    pub fd: bool,
    /// 남는 자리를 채울 바이트. `None`이면 8바이트 이하 프레임을 실제 길이로 내보낸다
    /// (8을 넘는 프레임은 DLC 때문에 설정과 무관하게 채워진다 — §[`crate::isotp::pdu`]).
    pub padding: Option<u8>,
    /// **우리가 받는 쪽일 때** FC에 실어 보낼 블록 크기. 0이면 "끊지 말고 다 보내라".
    pub block_size: u8,
    /// **우리가 받는 쪽일 때** FC에 실어 보낼 STmin 원시값.
    pub st_min: u8,
    pub timing: IsoTpTiming,
    /// 멀티채널 장치에서 쓸 채널 번호.
    pub channel: u8,
}

impl IsoTpConfig {
    pub fn new(request_id: u32, response_id: u32) -> Self {
        Self {
            request_id,
            response_id,
            fd: false,
            padding: Some(0x00),
            block_size: 0,
            st_min: 0,
            timing: IsoTpTiming::default(),
            channel: 0,
        }
    }

    pub fn with_fd(mut self, fd: bool) -> Self {
        self.fd = fd;
        self
    }

    pub fn with_padding(mut self, padding: Option<u8>) -> Self {
        self.padding = padding;
        self
    }

    /// 우리가 받는 쪽일 때 상대에게 요구할 흐름 제어 값.
    pub fn with_flow_control(mut self, block_size: u8, st_min: u8) -> Self {
        self.block_size = block_size;
        self.st_min = st_min;
        self
    }

    pub fn with_timing(mut self, timing: IsoTpTiming) -> Self {
        self.timing = timing;
        self
    }
}

/// 프레임 한 쌍(송신 큐 + 진단 수신)을 묶어 ISO-TP 통신을 수행하는 손잡이.
pub struct IsoTpSocket {
    tx: CanTx,
    link: DiagLink,
    cfg: IsoTpConfig,
    /// 프레임 조립용 재사용 버퍼. CF 586개짜리 버스트에서 프레임마다 할당이 생기지 않게 한다.
    scratch: Vec<u8>,
}

impl IsoTpSocket {
    /// `link`는 [`CanController::take_diag_link`](crate::can::controller::CanController::take_diag_link)로
    /// 가져온 것이어야 하고, 진단 필터에는 **요청/응답 ID가 모두** 들어 있어야 한다 — 실물에서는
    /// 우리가 보낸 프레임도 TX 에코로 되돌아오기 때문이다.
    pub fn new(tx: CanTx, link: DiagLink, cfg: IsoTpConfig) -> Self {
        Self {
            tx,
            link,
            cfg,
            scratch: Vec::with_capacity(pdu::FD_DLEN),
        }
    }

    pub fn config(&self) -> &IsoTpConfig {
        &self.cfg
    }

    /// 진단 채널 통계. `dropped`가 0이 아니면 우리가 소비하는 속도를 못 따라간 것이라, 전송
    /// 실패의 원인을 프로토콜에서 찾기 전에 여기부터 봐야 한다.
    pub fn diag_stats(&self) -> &Arc<DiagStats> {
        self.link.stats()
    }

    pub fn set_config(&mut self, cfg: IsoTpConfig) {
        self.cfg = cfg;
    }

    /// 쌓여 있는 수신 프레임을 버린다. **새 요청 전에 부를 것** — 안 치우면 이전 통신의 잔여
    /// 응답을 이번 응답으로 집는다.
    pub fn clear(&self) {
        self.link.clear();
    }

    /// 쌓여 있는 수신 프레임을 **꺼내 온다**. [`clear`](Self::clear)와 달리 버리지 않는다.
    ///
    /// 요청과 요청 사이에 진단 채널을 비워 두는 용도다. 아무도 비우지 않으면 우리가 시작하지 않은
    /// 트래픽(다른 테스터, 뒤늦게 온 응답)으로 채널이 차서 [`DiagStats::dropped`]만 조용히 올라간다.
    /// 꺼낸 프레임을 로그로 남길지는 호출부가 정한다.
    ///
    /// [`DiagStats::dropped`]: crate::can::diag::DiagStats::dropped
    pub fn drain_into(&self, out: &mut Vec<CanFrame>) {
        while let Some(frame) = self.link.try_recv() {
            out.push(frame);
        }
    }

    /// 페이로드 하나를 보낸다. 여러 프레임이 필요하면 FC를 주고받으며 끝까지 밀어 넣는다.
    pub fn send(&mut self, payload: &[u8]) -> Result<(), IsoTpError> {
        if payload.is_empty() {
            return Err(IsoTpError::EmptyPayload);
        }

        if payload.len() <= pdu::sf_capacity(self.cfg.fd) {
            self.scratch.clear();
            pdu::encode_single(&mut self.scratch, payload, self.cfg.fd, self.cfg.padding)?;
            return self.flush_scratch();
        }

        self.scratch.clear();
        let mut offset = pdu::encode_first(&mut self.scratch, payload, self.cfg.fd)?;
        self.flush_scratch()?;

        let chunk = pdu::cf_capacity(self.cfg.fd);
        let mut sn: u8 = 1;
        let mut waits = 0u32;

        while offset < payload.len() {
            // 블록마다 새 FC를 기다린다. 상대는 블록 사이에 BS/STmin을 바꿀 수 있다.
            let (block_size, st_min) = self.wait_for_flow_control(&mut waits)?;
            let gap = pdu::st_min_to_duration(st_min);
            let mut in_block = 0u32;

            while offset < payload.len() {
                let end = (offset + chunk).min(payload.len());
                self.scratch.clear();
                pdu::encode_consecutive(&mut self.scratch, sn, &payload[offset..end], self.cfg.padding);
                self.flush_scratch()?;

                offset = end;
                // 15 다음은 0이다. 감김은 정상이지 오류가 아니다.
                sn = sn.wrapping_add(1) & 0x0F;
                in_block += 1;

                if block_size != 0 && in_block == u32::from(block_size) {
                    break;
                }
                if offset < payload.len() && !gap.is_zero() {
                    // ⏱️ Windows의 타이머 해상도 때문에 실제 간격은 요청값보다 길어질 수 있다.
                    // STmin은 **최소** 간격이라 초과는 규격상 정상이므로 정밀도를 좇지 않는다.
                    std::thread::sleep(gap);
                }
            }
        }
        Ok(())
    }

    /// 페이로드 하나를 받는다. FF가 오면 FC를 보내며 끝까지 재조립한다.
    pub fn recv(&mut self, timeout: Duration) -> Result<Vec<u8>, IsoTpError> {
        let deadline = Instant::now() + timeout;
        loop {
            let frame = self
                .recv_frame(deadline)
                .ok_or(IsoTpError::Timeout(TimerKind::Response))?;

            match pdu::decode(frame.data())? {
                Pdu::Single { data } => return Ok(data.to_vec()),
                Pdu::First { total_len, data } => return self.reassemble(total_len, data),
                // 흐름 밖의 CF/FC는 직전 통신의 잔여물이다. 오류로 만들면 한 번 어긋난 뒤로
                // 영영 복구되지 않으므로, 버리고 계속 기다린다.
                Pdu::Consecutive { .. } | Pdu::FlowControl { .. } => continue,
            }
        }
    }

    /// 보내고 받는다. UDS 계층이 쓰는 접점이며, NRC 0x78(ResponsePending) 재시도는 그쪽 몫이다.
    pub fn request(&mut self, payload: &[u8], timeout: Duration) -> Result<Vec<u8>, IsoTpError> {
        self.send(payload)?;
        self.recv(timeout)
    }

    /// FF 이후를 이어 붙인다. `head`는 FF가 싣고 온 부분.
    ///
    /// `total_len`은 12비트에서 읽은 값이라 4095를 넘을 수 없다 — 상대가 보낸 숫자로 미리
    /// 할당해도 안전한 근거가 그것이다.
    fn reassemble(&mut self, total_len: usize, head: &[u8]) -> Result<Vec<u8>, IsoTpError> {
        let mut out = Vec::with_capacity(total_len);
        push_capped(&mut out, head, total_len);
        let mut expected: u8 = 1;

        while out.len() < total_len {
            self.send_flow_control(FlowStatus::ContinueToSend)?;
            let mut in_block = 0u32;

            while out.len() < total_len {
                let deadline = Instant::now() + self.cfg.timing.n_cr;
                let frame = self
                    .recv_frame(deadline)
                    .ok_or(IsoTpError::Timeout(TimerKind::Consecutive))?;

                match pdu::decode(frame.data())? {
                    Pdu::Consecutive { sn, data } => {
                        if sn != expected {
                            // 조각이 빠진 데이터를 위로 올리면 UDS가 그걸 정상 응답으로 읽는다.
                            return Err(IsoTpError::UnexpectedSequence { expected, got: sn });
                        }
                        expected = (expected + 1) & 0x0F;
                        // 마지막 CF에는 패딩이 붙어 있다 — 남은 길이만큼만 가져간다.
                        push_capped(&mut out, data, total_len);
                        in_block += 1;

                        if self.cfg.block_size != 0 && in_block == u32::from(self.cfg.block_size) {
                            break;
                        }
                    }
                    // 재조립 중의 SF/FF/FC는 상대가 통신을 새로 시작했다는 뜻이다.
                    _ => return Err(IsoTpError::UnexpectedPdu),
                }
            }
        }
        Ok(out)
    }

    /// CTS가 올 때까지 기다린다. `WAIT`는 [`WFT_MAX`]까지 받아 주고 그때마다 `N_Bs`를 재무장한다.
    fn wait_for_flow_control(&mut self, waits: &mut u32) -> Result<(u8, u8), IsoTpError> {
        loop {
            let deadline = Instant::now() + self.cfg.timing.n_bs;
            let frame = self
                .recv_frame(deadline)
                .ok_or(IsoTpError::Timeout(TimerKind::FlowControl))?;

            match pdu::decode(frame.data())? {
                Pdu::FlowControl {
                    status: FlowStatus::ContinueToSend,
                    block_size,
                    st_min,
                } => {
                    *waits = 0;
                    return Ok((block_size, st_min));
                }
                Pdu::FlowControl {
                    status: FlowStatus::Wait,
                    ..
                } => {
                    *waits += 1;
                    if *waits > WFT_MAX {
                        return Err(IsoTpError::WaitLimitExceeded);
                    }
                }
                // 버퍼가 모자란다는 뜻이라 재시도해도 소용없다. CF를 한 개도 보내지 않고 끝낸다.
                Pdu::FlowControl {
                    status: FlowStatus::Overflow,
                    ..
                } => return Err(IsoTpError::Overflow),
                // FC를 기다리는 중에 온 다른 PDU는 직전 통신의 잔여물로 보고 버린다.
                _ => continue,
            }
        }
    }

    fn send_flow_control(&mut self, status: FlowStatus) -> Result<(), IsoTpError> {
        self.scratch.clear();
        pdu::encode_flow_control(
            &mut self.scratch,
            status,
            self.cfg.block_size,
            self.cfg.st_min,
            self.cfg.padding,
        );
        self.flush_scratch()
    }

    fn flush_scratch(&self) -> Result<(), IsoTpError> {
        let flags = if self.cfg.fd { FrameFlags::FD } else { FrameFlags::NONE };
        // 타임스탬프는 0이다 — 이 값은 드라이버가 채우는 자리이고, 우리가 만든 프레임은
        // 실물에서 TX 에코로 되돌아올 때 진짜 시각을 달고 온다.
        let frame = CanFrame::new(0, self.cfg.request_id, &self.scratch, flags, self.cfg.channel);
        self.tx.send(frame).map_err(IsoTpError::Tx)
    }

    /// `deadline`까지 **우리가 다룰 프레임 하나**를 기다린다.
    ///
    /// 두 가지를 걸러낸다. 둘 다 빠뜨리면 더미로는 멀쩡하고 실물에서만 터진다:
    /// - **ID**: 진단 필터에는 요청 ID도 함께 들어간다(UI가 그렇게 등록한다). 안 거르면 우리가
    ///   보낸 FF를 상대의 응답으로 착각한다
    /// - **TX 에코**: Vector XL은 보낸 프레임을 `TX_COMPLETED`로 되돌려 준다. `ScriptedSource`는
    ///   자기 에코를 내지 않으므로 이 누락은 **테스트로 절대 드러나지 않는다**
    fn recv_frame(&self, deadline: Instant) -> Option<CanFrame> {
        loop {
            let now = Instant::now();
            let remaining = deadline.checked_duration_since(now)?;
            let frame = self.link.recv_timeout(remaining)?;
            if frame.can_id != self.cfg.response_id || frame.flags.is_tx() {
                continue;
            }
            return Some(frame);
        }
    }
}

/// `total`을 넘지 않는 만큼만 이어 붙인다 (마지막 CF의 패딩을 잘라내는 자리).
fn push_capped(out: &mut Vec<u8>, data: &[u8], total: usize) {
    let room = total - out.len();
    let take = data.len().min(room);
    out.extend_from_slice(&data[..take]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::can::diag::{diag_channel, DiagFilter, DiagRouter};
    use crate::can::rx::{spawn_can_rx, CanLink};
    use crate::can::source_scripted::{FrameResponder, IsoTpResponder, RecordingResponder, ScriptedSource};
    use crate::can::tx::{CanTx, CanTxStats};
    use crate::can::waker::UiWaker;
    use crossbeam_channel::{bounded, Receiver};
    use std::sync::{Arc, Mutex};

    const REQ: u32 = 0x7E0;
    const RES: u32 = 0x7E8;

    /// 짧은 타이머. 타임아웃을 확인하는 테스트가 1초씩 서 있지 않게 한다.
    fn fast_timing() -> IsoTpTiming {
        IsoTpTiming {
            n_bs: Duration::from_millis(80),
            n_cr: Duration::from_millis(80),
        }
    }

    fn cfg() -> IsoTpConfig {
        IsoTpConfig::new(REQ, RES).with_timing(fast_timing())
    }

    /// io 스레드 없이 소켓만 떼어 본다. 반환값은 (소켓, 우리가 보낸 프레임, 상대가 넣는 통로).
    fn bench(cfg: IsoTpConfig) -> (IsoTpSocket, Receiver<CanFrame>, DiagRouter) {
        let (tx_send, tx_recv) = bounded(1024);
        let tx = CanTx::new(tx_send, Arc::new(CanTxStats::default()));

        let filter = Arc::new(DiagFilter::default());
        filter.set_ids(&[cfg.request_id, cfg.response_id]);
        let (router, link) = diag_channel(filter);

        (IsoTpSocket::new(tx, link, cfg), tx_recv, router)
    }

    fn reply(router: &DiagRouter, data: &[u8]) {
        router.route(&[CanFrame::new(0, RES, data, FrameFlags::NONE, 0)]);
    }

    // ───────────────────────── 소켓 단위 ─────────────────────────

    #[test]
    fn a_short_payload_goes_out_as_one_frame() {
        let (mut socket, sent, _router) = bench(cfg());

        socket.send(&[0x22, 0xF1, 0x90]).unwrap();

        let frame = sent.try_recv().expect("한 프레임이 나가야 한다");
        assert_eq!(frame.can_id, REQ);
        assert_eq!(&frame.data()[..4], &[0x03, 0x22, 0xF1, 0x90]);
        assert!(sent.try_recv().is_err(), "SF 하나로 끝나야 한다");
    }

    /// FC가 오지 않으면 CF를 계속 밀어 넣는 대신 `N_Bs`로 끊어야 한다.
    #[test]
    fn a_missing_flow_control_times_out_on_n_bs() {
        let (mut socket, sent, _router) = bench(cfg());

        let started = Instant::now();
        let err = socket.send(&[0xAA; 64]).unwrap_err();

        assert_eq!(err, IsoTpError::Timeout(TimerKind::FlowControl));
        assert!(started.elapsed() >= fast_timing().n_bs, "N_Bs를 기다리지 않았다");
        assert_eq!(sent.len(), 1, "FF만 나가고 CF는 하나도 나가면 안 된다");
    }

    /// 상대가 버퍼 부족을 알리면 CF를 **한 개도** 보내지 않고 끝낸다.
    #[test]
    fn an_overflow_flow_control_aborts_without_sending_any_consecutive_frame() {
        let (mut socket, sent, router) = bench(cfg());
        reply(&router, &[0x32, 0x00, 0x00]);

        assert_eq!(socket.send(&[0xAA; 64]).unwrap_err(), IsoTpError::Overflow);
        assert_eq!(sent.len(), 1, "FF 하나만 나가야 한다");
    }

    #[test]
    fn repeated_wait_flow_controls_eventually_give_up() {
        let (mut socket, _sent, router) = bench(cfg());
        for _ in 0..=WFT_MAX {
            reply(&router, &[0x31, 0x00, 0x00]);
        }

        assert_eq!(socket.send(&[0xAA; 64]).unwrap_err(), IsoTpError::WaitLimitExceeded);
    }

    /// WAIT를 몇 번 받아도 CTS가 오면 정상 진행해야 한다 (ECU가 플래시를 지우는 동안 흔한 상황).
    #[test]
    fn a_wait_followed_by_cts_still_completes() {
        let (mut socket, sent, router) = bench(cfg());
        reply(&router, &[0x31, 0x00, 0x00]);
        reply(&router, &[0x30, 0x00, 0x00]);

        socket.send(&[0xAA; 20]).unwrap();

        assert_eq!(sent.len(), 1 + 2, "FF + CF 2개 (6 + 7 + 7 = 20바이트)");
    }

    /// 응답 ID가 아닌 프레임과 TX 에코는 무시해야 한다. **실물에서만 터지는 함정이라 여기서만
    /// 인위적으로 확인할 수 있다** — `ScriptedSource`는 자기 에코를 내지 않는다.
    #[test]
    fn frames_from_other_ids_and_our_own_echo_are_ignored() {
        let (mut socket, _sent, router) = bench(cfg());
        router.route(&[
            // 다른 ID의 FC 모양 프레임
            CanFrame::new(0, 0x123, &[0x30, 0x00, 0x00], FrameFlags::NONE, 0),
            // 우리가 보낸 것이 되돌아온 에코 (응답 ID지만 TX 비트가 서 있다)
            CanFrame::new(0, RES, &[0x30, 0x00, 0x00], FrameFlags::TX_ECHO, 0),
        ]);

        assert_eq!(
            socket.send(&[0xAA; 64]).unwrap_err(),
            IsoTpError::Timeout(TimerKind::FlowControl),
            "둘 중 하나라도 FC로 받아들이면 전송이 진행돼 버린다"
        );
    }

    #[test]
    fn a_single_frame_response_is_returned_as_is() {
        let (mut socket, _sent, router) = bench(cfg());
        reply(&router, &[0x03, 0x62, 0xF1, 0x90, 0x00, 0x00, 0x00, 0x00]);

        assert_eq!(socket.recv(Duration::from_millis(200)).unwrap(), vec![0x62, 0xF1, 0x90]);
    }

    /// CF가 끊기면 반쯤 모인 데이터를 올리는 대신 `N_Cr`로 끊어야 한다.
    #[test]
    fn a_stalled_transfer_times_out_on_n_cr() {
        let (mut socket, sent, router) = bench(cfg());
        reply(&router, &[0x10, 0x14, 1, 2, 3, 4, 5, 6]); // 20바이트짜리 FF

        let err = socket.recv(Duration::from_millis(200)).unwrap_err();

        assert_eq!(err, IsoTpError::Timeout(TimerKind::Consecutive));
        assert_eq!(sent.len(), 1, "받는 쪽이므로 FC 하나는 내보내야 한다");
        assert_eq!(&sent.try_recv().unwrap().data()[..3], &[0x30, 0x00, 0x00]);
    }

    /// 순번이 어긋나면 이어 붙이지 않고 즉시 중단한다.
    #[test]
    fn a_wrong_sequence_number_aborts_the_reassembly() {
        let (mut socket, _sent, router) = bench(cfg());
        reply(&router, &[0x10, 0x14, 1, 2, 3, 4, 5, 6]);
        reply(&router, &[0x22, 7, 8, 9, 10, 11, 12, 13]); // SN 1이어야 하는데 2다

        assert_eq!(
            socket.recv(Duration::from_millis(200)).unwrap_err(),
            IsoTpError::UnexpectedSequence { expected: 1, got: 2 }
        );
    }

    #[test]
    fn the_last_consecutive_frames_padding_is_dropped() {
        let (mut socket, _sent, router) = bench(cfg());
        reply(&router, &[0x10, 0x08, 1, 2, 3, 4, 5, 6]); // 8바이트
        reply(&router, &[0x21, 7, 8, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC]);

        let out = socket.recv(Duration::from_millis(200)).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 7, 8], "패딩이 데이터로 새면 안 된다");
    }

    /// 4095를 넘는 전송은 보내지도 받지도 않는다. 상대가 걸어오면 **그 사실이 오류로 드러나야**
    /// 한다 — 조용히 무시하면 뒤따라오는 CF가 순번 오류로만 보인다.
    #[test]
    fn transfers_beyond_the_twelve_bit_limit_are_refused_in_both_directions() {
        let (mut socket, sent, router) = bench(cfg().with_fd(true));

        let too_big = vec![0u8; pdu::FF_DL_MAX_12BIT + 1];
        assert_eq!(socket.send(&too_big).unwrap_err(), IsoTpError::TooLarge(too_big.len()));
        assert_eq!(sent.len(), 0, "실을 수 없는 전송을 시작하면 안 된다");

        let mut escape_ff = vec![0x10, 0x00];
        escape_ff.extend_from_slice(&(5_000u32).to_be_bytes());
        escape_ff.resize(pdu::FD_DLEN, 0);
        reply(&router, &escape_ff);

        assert_eq!(
            socket.recv(Duration::from_millis(200)).unwrap_err(),
            IsoTpError::EscapeNotSupported
        );
    }

    // ───────────────────────── 통합 (실제 io 스레드) ─────────────────────────

    /// 실제 io 스레드(`can-io`)를 태워 소켓을 만든다.
    ///
    /// [`CanLink`]를 함께 돌려주는 것이 요점이다 — 떨어뜨리면 그 자리에서 수신 스레드가 정리되고
    /// 소켓은 아무것도 못 받는다. 호출부가 소켓보다 오래 살려 둬야 한다.
    fn spawn_socket(responder: Box<dyn FrameResponder>, cfg: IsoTpConfig) -> (IsoTpSocket, CanLink) {
        let filter = Arc::new(DiagFilter::default());
        filter.set_ids(&[cfg.request_id, cfg.response_id]);

        let source = Box::new(ScriptedSource::new(responder));
        let waker = Arc::new(UiWaker::new(|| {}, Duration::ZERO));
        let mut link = spawn_can_rx(source, waker, filter).expect("수신 스레드를 띄우지 못했다");
        let tx = link.tx().clone();
        let diag = link.take_diag().expect("첫 호출은 링크를 준다");

        (IsoTpSocket::new(tx, diag, cfg), link)
    }

    /// CF 하나로 몇 바이트가 나가는지 (Classic 7 / FD 63).
    fn cf_count(total: usize, first: usize, per_cf: usize) -> usize {
        (total - first).div_ceil(per_cf)
    }

    /// 상대가 `n`바이트를 다 받을 때까지 기다렸다가 그 사본을 돌려준다.
    ///
    /// ⏱️ **`send()`가 돌아왔다고 상대가 다 받은 것은 아니다** — 송신은 큐에 넣는 것까지이고 실제
    /// 전송은 io 스레드가 한다(§[`crate::can::tx`]). 이 시차를 무시하면 테스트가 간헐적으로 깨진다.
    ///
    /// 사본을 뜨는 이유는 락을 쥔 채 단정하면 실패할 때 락이 오염돼, 진짜 실패 메시지가 io
    /// 스레드의 `PoisonError` 패닉에 묻히기 때문이다.
    fn wait_for_bytes(received: &Arc<Mutex<Vec<u8>>>, n: usize) -> Vec<u8> {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let got = received.lock().expect("수신 기록 락이 오염됐다").clone();
            if got.len() >= n || Instant::now() >= deadline {
                return got;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// **이 계층의 존재 이유**: 7바이트를 넘는 응답이 조각나지 않고 그대로 올라와야 한다.
    #[test]
    fn a_multi_frame_response_is_reassembled_byte_for_byte() {
        let payload: Vec<u8> = (0..500u16).map(|i| i as u8).collect();
        let responder = IsoTpResponder::new(REQ, RES).with_response(payload.clone());
        let (mut socket, _link) = spawn_socket(Box::new(responder), cfg());

        let got = socket.request(&[0x22, 0xF1, 0x90], Duration::from_secs(2)).unwrap();

        assert_eq!(got, payload, "재조립 결과가 원본과 달라졌다");
    }

    /// 진단 프레임은 **두 경로 모두**로 간다 — 저지연 분기가 표시 경로를 훔쳐 가면 CAN 로그
    /// 화면에서 UDS 통신이 통째로 사라진다. 멀티프레임에서도 그 성질이 유지돼야 한다.
    #[test]
    fn a_multi_frame_exchange_is_still_visible_on_the_display_path() {
        // 응답 100바이트 = FF 1 + CF 14.
        const EXPECTED: usize = 1 + 14;
        let responder = IsoTpResponder::new(REQ, RES).with_response(vec![0xA5; 100]);
        let (mut socket, link) = spawn_socket(Box::new(responder), cfg());

        let got = socket.request(&[0x22, 0xF1, 0x90], Duration::from_secs(2)).unwrap();
        assert_eq!(got.len(), 100);
        assert_eq!(socket.diag_stats().dropped(), 0, "진단 채널이 넘쳤다");

        // 화면 경로는 배치를 기다리므로(`BATCH_FLUSH`) 저지연 경로보다 늦게 온다 — 그게 정상이다.
        let mut seen = 0usize;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && seen < EXPECTED {
            link.drain(|frames| seen += frames.iter().filter(|f| f.can_id == RES).count());
            std::thread::sleep(Duration::from_millis(5));
        }

        assert_eq!(seen, EXPECTED, "화면 경로에서 응답 프레임이 사라졌다");
    }

    /// 우리가 보내는 쪽. 기록된 프레임으로 순번과 내용을 직접 대조한다.
    #[test]
    fn a_multi_frame_request_goes_out_in_order_with_wrapping_sequence_numbers() {
        let payload: Vec<u8> = (0..300u16).map(|i| (i % 251) as u8).collect();
        let inner = IsoTpResponder::new(REQ, RES);
        let received = inner.received();
        let responder = RecordingResponder::new(Box::new(inner));
        let seen = responder.frames();
        let (mut socket, _link) = spawn_socket(Box::new(responder), cfg());

        socket.send(&payload).unwrap();

        assert_eq!(
            wait_for_bytes(&received, payload.len()),
            payload,
            "상대가 재조립한 것이 원본과 다르다"
        );

        let frames = seen.lock().expect("기록 락이 오염됐다");
        let cfs: Vec<&CanFrame> = frames.iter().filter(|f| f.data()[0] >> 4 == 0x2).collect();
        assert_eq!(cfs.len(), cf_count(payload.len(), 6, 7));
        assert!(cfs.len() > 16, "감김이 일어날 만큼 길어야 이 테스트가 의미를 갖는다");

        let mut expected = 1u8;
        for cf in &cfs {
            assert_eq!(cf.data()[0] & 0x0F, expected, "CF 순번이 어긋났다");
            // 15 다음은 0이다.
            expected = (expected + 1) & 0x0F;
        }
    }

    /// 블록 크기가 정해져 있으면 그만큼 보낸 뒤 **반드시 FC를 기다려야** 한다.
    ///
    /// 기다렸는지는 프레임만 봐서는 알 수 없다(순서는 어느 쪽이든 같다). 상대가 FC를 늦게 주게
    /// 해서 **걸린 시간**으로 확인한다.
    #[test]
    fn the_sender_stops_at_every_block_boundary_to_wait_for_a_flow_control() {
        const FC_DELAY: Duration = Duration::from_millis(20);
        // FF가 6바이트를 싣고 나머지 94바이트가 CF 14개 → BS 4면 블록이 4개다.
        let payload = vec![0x5A; 100];
        let inner = IsoTpResponder::new(REQ, RES)
            .with_flow_control(4, 0)
            .with_fc_delay(FC_DELAY);
        let received = inner.received();
        let (mut socket, _link) = spawn_socket(Box::new(inner), cfg());

        let started = Instant::now();
        socket.send(&payload).unwrap();
        let elapsed = started.elapsed();

        assert_eq!(
            wait_for_bytes(&received, payload.len()),
            payload,
            "상대가 재조립한 것이 원본과 다르다"
        );
        assert!(
            elapsed >= FC_DELAY * 3,
            "블록 경계에서 FC를 기다리지 않았다: {elapsed:?}"
        );
    }

    /// FD 경로: 상한(4095바이트)까지 64바이트 프레임으로 나가고 상대가 그대로 재조립해야 한다.
    #[test]
    fn an_fd_transfer_fills_sixty_four_byte_frames_up_to_the_limit() {
        let payload = vec![0x77; pdu::FF_DL_MAX_12BIT];
        let inner = IsoTpResponder::new(REQ, RES).with_fd(true);
        let received = inner.received();
        let responder = RecordingResponder::new(Box::new(inner));
        let seen = responder.frames();
        let (mut socket, _link) = spawn_socket(Box::new(responder), cfg().with_fd(true));

        socket.send(&payload).unwrap();

        assert_eq!(
            wait_for_bytes(&received, payload.len()).len(),
            payload.len(),
            "상대가 끝까지 받지 못했다"
        );

        let frames = seen.lock().expect("기록 락이 오염됐다");
        let ff = &frames[0];
        assert_eq!(
            &ff.data()[..2],
            &[0x1F, 0xFF],
            "12비트 길이가 니블과 바이트에 나뉘어 실린다"
        );
        assert_eq!(ff.len(), pdu::FD_DLEN, "FD 프레임은 64바이트로 나간다");

        let cfs = frames.iter().filter(|f| f.data()[0] >> 4 == 0x2).count();
        assert_eq!(cfs, cf_count(payload.len(), pdu::FD_DLEN - 2, pdu::cf_capacity(true)));
    }
}
