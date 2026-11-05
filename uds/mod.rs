//! UDS(ISO 14229-1) — 진단 요청을 만들고, 응답을 사람이 읽는 값으로 바꾸는 계층.
//!
//! ```text
//!  diag_service (워커 스레드)  ← UI·MCP는 이쪽의 클라이언트다
//!    │  UdsClient::request(pdu) -> pdu
//!  uds::client ── 0x78 재시도 · SID 대조 · 부정 응답 판정   ← 여기만 ISO-TP를 안다
//!    │  &[u8] (재조립된 PDU)
//!  uds::request ── 요청 PDU 조립       uds::rdbi ── 0x62 응답 → DID/필드 값
//!                                      uds::db  ← 사람이 쓴 JSON5 파일
//! ```
//!
//! # 순수한 부분과 그렇지 않은 부분 (⚠️ 섞지 말 것)
//! `request`/`rdbi`/`db`/`nrc`는 **`&[u8]`만 다루는 순수 계층**이다. 전송로도 스레드도 UI도 모르며,
//! 그 덕에 어디서 온 바이트든 같은 함수로 해석할 수 있다(테스트가 바이트열 비교로 끝나는 이유이기도
//! 하다). ISO-TP를 아는 코드는 [`client`] **하나로 가둬 두고**, 그래서 오류 타입도
//! [`UdsClientError`]를 따로 뒀다 — [`UdsError`]에 전송 오류를 섞으면 순수 계층이 전송로에 물린다.
//!
//! 위쪽으로는 [`client`]도 아무것도 모른다. 블로킹 함수일 뿐이고, "언제·누가 부르는가"는
//! [`crate::diag_service`]의 몫이다.
//!
//! # 이 범위에서 정한 것들
//! | 항목 | 결정 | 이유 |
//! |---|---|---|
//! | 다루는 서비스 | **ReadDataByIdentifier(0x22) 응답 + NRC 이름표**만 | 요청을 만들려면 상태(세션·보안)가 필요하고, 그건 워커 스레드의 몫이다 |
//! | DID 정의 | **외부 JSON5 파일** (`uds::db`) | 차종·ECU마다 다르다. 코드에 박으면 DID 하나 추가에 재빌드가 필요하다 |
//! | 표준 표(NRC/SID) | **코드에 둔다** (`uds::nrc`) | ISO가 정한 값이라 ECU마다 달라지지 않는다. DB에 넣으면 파일마다 같은 200줄을 복사하게 된다 |
//! | DB 오류 | **항목 단위로 격리** | 손으로 쓰는 파일이라 오타가 나기 마련인데, 그 DID 하나만 버리고 나머지는 살려야 쓸 수 있다 |
//! | 요청 조립 | 순수 함수 + **`u8` 원본 값** (`uds::request`) | 세션·리셋 종류는 ISO가 일부만 정하고 나머지를 제조사에 열어 뒀다. enum으로 닫으면 그 값을 못 써서 우회로가 생긴다 |
//! | 세션·보안 상태 | **이 계층에 두지 않는다** | "지금 어떤 세션인가"는 시간에 따라 변하는 상태라 스레드를 가진 쪽이 들어야 한다 |
//!
//! # 아직 없는 것
//! 리프로그래밍 서비스(0x34/0x36/0x37)와 [`FirmwareImage`](crate::fw::image::FirmwareImage)를 잇는
//! 배선이다. [`UdsClient::request`]가 그대로 접점이 되므로 요청 빌더만 늘리면 된다.

pub mod client;
pub mod db;
pub mod db_loader;
pub mod error;
pub mod nrc;
pub mod rdbi;
pub mod request;

pub use client::{UdsClient, UdsClientError, UdsTiming};
pub use db::{DidDb, DidDef, FieldDef};
pub use db_loader::{DbLoadState, DidDbLoader};
pub use error::UdsError;
pub use nrc::{parse_negative, NegativeResponse};
pub use rdbi::{parse_rdbi_response, DecodedDid, DecodedField, RdbiResponse, StopReason};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::db::DidDb;
    use super::db_loader::load_blocking;
    use super::rdbi::parse_rdbi_response;
    use crate::can::frame::{CanFrame, FrameFlags};
    use crate::isotp::pdu::{self, Pdu};
    use crate::util::ansi::{paint, Color};

    /// 테스트 데이터는 전부 `test_data/`에 있고, 경로는 여기 한 곳에서만 만든다.
    fn example_db_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test_data/diag_db.example.json5")
    }

    fn test_db() -> DidDb {
        load_blocking(&example_db_path()).expect("예시 파일은 읽혀야 한다")
    }

    /// 바이트열을 `AA BB CC` 꼴로. 출력 확인용이다.
    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ")
    }

    /// 예시 DB를 **디스크에서** 읽는 경로까지 확인한다. `db.rs`의 같은 예시 테스트는
    /// `include_str!`로 문자열만 검사하므로 파일 I/O(경로·UTF-8·크기 상한)는 여기서만 지난다.
    #[test]
    fn the_example_file_in_test_data_loads_straight_off_the_disk() {
        let path = example_db_path();
        let db = load_blocking(&path).expect("예시 파일은 읽혀야 한다");

        // 이 출력은 libtest가 가로챈다 — 테스트가 실패했을 때와 `--nocapture`일 때만 보인다.
        println!("{}", paint(Color::Cyan, format!("읽은 파일: {}", path.display())));
        println!(
            "{}",
            paint(
                Color::Green,
                format!("DID {}개 · 경고 {}건", db.len(), db.warnings().len())
            )
        );
        for warning in db.warnings() {
            println!("{}", paint(Color::Yellow, format!("  ⚠ {warning}")));
        }

        assert_eq!(db.len(), 7);
        assert!(db.warnings().is_empty(), "예시 파일 경고: {:?}", db.warnings());
    }

    /// **진단 응답 CAN 프레임 하나가 사람이 읽는 값까지 도달하는지**를 통째로 확인한다:
    /// `test_data`의 DB 로딩 → 프레임 → ISO-TP 껍질 벗기기 → 0x22 응답 해석 → 표시 문자열.
    ///
    /// 각 계층의 단위 테스트(`db.rs`/`rdbi.rs`/`isotp/pdu.rs`)는 자기 입력만 보므로, DB 파일의
    /// 정의와 실제 바이트열이 어긋나는 것은 이렇게 끝에서 끝까지 이어 봐야 드러난다.
    ///
    /// 프레임은 **CAN FD**다. 이 DID는 페이로드가 11바이트라 클래식 CAN 8바이트에는 들어가지
    /// 않는데, 멀티프레임 재조립은 아직 아무도 하지 않는다(전용 스레드가 생길 때의 몫).
    #[test]
    fn a_diagnostic_can_frame_is_decoded_into_named_values_with_the_test_db() {
        let db = test_db();

        // 냉각수온 0x78 → 20.0°C, 팬 0x1000 → 1024rpm, 펌프 켜짐/서모스탯 꺼짐, 고장 코드 AA BB CC.
        #[rustfmt::skip]
        let payload = [
            0x62, 0x12, 0x34,             // 0x22의 긍정 응답 + DID
            0x78,                         // 냉각수온
            0x10, 0x00,                   // 팬 회전수
            0b1000_0000,                  // 펌프(1) + 서모스탯(0) + 예약 6비트(hide)
            0x00, 0x00, 0x00, 0x00,       // `byte: 8`까지의 빈 자리
            0xAA, 0xBB, 0xCC,             // 고장 코드
        ];
        let mut data = Vec::new();
        pdu::encode_single(&mut data, &payload, true, None).expect("SF로 담겨야 한다");
        let frame = CanFrame::new(0, 0x7E8, &data, FrameFlags::FD, 0);

        println!("{}", paint(Color::Gray, format!("DB: {}", example_db_path().display())));
        // FD 프레임은 64바이트로 나간다(ISO-TP 계층이 8 또는 64만 만든다). 뒤쪽 패딩은 접어서 보여 준다.
        let filled = 2 + payload.len();
        println!(
            "{}",
            paint(
                Color::Cyan,
                format!(
                    "RX 0x{:03X} [{}] {} … (뒤 {}바이트 패딩)",
                    frame.can_id,
                    frame.len(),
                    hex(&frame.data()[..filled]),
                    frame.len() - filled
                )
            )
        );

        // ISO-TP 껍질을 벗겨 PDU만 꺼낸다. UDS 계층은 여기서부터가 자기 몫이다.
        let Ok(Pdu::Single { data: pdu }) = pdu::decode(frame.data()) else {
            panic!("단일 프레임으로 읽혀야 한다");
        };
        let response = parse_rdbi_response(&db, pdu).expect("0x62 응답이다");

        assert_eq!(response.stop, None, "끝까지 읽어야 한다");
        assert!(response.trailing.is_empty(), "남는 바이트가 없어야 한다");
        assert_eq!(response.items.len(), 1);

        let item = &response.items[0];
        println!(
            "{}",
            paint(Color::Bold, format!("{} (DID {:04X})", item.display_name(), item.did))
        );
        for field in &item.fields {
            println!(
                "{}",
                paint(Color::Green, format!("  {}: {}", field.name, field.display))
            );
        }

        assert_eq!(item.display_name(), "냉각 상태");
        assert_eq!(
            item.fields
                .iter()
                .map(|field| format!("{}: {}", field.name, field.display))
                .collect::<Vec<_>>(),
            vec![
                "냉각수온: 20.0 °C",
                "팬 회전수: 1024 rpm",
                "펌프: 켜짐",
                "서모스탯: 꺼짐",
                "고장 코드: AA BB CC",
            ],
            "hide가 걸린 예약 비트는 목록에 없어야 한다"
        );
    }
}
