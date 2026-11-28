# A2L 주소 갱신 — ELF와 맞추는 흐름

이 문서는 `a2l` 계층이 **A2L 파일의 ECU 주소를 빌드 산출물(ELF)에 맞추는** 과정을 그림으로
정리한다. 코드의 진실은 [`update.rs`](update.rs)·[`symbol_path.rs`](symbol_path.rs)에 있고,
여기서는 **순서와 판단 지점**만 본다.

- 계산(`plan`)과 반영(`apply`)이 나뉘어 있다 — 사람이 표에서 확인한 그 목록만 파일에 쓴다.
- 주소를 못 찾으면 **0으로 덮지 않고 그대로 둔다** (옛 주소가 되돌릴 근거다).
- 원본 A2L은 절대 덮어쓰지 않는다 (항상 다른 이름으로 저장).

> 그림의 노드 앞 `(A)`·`(B)`·`(R1)`은 mermaid 소스의 **노드 ID**다. 시퀀스의 `[A-1]`·`[B-2]`는
> **단계 묶음 태그**(구간-순서)다. 소스와 그림을 나란히 볼 때 서로 맞춰 보라고 붙였다(의미는 없다).

---

## 1. 전체 흐름

```mermaid
sequenceDiagram
    actor U as (U) 사용자
    participant UI as (UI) item_a2l 화면
    participant SYM as (SYM) SymLoader
    participant A2L as (A2L) A2lLoader
    participant PLAN as (PLAN) update.plan
    participant T as (T) SymbolTable
    participant APPLY as (APPLY) update.apply

    Note over U,APPLY: [A] 파일 준비 — 한 번만
    U->>UI: [A-1] ELF / A2L 파일 선택
    UI->>SYM: [A-2] ELF 읽기 시작 (비동기)
    SYM-->>UI: [A-3] poll → SymbolTable
    UI->>A2L: [A-4] A2L 읽기 시작 (비동기)
    A2L-->>UI: [A-5] poll → A2lFile

    Note over U,APPLY: [B] 대조 — 버튼을 눌렀을 때만
    U->>UI: [B-1] «↻ 주소 대조»
    UI->>PLAN: [B-2] plan(&a2l, Some(&table))
    PLAN->>T: [B-3] 항목마다 심볼 조회
    T-->>PLAN: [B-4] 주소 또는 실패 이유
    PLAN-->>UI: [B-5] UpdatePlan (items + summary)
    UI-->>U: [B-6] 표 — 변경·추가·동일·못 찾음 + 배열 배지

    Note over U,APPLY: [C] 반영·저장 — 다른 이름으로만
    U->>UI: [C-1] «다른 이름으로 저장»
    UI->>APPLY: [C-2] apply(&mut a2l, &plan)
    APPLY-->>UI: [C-3] 반영 건수
    UI->>A2L: [C-4] write(사용자가 고른 새 경로)
```

| 구간 | 뜻 | 언제 다시 실행되나 |
|---|---|---|
| **[A]** | 파일 준비 — ELF/A2L을 읽어 메모리에 올린다 | 파일을 바꿀 때만 |
| **[B]** | 대조 — 표에 쓸 `UpdatePlan`을 만든다 | «↻ 주소 대조»를 누를 때만 (매 프레임 아님) |
| **[C]** | 반영·저장 — 계획을 A2L에 쓰고 새 파일로 저장 | 사용자가 저장할 때만 |

---

## 2. 대조 — 항목 하나가 주소를 얻는 과정 ([B] 구간의 내부)

```mermaid
flowchart TD
    A["(A) A2L 객체 하나<br/>CHARACTERISTIC · MEASUREMENT · AXIS_PTS · BLOB · INSTANCE"] --> V{"(V) 가상 항목?<br/>VIRTUAL_CHARACTERISTIC / VAR_VIRTUAL"}
    V -- "예" --> X["(X) 목록에서 제외<br/>(메모리에 없는 값)"]
    V -- "아니오" --> B{"(B) SYMBOL_LINK 있음?"}
    B -- "예" --> C["(C) symbol = symbol_name<br/>offset = link.offset"]
    B -- "아니오" --> D["(D) symbol = 객체 이름<br/>offset = 0"]

    C --> E{"(E) ELF 심볼 표가 있음?"}
    D --> E
    E -- "없음" --> NC["(NC) NotCompared<br/>A2L에 적힌 주소만 표시"]

    E -- "있음" --> R1["(R1) ① resolve(symbol)<br/>A2L에 적힌 그대로"]
    R1 -- "성공" --> OK["(OK) 주소 확정"]
    R1 -- "실패" --> R2["(R2) ② underscore_form<br/>arr._1_ · arr_1_ → arr[1]"]
    R2 -- "성공" --> OK
    R2 -- "NotAnArray / IndexOutOfRange" --> ERR["(ERR) 그 오류를 채택"]
    ERR --> NF
    R2 -- "그 외 실패" --> R3["(R3) ③ bare_digits_form<br/>arr2 → arr[2]"]
    R3 -- "성공" --> OK
    R3 -- "실패" --> NF["(NF) NotFound<br/>이유를 그대로 표시"]

    OK --> ADDR["(ADDR) new = resolve() 주소 + SYMBOL_LINK offset"]
    ADDR --> RANGE{"(RANGE) 0 ≤ new ≤ u32::MAX ?"}
    RANGE -- "아니오" --> OOR["(OOR) OutOfRange"]
    RANGE -- "예" --> CMP{"(CMP) A2L의 현재 주소"}
    CMP -- "없음" --> ADD["(ADD) Added<br/>ECU_ADDRESS 새로 만듦"]
    CMP -- "같음" --> SAME["(SAME) Same"]
    CMP -- "다름" --> CHG["(CHG) Changed"]

    NF --> UNTOUCH["(UNTOUCH) 주소를 건드리지 않는다"]
    OOR --> UNTOUCH
```

### 왜 ①이 항상 먼저인가

`teststruct2`처럼 **끝자리 숫자가 이름의 일부인 심볼**이 실제로 있다. 원문 매칭을 먼저 하지 않으면
`teststruct[2]`라는 엉뚱한 주소가 나온다. 그래서 배열 표기 해석은 **원문 조회가 실패한 뒤에만**
시도한다.

---

## 3. 배열 원소 표기 해석 ([B-3]·[B-4] 내부)

A2L 도구는 배열을 `MATRIX_DIM` 없이 **원소마다 객체**로 적기도 한다. 그 표기는 `sym`이 모르므로
(`sym`은 `.`과 `[n]`만 안다) `a2l/symbol_path.rs`가 `[n]`으로 옮긴다.

| 순서 | A2L 표기 | 예 | 옮긴 결과 | 비고 |
|---|---|---|---|---|
| ① | 원문 그대로 | `teststruct2` | — | 정확 매칭 최우선 |
| ② | 점 + 밑줄 | `teststruct.arr._1_` | `teststruct.arr[1]` | 0-based |
| ② | 이름에 붙은 밑줄 | `teststruct.arr_1_` | `teststruct.arr[1]` | 0-based |
| ③ | 밑줄 없는 끝자리 숫자 | `teststruct.arr2` | `teststruct.arr[2]` | 정확 매칭 실패 시에만 |
| — | 직접 첨자 | `teststruct.arr[1]` | 그대로 | `sym`이 이미 안다 |

- ②는 실패해도 `NotAnArray`/`IndexOutOfRange`를 **채택한다** (무엇이 잘못됐는지가 담겨 있다).
- ③은 **성공했을 때만** 채택한다 — 오타를 "배열 범위 초과"로 둔갑시키지 않는다.
- 배지: `NotAnArray`에는 붙이지 않고, `IndexOutOfRange`에는 붙인다
  ("배열로 인식은 했다"와 "그 원소가 없다"는 다른 정보다).

### 중첩 경로 계산 예

```mermaid
flowchart LR
    S["(S) teststruct2.testfield._1_.arr._2_"] --> P1["(P1) 표기 정규화<br/>teststruct2.testfield[1].arr[2]"]
    P1 --> M1["(M1) Member teststruct2<br/>루트 전역 구조체 (+0)"]
    M1 --> M2["(M2) Member testfield<br/>+0"]
    M2 --> I1["(I1) Index 1<br/>+1 × 24바이트 (T_TestType[2])"]
    I1 --> M3["(M3) Member arr<br/>+8"]
    M3 --> I2["(I2) Index 2<br/>+2 × 4바이트 (unsigned int[4])"]
    I2 --> R["(R) 최종 0x7000_00DC<br/>index_depth = 2"]
```

### 다차원

- DWARF의 `DW_TAG_subrange_type`마다 `Array`를 **겹쳐** 두고(`dwarf::fill_nested_array`),
  `resolve`가 첨자를 만날 때마다 한 차원씩 소비한다.
- `unsigned char[5][10]`에서 `testarray[1][2]` = `0x7000_00E8 + 1×10 + 2 = 0x7000_00F4`.
- ⚠️ **선형 첨자(`testarray[5]`)는 지원하지 않는다.** 바깥 차원을 넘으면 `IndexOutOfRange`로
  끝난다 — 곱해서 1차원으로 눕히면 `[1]`이 행이 아니라 원소 하나가 되어 조용히 다른 바이트를
  가리키기 때문이다.

---

## 4. 반영(`apply`) — 주소 필드만 덮어쓴다 ([C] 구간의 내부)

```mermaid
flowchart TD
    A["(A) UpdatePlan.items"] --> B{"(B) status.new_address() 있음?<br/>(Changed · Added)"}
    B -- "없음" --> K["(K) 건너뜀<br/>Same · NotFound · OutOfRange · NotCompared"]
    B -- "있음" --> M{"(M) 모듈 이름으로 찾기"}
    M -- "없음" --> K
    M -- "있음" --> O{"(O) 객체 이름으로 찾기"}
    O -- "없음" --> K
    O -- "있음" --> W["(W) 주소 필드만 덮어쓴다"]
    W --> C1["(C1) CHARACTERISTIC.address"]
    W --> C2["(C2) AXIS_PTS.address"]
    W --> C3["(C3) BLOB · INSTANCE.start_address"]
    W --> C4["(C4) MEASUREMENT.ecu_address<br/>(없으면 16진수로 새로 만든다)"]
```

- 항목은 **인덱스가 아니라 이름으로** 되찾는다 — 계획을 만든 뒤 A2L을 다시 읽었다면 인덱스는
  엉뚱한 객체를 가리키지만 이름은 그렇지 않다.
- `MATRIX_DIM`·`IF_DATA`(XCP) 안의 주소는 **건드리지 않는다** (화면에 그 사실을 한 줄로 적는다).

---

## 5. 상태와 화면

| 상태 | 뜻 | 파일에 쓰나 |
|---|---|---|
| `Changed { from, to }` | 주소가 달라졌다 | ✅ |
| `Added(to)` | `ECU_ADDRESS`가 없던 `MEASUREMENT` | ✅ (새로 만듦) |
| `Same(addr)` | 이미 맞다 | ❌ |
| `NotFound(reason)` | 심볼을 못 찾았다 — 옛 주소 보존 | ❌ |
| `OutOfRange(addr)` | 주소가 32비트를 넘는다 | ❌ |
| `NotCompared` | ELF 없이 목록만 만들었다 | ❌ |

표의 상태 옆에는 배열 원소로 인식된 항목에 weak 배지가 붙는다.

```text
변경    배열 arr[1]        ← teststruct.arr_1_ / arr._1_
변경    배열[1][2]          ← testarray._1_._2_
못 찾음  배열 arr[4]        ← 범위 초과 (인식은 했다)
        (구조체 일반 멤버 teststruct.b → 배지 없음)
```

---

## 6. 파일 지도

| 파일 | 역할 |
|---|---|
| `update.rs` | `plan`(순수 계산) / `apply`(반영). 이 계층의 중심 |
| `symbol_path.rs` | A2L 배열 표기(`_1_`, 끝자리 숫자) → `[n]` (순수 함수) |
| `loader.rs` | A2L 파일 I/O + 상태 + 다른 경로에 저장 |
| `error.rs` | `A2lError` (Io/TooLarge/Parse/NoModule/Write) |
| `README.md` | 이 문서 |
