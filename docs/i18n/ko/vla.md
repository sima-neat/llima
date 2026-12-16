# 로봇 정책(VLA)

LLiMa는 Modalix용 vision-language-action(VLA) 로봇 정책을 컴파일합니다. 정책은
카메라 이미지, 로봇의 상태, "pick up the cube" 같은 지시문을 받아 로봇이 실행할
액션 청크를 반환합니다.

1. 체크포인트에서 [정책을 컴파일](#compile-a-policy)합니다.
2. 다른 LLiMa 모델과 마찬가지로 출력 디렉터리를 DevKit에 [배포](deployment.md)합니다.
3. Neat로 C++ 또는 Python 애플리케이션에서 [실행](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)합니다.
   [로봇 정책 실행](/tutorials/run-a-robot-policy) 튜토리얼에서 요청 하나를 단계별로 살펴봅니다.

## 지원되는 정책

| 정책 | 체크포인트 | 카메라 | 디노이징 단계 | 요청당 액션 | 가중치 | 요청당 시간 | 정확도(코사인 / 평균 오차) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA | LeRobot `type: smolvla`, LIBERO로 파인튜닝 | 2 × 256 × 256 | 10 | 50 × 7 | INT8([레이어 설정](quantizing_vla.md#choosing-precisions-with-a-configuration-file), 첫 번째 예) | 134.9 ms | 0.9995 / 0.0213 |
| π0.5 | LeRobot `type: pi05`, LIBERO로 파인튜닝 | 2 × 256 × 256 | 10 | 50 × 7 | INT8([레이어 설정](quantizing_vla.md#choosing-precisions-with-a-configuration-file), 첫 번째 예) | 약 309 ms | 0.9969 / 0.0157 |
| GR00T N1.6 | Isaac-GR00T `Gr00tN1d6`, RoboCasa | 3 × 256 × 256 | 4 | 16 × 12 | INT8, INT4 DiT 블록([레이어 설정](quantizing_vla.md#choosing-precisions-with-a-configuration-file), GR00T 예) | 227.8 ms | 0.9986 / 0.0124 |
| GR00T N1.7 | Isaac-GR00T `Gr00tN1d7`, SO-101로 파인튜닝 | 2 × 480 × 640 | 4 | 16 × 6 | INT8, INT4 DiT 블록([레이어 설정](quantizing_vla.md#choosing-precisions-with-a-configuration-file), GR00T 예) | 188.1 ms | 0.9980 / 0.0095 |
| OpenFly | OpenFlyV2, 환경 하나 | 1 × 카메라 높이 × 너비(컴파일 시 크기, 예: 1080 × 1920) | 1 | 12 × 4 | INT8 가중치, BF16 활성화 | —[^openfly] | —[^openfly] |

Modalix DevKit, 플랫폼 릴리스 3.0.0에서 측정했습니다. 카메라 열은 카메라 수와 각 요청에서
보내는 프레임 크기(높이 × 너비)를 나타냅니다. 요청당 시간은 카메라 프레임 입력부터 액션 출력까지의
중앙값 시간이며, 카메라 전처리를 포함합니다.

정확도는 정책의 데이터셋에서 기록한 8개 요청에 대해 DevKit의 액션을 부동소수점 정책과 비교한 것으로,
평균 코사인 유사도(1이면 동일)와 평균 절대 오차이며 둘 다 정책의 정규화된 액션 단위입니다.
OpenFly는 `--data`로 컴파일한 빌드에서는 그 빌드의 기록된 요청으로, 그 밖에는 레퍼런스 구현과 비교합니다.
어느 그래프에든 INT8 또는 INT4 가중치가 있는 빌드는 코사인 0.995 이상, 오차 0.03 이하에서 통과하며,
모든 그래프가 BF16으로 유지되는 빌드에는 0.999와 0.01 기준이 적용됩니다.

[^openfly]: 내부 하드웨어에서 레퍼런스 구현과 비교해 검증했습니다.

## 정책 컴파일

로컬 체크포인트 디렉터리에서 컴파일합니다. LLiMa는 체크포인트의 `config.json`에서 정책 패밀리를
인식하므로 모든 패밀리에서 명령이 같습니다:

``` console
llima-compile -c layers.py -o pi05_out ./pi05_checkpoint --data ./libero_dataset
```

- `-c layers.py`는 정책의 각 파트의 정밀도를 선택합니다.
  [Quantizing a VLA for LLiMa](quantizing_vla.md)를 참조하세요. 지정하지 않으면 모든 그래프가 BF16입니다.
- `--data`는 정책을 학습한 LeRobot 데이터셋을 가리킵니다. LLiMa는 빌드 확인에 쓰이는
  기록된 요청(픽스처) 8개를 기대 액션과 함께 기록합니다. `--num_fixtures`로 개수를 바꿀 수 있습니다.
- `--tokenizer`는 LLiMa가 정책 백본의 Hugging Face 저장소에서 읽는 파일, 즉 `config.json`,
  `preprocessor_config.json`(GR00T)과 토크나이저 파일(π0.5는 토크나이저만)을 담은 폴더를 가리킵니다.
  지정하면 LLiMa는 그 폴더에서만 읽고, 지정하지 않으면 로컬 Hugging Face 캐시에서 읽습니다.
  재개하는 빌드에는 같은 파일을 담은 폴더를 지정해야 합니다. OpenFly 체크포인트는 자체 토크나이저
  파일을 담고 있으므로 OpenFly는 이 플래그를 거부합니다.

SmolVLA에는 두 가지가 더 필요합니다:

- LeRobot 프로세서 파일에 `observation.state`와 `action` 통계가 들어 있는 파인튜닝된 정책.
  사전 학습 체크포인트 `lerobot/smolvla_base`에는 이 통계가 없어 거부됩니다;
- 체크포인트의 `vlm_model_name`이 가리키는 SmolVLM 백본의 설정과 토크나이저. 로컬 Hugging Face
  캐시에, 또는 `--tokenizer smolvlm2`로 지정할 폴더(`--local-dir smolvlm2`)에 한 번 다운로드하세요:

``` console
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json merges.txt
```

GR00T 체크포인트(Isaac-GR00T)도 같은 명령으로 컴파일됩니다. 차이점은 두 가지입니다:

- 이미지 변환이 카메라의 종횡비를 유지하므로, 컴파일되는 이미지 크기는 카메라 크기에 따라
  달라집니다. `--data` 또는 `--camera_size HxW`(높이 x 너비)를 전달하세요.
- 여러 엠바디먼트로 학습된 체크포인트는 체크포인트에 기록된 엠바디먼트로 컴파일됩니다. 다른 것을
  고르려면 `--embodiment <tag>`를 사용하세요.
- 상대 액션을 쓰는 체크포인트에는 `--data`를 전달하세요. 데이터셋의 액션 이름을 정책의 프로세서
  파일에 기록하며, LeRobot 롤아웃에 이 이름이 필요합니다.

DiT 블록에는 INT4 가중치를 권장합니다.
[Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file)의 GR00T 예를 참조하세요.

OpenFly 체크포인트도 같은 명령으로 컴파일되며, 환경과 카메라 크기가 필요합니다.
[드론 내비게이션(OpenFly)](#drone-navigation-openfly)을 참조하세요.

`--embodiment`, `--camera_size`, `--max_instruction_tokens`는 정책에만 적용되며,
`--embodiment`와 `--camera_size`는 이를 사용하는 계열(GR00T와 OpenFly)에만 적용됩니다. 그 밖의
사용은 거부됩니다.

프리픽스 너비, 컨텍스트, K/V 캐시는 체크포인트에서 정해지므로
`--max_num_tokens`, `--language_group_size`, `--future_token_mask_size`,
`--quantize_kv_cache`는 적용되지 않습니다. 토큰 임베딩 테이블은
`--quantize_embeddings`를 지정하지 않으면 BF16으로 유지됩니다. SmolVLA는
`--quantize_embeddings`를 거부합니다. 프리픽스의 상태 행에 INT8 스케일이 없으므로 이 옵션 없이
컴파일하세요.

출력 디렉터리에는 컴파일된 그래프, 정책의 LeRobot 설정 및 프로세서 파일, 픽스처가 들어 있습니다.

정책은 학습된 길이만큼의 지시문을 받습니다. 모든 요청을 더 빠르게 하려면
`max_instruction_tokens`로 더 적은 지시문 토큰에 맞춰 컴파일하세요. 컴파일 가이드의
[액션 모델(VLA)](compilation_genai.md#action-models-vla)을 참조하세요.

## 드론 내비게이션(OpenFly)

OpenFly는 드론용 시각-언어 내비게이션 정책입니다. 드론의 전방 카메라, 위치와 방향, 그리고
"fly to the red building and land on its roof" 같은 지시문을 받아 다음 웨이포인트를 반환합니다.
웨이포인트는 x, y, z와 정지 값으로 이루어지며, 정지 값이 정책의 임계값을 넘으면 비행이 끝납니다(이때
웨이포인트의 x, y, z는 0입니다). 언어 모델은 Gated DeltaNet 레이어와 어텐션 레이어를 섞어 쓰고,
액션 엑스퍼트는 언어 모델의 키와 값을 읽으며, 환경마다 학습된 모션 사전 분포가 비행 템플릿을 고르면
엑스퍼트가 이를 다듬습니다. 정책은 비행을 기억합니다. [에피소드 기억](#episode-memory)을 참조하세요.

### 환경 하나와 카메라 크기 하나에 맞춰 컴파일하기

``` console
llima-compile -o openfly_out ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920
```

- `--embodiment`는 정책이 비행할 환경의 이름으로, 체크포인트가 학습된 환경 중 하나입니다. 모션 사전
  분포와 위치 및 액션의 정규화는 그 환경의 것을 사용합니다. 체크포인트에는 기본값이 없으므로
  `--embodiment` 없이 컴파일하면 환경 목록과 함께 거부됩니다.
- `--camera_size HxW`는 카메라가 보내는 프레임 크기(높이 x 너비)입니다. 컴파일되는 이미지 크기는
  이를 따릅니다. `--data`를 지정하면 크기를 데이터셋에서 대신 읽습니다.
- `--max_instruction_tokens N`은 지시문에 예약할 행 수를 정합니다. 아래를 참조하세요.

패키지는 환경 하나와 카메라 크기 하나에 맞춰 컴파일됩니다. 다른 환경에서 비행하거나 다른 카메라를
쓰려면 다시 컴파일하세요. 다른 환경에 대한 요청은 감지되지 않으며, 다른 크기의 프레임은 거부됩니다.

### 짧은 지시문과 긴 지시문

기본적으로 정책은 주변 텍스트를 포함해 최대 349개 토큰의 지시문을 받으며, 모든
요청이 전체 프리픽스를 실행합니다. 지시문이 짧다면 지시문 행을 줄여 컴파일하세요. 모든 요청이 빨라지고,
더 긴 지시문은 잘리지 않고 거부됩니다.

``` console
llima-compile -o openfly_short ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920 \
    --max_instruction_tokens 64
```

`--max_instruction_tokens`는 지시문의 토큰과 그 주변의 고정 텍스트(약 8개 토큰)를 함께 세므로,
가장 긴 지시문에 8을 더한 값을 담을 수 있는 값을 고르세요.

1920 × 1080 카메라에서는 두 빌드가 다음 프리픽스로 컴파일됩니다. 모든 요청의 시간은 프리픽스 행 수에
따라 늘어나므로 짧은 지시문 빌드가 더 빠릅니다.

| 빌드 | 프리픽스 행 | 지시문 최대 길이 |
| --- | --- | --- |
| 기본값 | 512 | 349개 토큰 |
| `--max_instruction_tokens 64` | 224 | 약 56개 토큰 |

### 에피소드 기억

비행의 첫 번째 요청 이후의 각 요청은 비행이 시작된 뒤 드론이 한 일도 읽습니다. 실행된 웨이포인트는
이벤트로 나뉘고, 각 이벤트는 주변 요청의 카메라 프레임에 연결되며, 정책과 함께 컴파일된 인코더가 이를
프롬프트의 행으로 바꿉니다. 이전 요청 이후 실행한 웨이포인트를 `history`에 전달하고, 새 비행의 첫
요청 전에 `clear_caches()`를 호출하세요.
[에피소드 기억이 있는 정책](runtime.md#policies-with-a-memory-of-the-episode)을 참조하세요.

이벤트를 나누는 규칙은 정책 고유의 것입니다(`devkit/policy_contract.json`의 `memory`). 마지막 `window`개의
실행 단계를 보고, 단계가 이전 단계와 `tau_action`보다 크게 다르고 마지막으로 닫힌 뒤 최소 `min_gap`
단계가 지났을 때, 또는 마지막으로 닫힌 뒤 `max_segment` 단계가 지났을 때 이벤트를 닫습니다. `live_tail`이
설정되면 마지막 실행 단계도 이벤트를 닫습니다. 가장 최근의 `max_events`개 이벤트가 유지됩니다.

### 기록된 에피소드와 디바이스 확인

`--data`를 지정하면 컴파일은 에피소드를 기록합니다. 각 에피소드는 한 비행의 첫 프레임부터 시작하는
연속된 요청 4개로, 요청 사이에는 실행된 웨이포인트 12개(액션 청크 하나)의 간격이 있으며, 각 요청에는
이전 요청 이후 실행된 웨이포인트와 부동소수점 정책의 액션이 담깁니다. `--num_fixtures N`은 요청 수를
세므로 `--num_fixtures 8`은 비행 두 개를 기록합니다. 요청 4개를 만들기에 너무 짧은 비행은 건너뛰며,
컴파일은 건너뛴 수를 출력합니다. 비행의 지시문은 데이터셋의 `caption`입니다. 다른 지시문을 기록하려면
`-c`로 전달하는 설정 파일에 `get_layer_configuration`과 함께
`get_episode_instruction(model_properties, episode)`를 정의하세요. `episode`에는 비행의 `index`,
`environment`, `dataset`, `instruction`(데이터셋의 것), `length`가 들어 있으며, 함수는 기록할
지시문을 반환하거나 데이터셋의 것을 유지하려면 `None`을 반환합니다.

``` console
llima-compile -c layers.py -o openfly_out ./openfly_checkpoint --embodiment <environment> \
    --data ./flights_dataset --num_fixtures 8
```

데이터셋은 LeRobot 데이터셋(v3, 또는 에피소드당 파일 하나인 v2.1)입니다. 컴파일된 지시문 행에 맞지
않는 지시문은 무엇이든 기록되기 전에 해당 비행의 이름과 함께 거부됩니다. 더 큰
`--max_instruction_tokens`로 컴파일하거나, `get_episode_instruction`에서 그 비행에 대해 더 짧은
지시문을 반환하세요. 기록된 에피소드가 있는 패키지에서 `llima run`
([DevKit에서 로봇 정책 확인하기](runtime.md#check-a-robot-policy-on-your-devkit))은
모든 에피소드를 지운 기억에서 시작해 순서대로 재생하고 에피소드마다 한 줄을 출력합니다. 이 줄에는
단계 수, 액션의 평균 코사인과 평균 오차, 가장 나쁜 단계, 그리고 기억 이벤트가 컴파일 시 기록된 것과
같은 단계의 비율인 `events`가 표시됩니다.

기록된 각 요청에는 정책의 결정도 담깁니다. 모션 사전 분포가 고른 비행 템플릿, 각 웨이포인트의 정지 값과
임계값의 비교, 마지막 웨이포인트의 위치입니다. 이들은 빌드를 부동소수점 정책과 비교하기 위해 기록되며
PASS 또는 FAIL을 결정하지 않습니다. 기록된 각 요청에는 부동소수점 정책의 템플릿 마진, 즉 상위 두 템플릿
점수의 차이도 담기며, 디바이스 확인은 템플릿이 일치하지 않을 때 이를 함께 출력합니다.

### 정밀도

레이어 설정에서 OpenFly 패키지의 파트는 비전 타워(`VISION`), 언어 모델의 Gated DeltaNet 레이어
(`LINEAR`)와 어텐션 레이어(`PRE`, `CACHE`, `POST`), 액션 엑스퍼트(`ACTION_EXPERT`), 모션 사전
분포(`SOURCE_PRIOR`), 메모리 인코더(`MEMORY_ENCODER`)입니다. 레이어는 `node_precision`으로 개별
프로젝션을 더 높은 정밀도로 유지할 수 있습니다.
[Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file)를 참조하세요.

## 컴파일된 정책이 기대하는 것

모델 디렉터리의 `devkit/policy_contract.json`은 요청을 설명합니다. 필요한 것은 아래 필드이며,
파일의 나머지는 런타임용입니다.

``` json
{
  "cameras": [
    {"key": "observation.images.image", "order": 0, "source_height": 256, "source_width": 256, "optional": true},
    {"key": "observation.images.image2", "order": 1, "source_height": 256, "source_width": 256, "optional": true}
  ],
  "state": {"key": "observation.state", "size": 8},
  "actions": {"key": "action", "size": 7, "horizon": 50},
  "robot": {"fps": 10.0}
}
```

- `cameras`: 카메라마다 프레임 하나를 `order` 순서로 보냅니다. `key`는 학습 데이터셋에서의
  카메라 이름입니다. `optional` 카메라는 요청에서 생략할 수 있습니다.
- `state.size`: 상태 값의 개수로, 데이터셋의 `observation.state` 순서로 이어 붙입니다.
- `actions.horizon` × `actions.size`: 요청이 반환하는 액션 청크의 형태입니다.
- `robot.fps`: 정책이 학습된 제어 주기입니다.

OpenFly 계약에는 다음도 있습니다.

- `environment`: 패키지를 컴파일한 대상 환경입니다.
- `actions.stop`: 정지 규칙 `{"lane", "threshold", "zero_lanes"}`입니다. 로봇 단위로 `lane` 값이
  `threshold`를 넘는 웨이포인트는 `zero_lanes`가 0으로 설정됩니다.
- `memory`: 에피소드 기억 `{"mode", "window", "tau_action", "min_gap", "max_segment",
  "live_tail", "max_events", "tokens_per_event", "max_age", "prompt"}`입니다. `mode`는 항상
  명시되며, `"causal"`이 유일한 규칙입니다.

## 카메라

각 카메라 프레임은 카메라에서 나온 그대로 `uint8` RGB로 보냅니다. 정책이 학습 때와 똑같이
크기 조정, 패딩, 자르기, 정규화를 하므로 프레임을 직접 크기 조정하거나 정규화하지 마세요.

- π0.5와 SmolVLA는 모든 크기의 프레임을 받습니다. 패딩을 넣어 크기를 조정합니다.
- GR00T와 OpenFly는 정책을 컴파일할 때 정해진 하나의 프레임 크기, 즉 계약의 `source_height` × `source_width`에
  맞춰 자르고 크기를 조정합니다. 다른 크기의 프레임은
  `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`로 거부됩니다.

## 발생할 수 있는 오류

| 메시지 | 원인 | 조치 |
| --- | --- | --- |
| `<checkpoint> has no config.json` | 디렉터리가 저장된 정책이 아닙니다. | LeRobot이 정책을 저장한 디렉터리를 `llima-compile`에 지정하세요. |
| `<checkpoint> has no <file>; LeRobot saves it with the policy` | 프로세서 또는 통계 파일이 없습니다. | 가중치만이 아니라 정책 디렉터리 전체를 복사하세요. |
| `Unknown action-model family '<name>'; known: ...` | 체크포인트의 정책 유형이 지원되지 않습니다. | 위에 나열된 정책 중 하나를 사용하세요. |
| `The SmolVLA backbone <repository> is not in the local Hugging Face cache; ...` | SmolVLM 백본 파일을 다운로드하지 않았습니다. | 메시지가 출력하는 `hf download` 명령을 실행하거나, 파일을 담은 폴더를 `--tokenizer`로 지정하세요. |
| `<family>: the --tokenizer folder <dir> has no <files>; ...` | `--tokenizer`로 지정한 폴더에 정책이 읽는 파일이 없습니다. | 메시지에 나온 파일을 백본의 Hugging Face 저장소에서 그 폴더로 다운로드하세요. |
| `<dir> is not a LeRobot dataset (no meta/info.json)` | `--data`가 LeRobot 데이터셋을 가리키지 않습니다. | 데이터셋의 루트 디렉터리를 전달하세요. |
| `<option> does not apply to <family> checkpoints (llima-compile --<option>)` | 이를 사용하지 않는 계열에 `--embodiment`, `--camera_size` 또는 `--tokenizer`가 지정되었습니다. | 옵션을 빼세요. |
| `--<option> applies to action-model checkpoints only` | 정책이 아닌 모델에 정책 옵션이 지정되었습니다. | 옵션을 빼세요. |
| `memory.mode ... only the causal rule is supported`, 또는 `... has no mode (memory.mode)` | 정책 계약의 memory 블록이 다른 이벤트 규칙을 명시하거나 규칙이 없습니다. | 이 LLiMa로 패키지를 다시 컴파일하세요. |
| `episode <n> (environment <name>): its instruction needs about <k> prompt tokens; the model is compiled for <m> ...` | 기록된 비행의 지시문이 컴파일된 지시문 행보다 깁니다. | 더 큰 `--max_instruction_tokens`로 컴파일하거나, `-c` 파일의 `get_episode_instruction`에서 그 비행에 대해 더 짧은 지시문을 반환하세요. |
| `resume would change the package written from other inputs: ...` | 원래 빌드와 다른 옵션, 체크포인트 파일 또는 도구 버전으로 `--resume`이 지정되었습니다. | 같은 것을 전달하거나 `--resume` 없이 다시 빌드하세요. |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | 유지된 픽스처를 기록한 데이터셋과 샘플이 다른 데이터셋으로 `--resume`이 지정되었습니다. | 픽스처를 기록한 데이터셋을 전달하거나 `--resume` 없이 다시 빌드하세요. |
| `resume would rewrite <file> with another <key>: ...` | `--resume`이 엔진의 계약 파일(`policy_contract.json`, `vla_config.json`)을 재개하는 빌드와 다른 내용으로 쓰려고 했습니다. 예를 들어 유지된 픽스처가 기록하지 않은 데이터셋 에피소드 때문에 로봇의 휴지 자세가 바뀐 경우입니다. | 같은 체크포인트, 옵션, 데이터셋을 전달하거나 `--resume` 없이 다시 빌드하세요. |
| `... the group size must divide the input channels` | 사전 양자화된 체크포인트가 LLiMa가 읽을 수 없는 그룹 크기를 사용합니다. | 입력 채널 128개 또는 256개 그룹으로 양자화하세요. |

## 다음 단계

- [Quantizing a VLA for LLiMa](quantizing_vla.md): 파트별 정밀도와
  사전 양자화된 체크포인트.
- Neat로 C++ 또는 Python 애플리케이션에서 [로봇 정책 실행](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy).
- [예제](https://developer.sima.ai/examples): 정책으로 SO-101 팔을 구동합니다.
