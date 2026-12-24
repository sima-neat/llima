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

Modalix DevKit, 플랫폼 릴리스 3.0.0에서 측정했습니다. 카메라 열은 카메라 수와 각 요청에서
보내는 프레임 크기(높이 × 너비)를 나타냅니다. 요청당 시간은 카메라 프레임 입력부터 액션 출력까지의
중앙값 시간이며, 카메라 전처리를 포함합니다.

정확도는 정책의 데이터셋에서 기록한 8개 요청에 대해 DevKit의 액션을 부동소수점 정책과 비교한 것으로,
평균 코사인 유사도(1이면 동일)와 평균 절대 오차이며 둘 다 정책의 정규화된 액션 단위입니다.
어느 그래프에든 INT8 또는 INT4 가중치가 있는 빌드는 코사인 0.995 이상, 오차 0.03 이하에서 통과하며,
모든 그래프가 BF16으로 유지되는 빌드에는 0.999와 0.01 기준이 적용됩니다.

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
  재개하는 빌드에는 같은 파일을 담은 폴더를 지정해야 합니다.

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
  달라집니다. `--data`를 전달하거나 `ActionCompileOptions`에서 `camera_size=(height, width)`를
  설정하세요.
- 상대 액션을 쓰는 체크포인트에는 `--data`를 전달하세요. 데이터셋의 액션 이름을 정책의 프로세서
  파일에 기록하며, LeRobot 롤아웃에 이 이름이 필요합니다.

DiT 블록에는 INT4 가중치를 권장합니다.
[Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file)의 GR00T 예를 참조하세요.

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

## 카메라

각 카메라 프레임은 카메라에서 나온 그대로 `uint8` RGB로 보냅니다. 정책이 학습 때와 똑같이
크기 조정, 패딩, 자르기, 정규화를 하므로 프레임을 직접 크기 조정하거나 정규화하지 마세요.

- π0.5와 SmolVLA는 모든 크기의 프레임을 받습니다. 패딩을 넣어 크기를 조정합니다.
- GR00T는 정책을 컴파일할 때 정해진 하나의 프레임 크기, 즉 계약의 `source_height` × `source_width`에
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
| `resume would change the package written from other inputs: ...` | 원래 빌드와 다른 옵션, 체크포인트 파일 또는 도구 버전으로 `--resume`이 지정되었습니다. | 같은 것을 전달하거나 `--resume` 없이 다시 빌드하세요. |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | 유지된 픽스처를 기록한 데이터셋과 샘플이 다른 데이터셋으로 `--resume`이 지정되었습니다. | 픽스처를 기록한 데이터셋을 전달하거나 `--resume` 없이 다시 빌드하세요. |
| `resume would rewrite <file> with another <key>: ...` | `--resume`이 엔진의 계약 파일(`policy_contract.json`, `vla_config.json`)을 재개하는 빌드와 다른 내용으로 쓰려고 했습니다. 예를 들어 유지된 픽스처가 기록하지 않은 데이터셋 에피소드 때문에 로봇의 휴지 자세가 바뀐 경우입니다. | 같은 체크포인트, 옵션, 데이터셋을 전달하거나 `--resume` 없이 다시 빌드하세요. |
| `... the group size must divide the input channels` | 사전 양자화된 체크포인트가 LLiMa가 읽을 수 없는 그룹 크기를 사용합니다. | 입력 채널 128개 또는 256개 그룹으로 양자화하세요. |

## 다음 단계

- [Quantizing a VLA for LLiMa](quantizing_vla.md): 파트별 정밀도와
  사전 양자화된 체크포인트.
- Neat로 C++ 또는 Python 애플리케이션에서 [로봇 정책 실행](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy).
- [예제](https://developer.sima.ai/examples): 정책으로 SO-101 팔을 구동합니다.
