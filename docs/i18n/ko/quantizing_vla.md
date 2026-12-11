# LLiMa용 VLA 양자화

LLiMa는 vision-language-action(VLA) 정책을 LLM 및 VLM과 같은 정밀도로 컴파일합니다.
이 페이지에서는 그래프별 정밀도를 선택하는 방법과 이미 양자화된
체크포인트를 가져오는 방법을 설명합니다.

## 정밀도

각 그래프의 정밀도는 하나입니다. 세 가지 모두 활성화는 BF16입니다. INT8 또는 INT4 가중치를 가진
레이어는 BF16 입력을 레이어 안에서 토큰별로 양자화합니다.

| 정밀도 | 가중치 | 참고 |
| --- | --- | --- |
| `BF16` | BF16 | 기준 품질입니다. 레이어 설정을 주지 않으면 모든 그래프가 BF16입니다. |
| `A_BF16_W_INT8` | INT8, 출력 채널마다 스케일 1개 | VLA 그래프에 권장합니다. |
| `A_BF16_W_INT4` | INT4, 출력 채널과 입력 채널 256개 그룹마다 스케일 1개 | 가중치 전송량이 INT8의 절반입니다. INT8과 같은 기준이 적용됩니다. GR00T의 DiT 블록에 권장합니다. |

LLiMa는 가중치를 가장 가까운 코드로 반올림해 양자화합니다. 캘리브레이션은 실행하지 않습니다.

`--data`로 기록한 픽스처에는 빌드가 부동소수점 레퍼런스에 대해 지켜야 할 기준이 픽스처 전체의 평균으로 담깁니다.
모든 그래프가 BF16인 빌드는 코사인 0.999 이상, 평균 오차 0.01 이내, 어느 그래프에든 INT8 또는 INT4 가중치가 있는 빌드는
0.995 이상, 0.03 이내입니다. 어떤 폭으로 기준을 지킬지는 레이어 설정에서 고릅니다.

π0.5의 액션 엑스퍼트에는 `A_BF16_W_INT8`이 계속 권장되며 `A_BF16_W_INT4`는 선택지입니다.
나머지는 같은 빌드로 DevKit(LIBERO)에서 측정한 결과:

| 액션 엑스퍼트 | 요청당 시간 | 평균 코사인 | 평균 오차 |
| --- | --- | --- | --- |
| `A_BF16_W_INT8` | 310 ms | 0.9969 | 0.0157 |
| `A_BF16_W_INT4`, 가장 가까운 코드로 반올림 | 282 ms | 0.9962 | 0.0296 |

가장 가까운 코드로 반올림한 INT4는 평균 오차에서 겨우 기준 안에 듭니다(기준은 0.03).
연속적인 액션 차원의 오차는 대략 두 배가 됩니다.

INT4 가중치는 GR00T의 DiT 블록처럼 헤드의 가중치가 병목이 될 만큼 클 때 효과가 있으며, 작은 헤드에서는 이득이 없습니다.
SmolVLA의 액션 엑스퍼트는 INT4 가중치로 평균 코사인 0.99473, 평균 오차 0.06209로 기준을 벗어났고
(INT8에서는 0.99948과 0.02127), 5.5 ms 더 느렸습니다.

## 설정 파일로 정밀도 선택

`-c`로 설정 파일을 전달합니다. LLiMa는 그래프마다 한 번
`get_layer_configuration(model_properties, layer)`을 호출합니다:

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "CACHE":
        return {"precision": "BF16"}
    if layer["part"] == "ACTION_EXPERT":
        # layer["index"] is the first expert layer inside the graph.
        return {"precision": "A_BF16_W_INT8"}
    return {"precision": "A_BF16_W_INT8"}
```

GR00T에서는 DiT 블록에 INT4 가중치, 비전 타워, 백본 레이어, 컨텍스트 그래프, K/V 프로듀서에 INT8,
상태 인코더, 액션 인코더, 액션 디코더에 BF16을 씁니다:

``` python
INT8 = {"PRE", "POST", "VISION", "CONTEXT_LAYER", "KV_PRODUCER"}


def get_layer_configuration(model_properties, layer):
    if layer["part"] == "DIT_BLOCK":
        return {"precision": "A_BF16_W_INT4"}
    return {"precision": "A_BF16_W_INT8" if layer["part"] in INT8 else "BF16"}
```

Modalix DevKit에서 한 SO-101 체크포인트에 대해, INT4 DiT 블록은 기준을 지켰고 INT8 DiT 블록보다 액션 단계를
약 18% 빠르게 했습니다(입력 채널 256개 그룹).

- DiT 블록을 INT8로 하려면 문자열 하나만 바꾸면 됩니다: `DIT_BLOCK`에 `A_BF16_W_INT8`을 반환하세요.
- 입력 채널 512개 그룹은 레이어 설정으로 고를 수 없으며, 그 코드로 내보낸 compressed-tensors
  체크포인트에서 옵니다(아래 참조).

VLA의 경우 `model_properties`에는 다음이 들어 있습니다:

- `"model_type"`: 예: `"vla-pi05"`.
- `"num_hidden_layers"`: 프리픽스가 실행하는 백본 레이어 수.
- `"layer_types"`: 해당 레이어 각각의 어텐션 유형.
- `"part_layers"`: 액션 헤드 파트마다 각 그래프의 `[first, end)` 레이어.
  예: `{"ACTION_EXPERT": [[0, 18]]}`.

`layer["part"]` 값은 다음과 같습니다:

- 백본의 `"VISION"`, `"PRE"`, `"CACHE"`, `"POST"`(프리픽스 그래프, `is_group`은 `True`);
- 액션 헤드 파트 `"ACTION_EXPERT"`, `"CONTEXT_LAYER"`, `"KV_PRODUCER"`, `"STATE_ENCODER"`,
  `"ACTION_ENCODER"`, `"DIT_BLOCK"`, `"ACTION_DECODER"`.

헤드 파트의 `index`는 그래프 안의 첫 번째 레이어 또는 블록이므로, 그래프당 레이어 수가
바뀌어도 설정이 그대로 동작합니다.

## 사전 양자화된 체크포인트

LLiMa는 선형 레이어가 다른 도구로 양자화된 체크포인트도 컴파일합니다.
단, 체크포인트가 compressed-tensors를 사용해야 합니다:

- 체크포인트 `config.json`의 `quantization_config`에서 `quant_method`가
  `compressed-tensors`, `format`이 `pack-quantized`일 것;
- 가중치는 INT32에 패킹된 대칭 4비트 또는 8비트 코드일 것(`weight_packed`,
  `weight_scale`, `weight_shape`, `weight_zero_point` 없음);
- 스케일은 출력 채널마다, 또는 입력 채널 128개나 256개 그룹마다일 것;
- 텐서 이름은 정책 자체의 이름으로, 부동소수점 체크포인트와 같을 것.

각 그래프는 저장된 가중치의 정밀도를 따릅니다. 그래프에 다른 정밀도를 요구하는
설정 파일은 오류입니다. 하나의 그래프로 컴파일되는 선형 레이어는 같은 방식으로
저장되어야 합니다: 모두 INT8, 모두 INT4, 또는 모두 부동소수점.

이 경로는 액션 모델에 대해 아직 처음부터 끝까지 검증되지 않았습니다: 실제
compressed-tensors 액션 체크포인트를 컴파일해 디바이스에서 실행한 적이 아직 없습니다.
LLiMa는 올바르게 읽을 수 없는 것을 거부합니다: 열을 패딩하는 패킹, 입력 채널 수를
나누어떨어지게 하지 않는 그룹 크기, 어떤 컴파일된 그래프도 쓰지 않는 양자화된 선형
레이어(아래에 나열된 레이어만 양자화하세요).

LLiMa가 그래프로 컴파일하는 선형 레이어는
`ActionModel.compiled_linears()`로 확인할 수 있습니다. 나머지 선형 레이어는 컴파일되지 않습니다.
예를 들어 π0.5의 시간 MLP와 적응형 정규화 투영은 컴파일 시 FP32로 스텝별
테이블에 접혀 들어가며, 양자화되어 저장된 경우 먼저 역양자화됩니다.

SmolVLA의 액션 임베딩(`action_in_proj`)과 시간 MLP 입력 레이어(`action_time_mlp_in`)의
액션 쪽 절반은 컴파일 시 전문가의 첫 번째 그래프에 있는 하나의 선형 레이어와 스텝별 테이블로
다시 접혀 들어갑니다. LLiMa는 그 레이어를 역양자화된 체크포인트 가중치로부터 FP32로 계산하고
그래프의 정밀도로 양자화하므로, 이 두 레이어의 저장된 코드는 유지되지 않습니다.

``` python
from sima_lmm.model.action.action_model import ActionModel

model = ActionModel.from_checkpoint("pi05_checkpoint", "out/sima_files")
targets = model.compiled_linears()
```

### llm-compressor로 compressed-tensors 체크포인트 만들기

GPTQ, AWQ, AutoRound는 정책의 PyTorch 모듈에 대해 [llm-compressor](https://github.com/vllm-project/llm-compressor)
에서 실행합니다. 목록에 있는 선형 레이어만 대칭으로 양자화하고
`save_compressed=True`로 저장하세요. 가중치 전용 최소 레시피:

``` python
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(
    targets=targets,            # from ActionModel.compiled_linears()
    scheme="W4A16",            # symmetric INT4, groups of 128
)
```

정책의 `config.json`, 프로세서 파일, 통계를 저장한 가중치 옆에 복사하고,
llm-compressor가 작성하는 `quantization_config`를 추가하세요.

### 양자화 인식 학습

이 정밀도에 맞춰 정책을 학습하려면
[sima-neat/qat](https://github.com/sima-neat/qat)를 사용하세요. 파인튜닝 중에 LLiMa의
`A_BF16_W_INT8`와 `A_BF16_W_INT4`를 시뮬레이션하고, `llima-compile`이 그대로 받는
compressed-tensors 체크포인트를 저장합니다.
