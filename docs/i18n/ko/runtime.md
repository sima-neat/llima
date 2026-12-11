# LLiMa 명령줄 인터페이스

`llima` CLI를 사용하여 Modalix에서 사전 컴파일된 모델을 관리하고 간단한 런타임 테스트를 수행합니다. 이는 모델이 로드되고, 프롬프트를 수신하고, 출력을 생성하는지 확인하는 데 유용합니다. 그런 다음 Neat Framework의 직접 API 또는 Neat GenAI 서버 엔드포인트와 통합하기 전에 이를 확인하는 데 도움이 됩니다.

## 모델 관리자

LLiMa는 `llima` CLI를 통해 모델 관리자를 제공합니다. 이를 통해 미리 컴파일된 모델을 검색, 다운로드, 목록으로 표시, 제거하고 명령줄에서 직접 실행할 수 있습니다. 모델은 기본적으로 `/media/nvme/llima/models`에 저장됩니다. 다른 모델 디렉터리를 사용하려면 `LLIMA_MODELS_PATH`를 설정하십시오.

사용 가능한 모델을 찾아보세요:

``` console
modalix:~$ llima search
modalix:~$ llima search qwen
```

이름으로 모델을 다운로드하되, `simaai/` 조직 접두사는 사용하지 마세요.

``` console
modalix:~$ llima pull Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

모델 아티팩트를 동시에 다운로드하며, 가장 큰 아티팩트부터 먼저 다운로드하도록 예약합니다. 일시적인 HTTP 오류는 자동으로 재시도됩니다. 동일한 모델에 대한 다운로드는 순차적으로 진행되며, 다운로드를 취소해도 이미 다운로드되고 검증된 모든 아티팩트는 유지됩니다.

로컬에 설치된 모델 목록을 확인하고 제거합니다.

``` console
modalix:~$ llima list
modalix:~$ llima rm Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

## LLiMa를 실행 중입니다.

Modalix에서 초기 모델 검증을 위해 간단한 런타임으로 `llima run`을 사용합니다.

CLI 모드에서는 기본적으로 채팅 기록이 활성화됩니다. 각 프롬프트와 응답은 사용자가 `clear history`를 사용하여 기록을 지울 때까지 다음 대화의 맥락으로 유지됩니다. 프롬프트와 함께 제출한 이미지와 오디오도 기록의 일부로 유지됩니다. `clear history`는 제출된 프롬프트, 응답 및 첨부 파일을 삭제합니다. 설정된 시스템 프롬프트는 `clear system`으로 삭제하거나 `set system`으로 교체할 때까지 활성 상태로 유지됩니다.

``` console
modalix:~$ llima run <model> [options]
```

| 논쟁 | 설명 |
|----|----|
| `model` | 모델 ID 또는 경로(예: `Qwen3-VL-8B-Instruct-a16w4`). |
| `--stt_model_path` | 음성-텍스트 변환 모델에 대한 ELF 파일 경로(선택 사항). |

사용 가능한 모든 옵션에 대해 `llima run -h`를 실행합니다.

기본값(`auto`)에서는 원시 `.bin` 파일이 모델의 `devkit/` 디렉터리에 있으면
임베딩 테이블을 오프로드합니다. 해당 파일이 없으면 테이블은 DRAM에 유지됩니다.
NVMe가 아닌 스토리지는 읽기 속도가 느려 성능이 저하될 수 있으므로 경고가 표시됩니다.
테이블을 DRAM에 유지하려면 `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=off llima run <model>`을 실행합니다.
오프로드를 필수로 설정하려면 `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=on llima run <model>`을 실행합니다.
이 경우 원시 파일이 없거나 유효하지 않으면 명령이 실패합니다.

**예시**

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

### 디버깅: MLA 프로그램의 입력과 출력 저장하기

`SIMA_LLIMA_RUN_SAVE_INOUTS=1`을 설정하면 엔진은 실행하는 각 MLA 프로그램의 모든 입력과 출력을
`debug/model_io/<program>/ifm<i>/<n>.bin` 및 `.../ofm<i>/<n>.bin`에 실행마다 파일 하나씩 기록합니다
(`SIMA_LLIMA_RUN_SAVE_INOUT_DIR`로 다른 디렉터리를 지정할 수 있습니다). `SIMA_LLIMA_RUN_SAVE_INOUT_FILTER`는
저장 대상을 일부 프로그램으로 제한합니다. 값은 프로그램 이름(확장자를 뺀 ELF 파일 이름)의 일부를 쉼표로
구분한 목록이며, 그중 하나가 이름에 포함된 프로그램이 저장됩니다(대소문자 구분). 예를 들어 첫 번째
레이어의 프로그램과 메모리 인코더만 저장하려면:

``` console
modalix:~$ SIMA_LLIMA_RUN_SAVE_INOUTS=1 SIMA_LLIMA_RUN_SAVE_INOUT_FILTER=layer0_,memory_encoder llima run <model>
```

## 대화형 명령어

CLI 모드에서 `llima run`을 실행하면 프롬프트에서 다음 명령어를 사용하십시오.

| 명령 | 설명 |
|----|----|
| `add image <file>` | 현재 프롬프트 컨텍스트에 이미지를 추가합니다. |
| `add audio <file>` | 오디오를 지원하는 채팅 모델에 오디오를 첨부합니다. |
| `set system <prompt>` | 시스템 프롬프트를 설정합니다. |
| `clear system` | 시스템 프롬프트, 채팅 기록 및 첨부 파일을 삭제합니다. |
| `clear history` | 시스템 프롬프트는 유지하면서 제출된 프롬프트, 응답 및 첨부 파일을 삭제합니다. |
| `print history` | 채팅 기록을 인쇄합니다. |
| `set audio <file>` | 음성 파일을 텍스트로 변환할 파일로 설정합니다. |
| `set language <lang>` | 음성 인식에 사용되는 언어 설정을 지정합니다. |
| `set lora <name>` | `npy_files` 폴더에서 LoRA 가중치를 사용하세요. |
| `unset lora` | LoRA 모델을 기본 모델로 되돌립니다. |
| `enable-thinking` | 사고 모드를 활성화하고 채팅 기록을 삭제합니다. |
| `disable-thinking` | 사고 모드를 비활성화하고 채팅 기록을 삭제합니다. |
| `quit` | 그만두세요. |
| `help` | 사용 가능한 명령어를 출력합니다. |

오디오를 지원하는 채팅 모델에서는 `add audio <file>` 다음에 질문이나 음성 인식 요청을 입력할 수 있습니다. `clear history`는 첨부 파일을 삭제합니다. 클립은 컴파일된 오디오 길이(`--max_audio_duration`)와 컨텍스트 제한을 넘지 않아야 합니다. `set audio`는 별도로 설정된 음성-텍스트 변환 모델을 사용합니다.


## DevKit에서 로봇 정책 확인하기

로봇 정책(`llima-compile --data`로 컴파일한 액션 모델)에 대해 `llima run`은 채팅을 여는 대신 빌드를
확인합니다. 컴파일할 때 기록된 모든 요청을 DevKit에서 실행하고, 그 액션을 부동소수점 정책의 액션과
비교하며, 요청 시간을 측정합니다.

``` console
modalix:~$ llima run <model> [--repeat N]
```

| 인수 | 설명 |
|----|----|
| `model` | 배포한 정책의 모델 ID 또는 경로(`fixtures/` 디렉터리 포함). |
| `--repeat` | 지연 시간으로 측정할 요청 수(기본값 20). 한 번의 워밍업 요청 후에 측정합니다. |

기록된 요청에 대한 평균이 컴파일이 정책과 함께 저장한 정확도 기준(`fixtures/fixtures.json`, 빌드의 정밀도로
정해짐)을 충족하면 확인이 통과합니다. 액션은 정규화된 액션 단위로 비교됩니다. 로봇 단위 줄은 로봇이 보내는
그대로의 지시 텍스트와 상태로 같은 비교를 반복한 결과입니다.

``` console
modalix:~$ llima run pi05_out
Loading the policy
DevKit actions against the floating-point policy on 8 recorded requests
Precision A_BF16_W_INT8, compared in normalized action units
request       cosine   mean error
s00          0.99981      0.01071
s01          0.99992      0.01249
s02          0.99989      0.01128
s03          0.99990      0.01670
s04          0.98095      0.02396
s05          0.99515      0.02914
s06          0.99992      0.00835
s07          0.99998      0.01303
mean         0.99694      0.01571
bar         >= 0.995      <= 0.03
Robot action units (instruction text and state as sent by a robot): mean error 0.00517
Latency p50 310.7 ms, p90 310.8 ms (20 requests after 1 warm-up)
PASS
```

기준을 벗어난 빌드는 다음과 같이 끝납니다.

``` console
FAIL: mean cosine 0.98950 is below the bar 0.995
Raise the precision of a part of the policy and compile again (see "Quantizing a VLA for LLiMa").
```

[Quantizing a VLA for LLiMa](quantizing_vla.md)를 참조하세요. 정밀도에 기준이 없는 정책은 대신
`REPORT ONLY`로 끝납니다.

에피소드 기억이 있는 정책은 전체 에피소드를 기록합니다. `llima run`은 각 에피소드를 순서대로 재생하며,
모든 단계를 그 이전에 로봇이 실행한 액션과 함께 실행하고 에피소드마다 한 행을 출력합니다.
이산적인 결정(정지하거나, 몇 개의 템플릿 궤적 중 하나에서 각 응답을 시작하는 것)도 내리는 정책은
로봇 단위 응답에서 그 결정을 확인합니다.

``` console
2 episodes, every step in order with its recorded history
episode    steps    cosine   mean error  worst step  events   stop  template  end point
e00            4   0.99871      0.01012         s02   1.000    4/4       3/4      0.081
e01            4   0.99902      0.00987         s05   1.000    4/4       4/4      0.064
mean         0.99886      0.01000
bar         >= 0.995      <= 0.03
Robot action units (instruction text and state as sent by a robot): mean error 0.01130
Decisions of the robot-unit answers against the floating-point policy (the reference)
stop       8 of 8 requests stop where the reference does (lane 3 above 0.7, ties within 0.02 agree); report only
template   7 of 8 requests start from the reference's template; report only
           s01: template 2, the reference's 0 (recorded margin at the request frames 0.114)
end point  8 of 8 requests end within 0.5 robot units of the reference (mean 0.052, max 0.081 at s02); report only
Latency p50 58.5 ms, p90 60.3 ms (20 requests after 1 warm-up)
PASS
```

| 리포트 항목 | 의미 |
|----|----|
| `events` | 에피소드별로, 엔진이 실행된 액션에서 잘라 낸 기억 이벤트가 기록된 이벤트와 같은 단계의 비율입니다. |
| `stop` | 응답이 기준과 같은 웨이포인트에서 정지하는 요청 수입니다. 정지 레인이 정책의 임계값을 넘으면 정지로 봅니다. 임계값의 동률 범위 안에 있는 값은 어느 쪽이든 일치로 간주합니다. |
| `template` | 기준과 같은 템플릿 궤적에서 시작하는 요청 수입니다. 불일치마다 기준의 상위 두 템플릿 간 마진이 함께 표시됩니다. 마진이 작으면 기준 자체도 동률에 가까웠다는 뜻입니다. |
| `end point` | 응답의 마지막 웨이포인트와 기준의 마지막 웨이포인트 사이의 거리로, 위치 레인에 대해 로봇 단위로 계산합니다. 에피소드 열은 해당 에피소드에서 가장 큰 거리입니다. |
| `report only` 또는 `bar N of M` | 결정 확인이 실행을 실패시킬 수 있는지 여부입니다. `report only` 확인은 출력되지만 종료 상태를 바꾸지 않습니다. |

열과 줄은 컴파일이 정책에 대해 기록한 결정에 대해서만 나타납니다. 기준이 있는 결정 확인이 기준에
미치지 못하면 `FAIL:` 줄이 추가되고(예: `FAIL: 7 of 8 requests stop where the reference does, the bar is 8`)
종료 상태는 `1`입니다.

| 종료 상태 | 의미 |
|----|----|
| `0` | 평균이 기준 안에 있거나 정책에 기준이 없으며, 기준이 있는 모든 결정 확인이 기준을 충족합니다. |
| `1` | 평균이 기준을 벗어났거나, 기준이 있는 결정 확인이 기준에 미치지 못합니다. |
| `2` | 확인을 실행할 수 없었습니다: 기록된 요청이 없거나, 액션 모델이 받지 않는 옵션이거나, 로드 오류입니다. |

`llima run`은 먼저 실행 중인 `llima run` 세션을 중지합니다. 정책에 대해서는 `--mode web`과 채팅 옵션이
거부됩니다. `fixtures/`가 없으면 `--data`로 정책을 컴파일하고 다시 배포하세요. 시간이 어디에 쓰이는지 보려면
`SIMA_LLIMA_RUN_PROFILE=1 llima run <model>`을 실행하세요. 엔진은 요청마다 `action-timing` 줄 하나를 현재
디렉터리의 `run.cpp.log`에 기록합니다.

## Neat를 사용하여 애플리케이션을 구축하세요.

`llima run`을 사용하여 모델을 검증한 후,
[GenAI 모델](/develop-apps/development-workflow/genai-model/)을 사용하여 일반적인 API 엔드포인트를 통해 서비스를 제공하거나, C++ 또는 Python 애플리케이션에서 직접 사용하십시오.

## LLiMa 0.7 이후의 C++ API 이름

LLiMa 0.7 C++ API는 [기여하기](contributing.md)의 명명 규칙을 따릅니다.
헤더, 타입, 열거형 값에는 `PascalCase`를 사용하고 함수와 필드에는 `snake_case`를 사용합니다.
`model.generate(chat, options)`와 `ModelOptions::max_cache_slots`가 그 예입니다.
`<sima_lmm/VisionLanguageModel.hpp>`를 포함하고 결과의 종료 이유에는 `FinishReason`을 사용하세요.
CLI, Python API, 컴파일된 모델 형식은 변경되지 않습니다.

## 독립적인 프롬프트 컨텍스트 재사용

독립 실행형 LLiMa CLI, 웹 모드, ZMQ 서버는 이름 없는 컨텍스트를 사용합니다.

C++ 애플리케이션은 `ModelOptions.max_cache_slots`(기본값 1)로 제한된 풀을 로드하고 `GenerationOptions.cache_id`로 컨텍스트를 선택할 수 있습니다.

```cpp
#include <sima_lmm/VisionLanguageModel.hpp>

simaai::llima::VisionLanguageModel model(model_dir, {.max_cache_slots = 4});
auto chat = model.create_chat();
chat.add_query("Hello");
simaai::llima::GenerationOptions options;
options.cache_id = "assistant";
auto result = model.generate(chat, options);
model.remove_cache("assistant");
```

매번 전체 프롬프트 또는 기록을 보내세요. ID는 재사용할 접두사 상태를 선택하며 애플리케이션 메시지를 저장하지 않습니다. ID를 생략한 기존 컨텍스트도 슬롯 하나를 사용합니다. 장치 캐시 저장소는 슬롯의 첫 사용 시 할당되고 가중치와 실행 작업 공간은 공유됩니다. `get_cache_bytes_per_slot()`은 슬롯당 장치 바이트 수를, `get_cache_count()`는 기존 컨텍스트를 포함한 할당 수를 반환합니다. `remove_cache()`는 이름이 지정된 연결을, `clear_caches()`는 모든 연결을 해제하지만 물리적 할당은 유지합니다. 한도에 도달한 상태에서 새 ID를 요청하면 `CacheCapacityError`가 발생하며 자동 제거는 없습니다. 생성 중에도 `get_cache_count()`를 사용할 수 있습니다. 캐시를 제거하거나 지우려면 모델이 유휴 상태여야 합니다. 취소는 선택된 컨텍스트를 무효화하고 LoRA 변경은 모든 컨텍스트를 무효화합니다. 추측 디코딩에서는 대상 모델에만 슬롯 한도를 설정합니다. 초안 모델은 대응하는 슬롯을 필요할 때 할당하고, 한도가 다른 대상 모델들이 초안 모델을 공유할 때도 재사용할 수 있도록 유지합니다. 초안 모델에 할당된 슬롯은 대상 모델의 캐시 메모리 사용량에 추가됩니다. 옵션과 메트릭 추가로 값 형식의 레이아웃이 변경되므로 일치하는 LLiMa 헤더와 라이브러리로 소비자를 다시 빌드하세요.

채팅과 토큰 ID를 사용한 생성에는 캐시 ID를 지정할 수 있습니다. 점수 계산과 시간 측정은 이름 없는 컨텍스트를 사용하고 재사용 가능한 상태를 지웁니다. 이 컨텍스트에 할당할 수 있는 슬롯이 필요합니다.
채팅과 Whisper는 취소를 `FinishReason::Cancelled`로 반환합니다. 토큰 ID를 사용한 생성, 점수 계산, 시간 측정은 `RequestCancelledError`를 발생시킵니다. 채팅 출력과 성능 요약은 명시적으로 활성화합니다. 새 이미지와 인코딩된 이미지는 자리 표시자 순서대로 `GenerationOptions.images`에 전달합니다.

응답 스트림을 열기 전에 채팅의 미디어를 검증하고 전처리하려면 `auto prepared = model.prepare_chat(chat, images)`를 호출합니다. 채팅에 미디어가 포함되어 있으면 `images`를 생략합니다. 같은 모델에서 `model.generate(*prepared, options)`를 한 번만 호출하고 콜백은 `options`에 지정합니다.

마지막 콜백에서 중지를 요청해도 요청은 취소됩니다. 취소된 채팅 결과의 텍스트와 토큰 ID는 비어 있습니다. 이미 콜백에 전달한 텍스트는 그대로 유지됩니다. Whisper는 그때까지 생성한 전사 결과를 반환할 수 있습니다.

## 액션 모델 실행하기

Vision-Language-Action 패키지(`devkit/vla_config.json`이 있는 모델 디렉터리)는
`simaai::llima::ActionModel`로 실행합니다. 한 번의 요청은 컴파일된 순서의 카메라 이미지,
로봇 상태, 지시문을 받아 컴파일된 호라이즌 길이의 액션 청크를 반환합니다.

```cpp
#include <sima_lmm/ActionModel.hpp>

simaai::llima::ActionModel model(model_dir);
std::vector<cv::Mat> images = {base_rgb, wrist_rgb};  // uint8 RGB, compiled camera order
simaai::llima::ActionRequest request;
request.images = images;
request.state = state;                               // state keys concatenated
request.instruction = "pick up the cube";
auto result = model.run(request);                    // result.actions: [horizon, action_dim]
```

엔진은 상태를 정규화하고, 프롬프트를 구성해 토큰화하고, 이미지를 인코딩하고, 프리픽스 언어 모델을
한 번 실행합니다. 그런 다음 컴파일된 단계 수만큼 FP32 Euler 업데이트로 액션 헤드를 적분하고,
마지막으로 액션을 역정규화합니다. `model_coordinates = true`이면 `state`는 이미 정규화되어 있고,
`tokens`에 프롬프트 토큰 ID를 전달할 수 있으며, 액션은 정규화된 상태로 반환됩니다. `noise`는
플로 매칭 샘플 `[horizon, action_lanes]`를 고정하며, 비어 있으면 엔진이 생성합니다.

단계 수와 호라이즌은 모델을 컴파일할 때 정해집니다. 다른 LLiMa 또는 플랫폼 릴리스용으로 컴파일된
패키지는 로드할 때 거부됩니다. 이미지, 상태, 토큰 또는 노이즈가 컴파일된 모델과 맞지 않는 요청은
`std::invalid_argument`를 발생시키고, 유한하지 않은 속도나 액션은 `NonFiniteActionError`를
발생시키므로 그런 액션은 로봇에 전달되지 않습니다. VLA 패키지는 `ActionModel`로 로드하며,
`VisionLanguageModel`은 이를 거부합니다.

지시문을 소문자로 바꾸거나 문자, 숫자, 공백, 밑줄만 남기는 정리는 ASCII 지시문만 지원합니다. 다른
문자는 계약 필드 이름을 담은 `std::invalid_argument`를 발생시킵니다. 멀티모달 RoPE(Qwen-VL
백본)에서는 모든 카메라 이미지가 필요합니다.
컴파일된 지시문 길이보다 긴 프롬프트는 BOS 토큰을 유지한 채 계약이 지정한 쪽에서 잘립니다.
`truncation: "none"`으로 컴파일한 모델은 자르지 않고 `std::invalid_argument`로 거부합니다.

### 에피소드 기억이 있는 정책

일부 정책은 에피소드를 기억합니다. 에피소드의 첫 번째 결정 이후의 각 결정은 에피소드가 시작된 뒤
로봇이 실행한 내용도 읽습니다. 이 내용은 이벤트로 나뉘고 이전 요청의 카메라 프레임에 연결됩니다.
이러한 정책에서는 이전 요청 이후 실행한 각 단계의 액션을 순서대로 `[executed steps, action_dim]` 형태로
`ActionRequest::history`에 전달합니다. 단위는 로봇 단위입니다(`model_coordinates = true`이면 정규화된 값).

```cpp
std::vector<float> executed;                         // the steps executed since the last request
// ... append each executed action (action_dim values) ...
request.history = executed;
auto result = model.run(request);
```

`history`가 비어 있으면 엔진은 이전 응답의 모든 액션을 실행된 것으로 간주합니다. 이는 로봇이 다음 요청
전에 청크 전체를 실행한 경우에만 실제 기억과 같습니다. 몇 단계마다 다시 계획하거나 일찍 멈추는 등
더 적은 액션을 실행하는 루프는 실행한 액션을 전달해야 합니다.

새 에피소드의 첫 요청 전에 `clear_caches()`를 호출합니다. 각 요청은 이전 요청의 에피소드를 이어 갑니다.
누락되거나 반복되거나 순서가 바뀐 요청은 기억과 이후의 모든 응답을 바꿉니다. 실패하거나 취소된 요청은
기억을 바꾸지 않으므로 다시 보낼 수 있습니다. 기억이 없는 정책은 비어 있지 않은 `history`를
`std::invalid_argument`로 거부합니다.

### 미리 준비한 카메라 입력

카메라의 인코더 입력을 직접 준비하는 호출자(예: 가속기에서 준비하는 경우)는 프레임 대신
`ActionRequest::prepared`로 전달합니다. 카메라마다 `PreparedCamera` 하나로, BF16 인코더 입력을 담은
dma-buf 영역(`dmabuf_fd`, `offset`, `bytes`)을 지정합니다. `dmabuf_fd = -1`인 카메라는 `images`를
사용합니다. 어느 형식을 쓸지는 호출자가 카메라마다 정하며, 엔진은 한 형식에서 다른 형식으로 대체하지
않습니다.

엔진은 요청마다 다음을 확인합니다. 카메라마다 이미지와 준비된 입력 중 최대 하나, 필수 카메라에는 하나,
`bytes`가 `get_info().camera_inputs[k].bytes`와 같을 것, `offset`이 16바이트(MLA의 DMA 정렬)의
배수일 것. 준비된 값 자체는 읽지 않습니다. dma-buf를 MLA 런타임에 가져오고 카메라마다 최대 8개의
가져오기를 유지하므로, 이후 요청에서 다시 쓰는 버퍼는 한 번만 가져옵니다. 이 가져오기는 제거되거나
모델이 소멸될 때까지 dma-buf에 대한 참조를 유지합니다. 준비된 버퍼는 `run()`이 반환될 때까지 바꾸지
마십시오.

`camera_recipe(camera, height, width)`는 그 크기의 프레임에서 입력을 준비하는 방법을 설명합니다.
1~3개의 단계(샘플러, 원본 및 대상 사각형, 패딩, 리스케일 제수, 평균과 제수, 출력 형식, 패치 순서)이며,
그 결과는 엔진 자체의 카메라 변환과 바이트 단위로 같습니다.

`get_info().camera_inputs[k]`는 카메라 `k`가 받는 프레임 크기 `source_height` x `source_width`(0 x 0:
임의의 크기)도 알려 줍니다. `camera_recipe`는 그 크기에 대해, 임의의 크기를 받는 경우에는 인코더 입력
크기에 대해 항상 정의됩니다.

`SIMA_LLIMA_RUN_PROFILE=1`을 설정하면 엔진은 요청마다 고정된 키를 가진 `action-timing` 줄을 하나
로그에 남깁니다. 호스트 준비 시간, 비전·프리픽스·요청 유닛·스텝 각각의 월 시간, MLA 큐 시간,
MLA 활성(타일) 시간과 작업 수, 그리고 스텝의 호스트 시간, 후처리, 합계가 포함됩니다. 이 모드에서는
각 단계가 자신의 큐가 끝나기를 기다리므로, 이미지·프리픽스·첫 스텝을 하나의 큐로 실행하는 기본
경로보다 합계가 약간 커집니다.
