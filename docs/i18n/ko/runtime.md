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

CLI 모드에서는 기본적으로 채팅 기록이 활성화됩니다. 각 프롬프트와 응답은 사용자가 `clear history`를 사용하여 기록을 지울 때까지 다음 대화의 맥락으로 유지됩니다. 프롬프트와 함께 제출한 이미지도 기록의 일부로 유지됩니다. `clear history`는 제출된 프롬프트, 응답 및 모든 이미지를 삭제합니다. 설정된 시스템 프롬프트는 `clear system`으로 삭제하거나 `set system`으로 교체할 때까지 활성 상태로 유지됩니다.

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

## 대화형 명령어

CLI 모드에서 `llima run`을 실행하면 프롬프트에서 다음 명령어를 사용하십시오.

| 명령 | 설명 |
|----|----|
| `add image <file>` | 현재 프롬프트 컨텍스트에 이미지를 추가합니다. |
| `set system <prompt>` | 시스템 프롬프트를 설정합니다. |
| `clear system` | 시스템 프롬프트, 채팅 기록, 이미지를 모두 삭제합니다. |
| `clear history` | 시스템 프롬프트는 유지하면서 제출된 프롬프트, 응답 및 모든 이미지를 삭제합니다. |
| `print history` | 채팅 기록을 인쇄합니다. |
| `set audio <file>` | 음성 파일을 텍스트로 변환할 파일로 설정합니다. |
| `set language <lang>` | 음성 인식에 사용되는 언어 설정을 지정합니다. |
| `set lora <name>` | `npy_files` 폴더에서 LoRA 가중치를 사용하세요. |
| `unset lora` | LoRA 모델을 기본 모델로 되돌립니다. |
| `enable-thinking` | 사고 모드를 활성화하고 채팅 기록을 삭제합니다. |
| `disable-thinking` | 사고 모드를 비활성화하고 채팅 기록을 삭제합니다. |
| `quit` | 그만두세요. |
| `help` | 사용 가능한 명령어를 출력합니다. |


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

마지막 콜백에서 중지를 요청해도 요청은 취소됩니다. 취소된 채팅 결과의 텍스트와 토큰 ID는 비어 있습니다. 이미 콜백에 전달한 텍스트는 그대로 유지됩니다. Whisper는 그때까지 생성한 전사 결과를 반환할 수 있습니다.

## ZONOS3-Mini 음성 합성

배포한 ZONOS 모델 디렉터리(`devkit/zonos_parts.json` 및 `elf_files/` 포함)를 지정하여 Modalix devkit에서 음성 서버를 시작합니다.

```bash
llima run /path/to/zonos --mode web
```

한 프로세스에서 음성과 채팅을 함께 제공하려면 `llima run /path/to/chat --mode web --tts-model-path /path/to/zonos`를 사용합니다. 두 번째 셸에서 요청을 보냅니다. 원격 클라이언트를 사용한다면 `localhost`를 devkit 호스트 이름으로 바꿉니다.

```bash
curl --fail-with-body http://localhost:9998/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Good morning. Shall I open the blinds?","voice":"Liesel","response_format":"wav","seed":42,"zonos":{"speaking_rate":14,"loudness":-20,"fmax":16000}}' \
  -o morning.wav
```

요청마다 `devkit/voices.json`의 프리셋 음성을 선택합니다. 선택적 `zonos` 객체는 `speaking_rate`(초당 UTF-8 바이트 수), `loudness`(LUFS), `fmax`(Hz)를 받습니다. 생략한 제어값에는 모델의 미지정 값 버킷을 사용합니다. 선택적 필드 `language`와 `seed`의 기본값은 각각 `en_us`와 `0`입니다. 이 필드들과 `zonos`는 LLiMa 확장입니다. 기본 응답은 완전한 44.1 kHz 모노 PCM16 WAV 파일입니다. 즉시 재생하려면 `"response_format":"pcm"`을 선택합니다. 서버는 헤더 없는 24 kHz 모노 부호 있는 리틀 엔디언 PCM16을 HTTP 청크로 스트리밍합니다. `POST /stop`은 진행 중인 합성을 중단합니다. 잘못된 요청에는 HTTP 400을 반환합니다. 음성이 모델 컨텍스트를 초과하면 WAV 요청에는 HTTP 400을 반환하고, 이미 시작한 PCM 스트림은 일찍 닫습니다. 긴 텍스트는 여러 개의 짧은 요청으로 나눕니다. 음성 모델이 없는 서버는 음성 요청에 HTTP 503을 반환합니다.

C++ 애플리케이션은 여러 요청에 걸쳐 `ZonosModel`을 유지하고 합성 콜백에서 기본 44.1 kHz 청크를 받을 수 있습니다. 기본적으로 각 콜백이 끝난 후 디코딩을 계속합니다. 파형 복원과 디코딩을 겹쳐 실행하려면 `synthesize_with_mode(ZonosWaveformMode::Pipelined, ...)`를 사용합니다. 콜백은 여전히 호출 스레드에서 순서대로 실행됩니다. 첫 요청은 프로그램이 처음 필요해질 때마다 해당 프로그램을 로드합니다. 각 발화는 음성, 어텐션, 코덱 상태를 초기화한 후 시작합니다.

`backbone_abi=2`인 패키지에서는 CPU가 각 라우터의 점수를 읽고 유효한 행마다 전문가 2개를 선택합니다. N128 프리필은 블록 내에서 선택된 각 전문가를 블록 전체에 대해 한 번씩 실행합니다. N1 디코딩은 선택된 두 전문가를 작은 슬롯에 바인딩합니다. 전문가 출력, Full AttnRes 뱅크, GDN 상태, 어텐션 KV 캐시는 디바이스 메모리에 유지됩니다. 런타임은 가중 결합, 그다음 믹서, 다음 라우터를 큐에 넣고 라우터의 점수를 읽을 때 큐를 플러시합니다. 프리필의 마지막 라우터와 오디오 헤드는 마지막 유효 행만 사용합니다. 오디오 헤드는 샘플링할 때 큐를 플러시합니다. 보코더는 첫 청크부터 완전한 코덱 프레임 4개가 모일 때까지 기다립니다. 발화가 끝날 때 4개 미만으로 남은 프레임은 패딩하고, PCM을 생성하기 전에 패딩에 해당하는 스펙트럼을 버립니다. 새 패키지는 통합 N4 ELF 하나를 사용합니다. 이전 패키지는 분리된 N4 디코더 단계를 사용합니다.

이전 WP8 패키지는 호스트 측 전문가 가중치 적용과 기존의 작은 KV 업데이트를 사용합니다. Runner는 `SIMA_LLIMA_RUN_DISABLE_QUEUE=1`을 통한 즉시 실행을 지원합니다.

devkit에서 큐 모드를 비교하려면 `SIMA_TEST_ZONOS_MODEL`을 배포된 모델 디렉터리로 설정하고, 해당 버전의 런타임과 CLI가 설치된 상태에서 `python -m pytest -s tests/runtime/test_zonos_queue.py`를 실행합니다. 테스트는 두 큐 모드의 모든 출력 샘플을 비교하고, 각 모드에서 동일한 모델 객체에 보낸 첫 번째와 두 번째 요청에 대해 첫 오디오가 도착할 때까지의 시간을 보고합니다.
