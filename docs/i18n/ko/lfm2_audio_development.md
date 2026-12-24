# LFM2.5 Audio 기여자 작업 절차

이 실험적 절차는 음성 입출력을 지원하는 `LiquidAI/LFM2.5-Audio-1.5B`를 컴파일하고 실행합니다. 전용 구성 요소 컴파일러, 네이티브 오디오 API와 선택적 브라우저 마이크/스피커 서버를 제공합니다. 일반 `llima-compile`, `llima run`, Neat GenAIServer 인터페이스에는 이 오디오 아키텍처가 등록되어 있지 않습니다.

## 모델과 정밀도

리비전 `95d7e5a0ca706151aa7b7989275a902007a04cbe`의 비양자화 체크포인트를 사용합니다. 필요한 파일은 루트의 `config.json`, `model.safetensors`, 토크나이저 JSON 파일, `chat_template.jinja`, `audio_detokenizer/{config.json,model.safetensors}`입니다. 분할 체크포인트, 사전 양자화된 오디오 체크포인트, GGUF와 선택적인 구형 Mimi 디코더는 이 절차에 포함되지 않습니다. 참조 구현은 [고정 커밋의 liquid-audio](https://github.com/Liquid4All/liquid-audio/tree/19e65845923a7f136442c95137884ec61eb386aa)입니다.

MLA 연산은 BF16 활성값과 INT8 양자화 가능 가중치(`A_BF16_W_INT8`)를 사용하며, KV 상태는 BF16입니다. CPU 임베딩 테이블은 체크포인트의 데이터형을 유지하고 CPU 신호 처리는 문서에 명시된 부동소수점 정밀도를 유지합니다. 저장된 모든 텐서가 INT8이거나 활성값이 IEEE FP16이라는 뜻은 아닙니다.

토크나이저 파일은 컴파일 매니페스트의 지문에 포함됩니다. 패키징은 변경된 토크나이저 또는 해당 지문이 없는 매니페스트를 거부하므로, 고정된 체크포인트에서 다시 빌드하세요. 런타임 환경 플래그는 프로세스당 한 번 초기화되므로 첫 모델을 로드하기 전에 설정하세요. 백엔드는 조회 테이블의 형태를 검증하고 프롬프트, 작업 설정 및 저장된 인터리빙 일정을 제공합니다.

## 15초 스트리밍 프로파일 컴파일

현재 LLiMa 브랜치에서 선택한 컴파일러 및 런타임 의존성을 사용합니다. 채널 순열을 지원하지 않는 구형 Model SDK 빌드는 현재 회전 위치 임베딩 그래프를 컴파일할 수 없습니다.

Python 3.12 Model Compiler 환경에서 실행합니다.

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm2_audio.py /path/to/snapshot \
  -o /path/to/audio-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm2_audio_runtime \
  /path/to/snapshot /path/to/audio-build
```

전체 계획은 **104개 유닛**으로, 백본 49개, 인코더 19개, 깊이 디코더 22개, 오디오 디토크나이저 14개입니다. 빌드는 SDK 그래프, MPK 아카이브와 `audio_compile_manifest.json`을 생성합니다. 패키징은 추출한 MLA ELF, 호스트 테이블, 토크나이저 자산과 `audio_runtime.json`을 포함하는 `runtime/`을 만듭니다.

패키징은 체크포인트 식별 정보, 소스 서명, 그래프 매개변수, 기록된 텐서 인터페이스, 네이티브 설정과 아카이브 해시를 검사합니다. 각 유닛에는 MLA 세그먼트 하나가 있어야 하며 A65 신경망 폴백은 허용되지 않습니다. 기록된 인터페이스가 바뀌거나 없으면 거부하므로, 패키징 또는 재개 전에 해당 유닛을 다시 빌드합니다. 컴파일만으로 수치 일치나 음질이 입증되지는 않습니다.

형상을 변경할 때는 새 출력 디렉터리를 사용합니다. `--resume`은 검증 후 일치하는 완료 아카이브를 재사용합니다. `--keep-fp32`는 부동소수점 SDK 중간 파일을 유지하며, 지정하지 않으면 컴파일 성공 후 삭제합니다. 진단에는 `--component encoder`, `--unit 'encoder_n188_layer*'`, `--list`, `--stage export|quantize|compile|all`을 사용할 수 있습니다. 부분 빌드는 완성 모델로 패키징할 수 없습니다.

기본값은 여전히 mel 프레임 256개(약 2.55초), 16토큰 프리필, 1,024토큰 언어 컨텍스트와 디코더 청크당 출력 프레임 12개입니다. 정확히 15초를 처리하려면 mel 프레임 1,501개가 필요합니다. 1프레임 디코더는 코드 프레임마다 PCM을 출력합니다. 기본 12프레임 디코더는 파형 디코딩 전에 최대 960ms의 음성을 버퍼링합니다.

짧은 클립도 인코더는 컴파일된 입력 버킷 전체를 실행합니다. 따라서 입력 버킷을 늘리면 짧은 클립의 인코딩 시간도 증가할 수 있습니다. 실제 음성이 길어지면 프롬프트 토큰과 프리필 작업이 증가하지만 깊이 디코더와 오디오 디토크나이저 형상은 바뀌지 않습니다. 양방향 입력 인코더를 독립 청크로 나누는 것은 동등한 연산이 아닙니다. 입력 길이와 언어 컨텍스트는 별도의 제한입니다.

최적화된 64토큰 프리필은 장치의 반올림 동작을 유지하기 위해 MLP 활성값을 32토큰 영역으로 평가합니다. 부분 그룹은 실제 토큰만큼만 KV/합성곱 상태를 진행시키며 마지막 실제 행에서 반환할 은닉 상태를 얻습니다. 컨텍스트 상한 근처에서 물리 그룹이 들어가지 않으면 런타임은 단일 토큰 호출을 사용합니다. 디코더 상태와 역 FFT 중첩 상태는 프레임 사이에서 유지됩니다.

## 런타임과 테스트 빌드

Palette SDK와 저장소의 빌드 절차를 사용합니다.

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
```

빌드는 [저장소 README](https://github.com/sima-neat/llima/blob/develop/README.md#build-llima)의 의존성 계약에 따라 Runner를 결정하고 고정합니다. 런타임 테스트도 동일한 Runner 빌드를 사용해야 합니다.

설치된 `<sima_lmm/AudioModel.hpp>` API는 프롬프트 준비, 인코딩, 생성과 PCM 디코딩을 담당합니다. `AudioModel::get_info()`로 컴파일된 입력 한도와 샘플레이트를 확인한 뒤, `AudioRequest`와 동기식 텍스트/PCM 콜백으로 `generate()`를 호출합니다. 입력 PCM은 16kHz 모노 float32이며 유한한 샘플값은 [-1, 1] 범위입니다. 출력은 24kHz 모노 float32입니다. 텍스트 콜백에는 누적 텍스트가 들어갑니다. PCM 범위는 각 콜백 동안만 유효합니다. 콜백이 false를 반환하면 생성이 끝납니다. 요청의 `std::stop_token`으로 다른 스레드나 콜백에서도 취소할 수 있습니다. 한 모델에 대한 동시 호출은 거부됩니다. 요청은 세션 상태와 샘플링 시드를 초기화하고 로드된 가중치는 유지합니다.

퍼사드는 `runtime/src/vlm/`에, 비공개 연산 백엔드는 `runtime/src/language/`에 있습니다. HTTP 서버는 설치된 오디오 API만 사용합니다. Neat GenAI 작업이나 표준 `llima run` 지원을 추가하지 않습니다. core는 네이티브 구현을, dev는 공개 헤더를 설치하며, extras는 테스트 실행 파일과 선택적 서버/웹 자산을 포함합니다.

예를 들어 빌드 트리에서 extras를 배치합니다.

```bash
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

후보 core/dev 패키지는 extras의 `sima_lmm_audio_model_test BUNDLE INPUT_16K_F32`로 공개 API를 테스트할 수도 있습니다. 실제 모델을 사용하는 이 검사는 자연스러운 EOS, PCM 재현성, 취소, 콜백 실패와 동일한 로드 모델에서의 복구를 확인합니다.

일치하는 후보 core 라이브러리와 결정된 Runner 의존성 패키지를 Modalix에 설치하거나 별도 배치합니다. 별도 배치할 때는 같은 접두 경로에 추출하고 core 라이브러리 옆의 Runner `neat/runtime/` 하위 디렉터리를 유지합니다. DevKit에서 컴파일러 Python을 실행하거나 컴파일러 의존성을 설치하지 마세요. 라이브러리를 `/path/to/candidate-lib`에 배치한 뒤 실행합니다.

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/lib/sima-lmm/tests/sima_lmm_lfm2_audio_smoke \
  /path/to/audio-build/runtime "Say hello." /tmp/reply.f32 128
```

출력은 24kHz의 원시 모노 float32 PCM입니다. 생성 한도 뒤에는 원시 모노 float32 16kHz 입력 파일(또는 `-`), 작업 `interleaved|asr|tts`, 반복 횟수를 선택적으로 지정할 수 있습니다. ASR은 텍스트만 쓰고 PCM은 출력하지 않습니다. TTS는 참조 구현의 영국 남성 음성을 사용합니다. 생성 한도는 오디오 초 수가 아니라 모델 스텝 수입니다.

교차 텍스트/음성 생성은 오디오 temperature 1.0/top-k 4를, TTS는 0.8/64를 사용합니다. 텍스트와 ASR은 탐욕적 디코딩을 사용합니다. 독립 요청마다 상태와 샘플링 시드 0을 초기화합니다. 시간축, 프레임별 깊이, 파형 디코더 상태는 별도로 유지합니다.

## 브라우저 마이크 및 스피커 서버

Modalix에서 선택적 서버를 시작합니다.

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_lfm2_audio_server \
  /path/to/audio-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/lfm2_audio 8096 127.0.0.1
```

마이크와 스피커가 연결된 노트북에서 다음 SSH 터널을 계속 실행합니다.

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

**http://localhost:8096**을 열고 마이크 접근을 허용한 뒤 질문을 녹음하여 전송합니다. 브라우저는 마이크 입력을 모노 16kHz로 리샘플링하고 응답을 24kHz로 재생합니다. 헤드셋이나 노트북 내장 장치를 사용할 수 있으며 Modalix에 USB 오디오는 필요하지 않습니다. 브라우저 마이크 접근에는 [보안 컨텍스트](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)가 필요하며 localhost는 이를 제공합니다. DevKit LAN 주소의 일반 HTTP는 이 조건을 충족하지 않습니다.

페이지는 `/api/health`에서 녹음 한도를 가져오므로 15초 프로파일은 기본 2.5초 한도를 유지하지 않고 15초를 허용합니다. 가중치는 로드된 상태로 유지하고 대화 상태는 요청마다 초기화합니다. 한 번에 하나의 요청만 실행합니다. **응답 중지**는 생성과 재생을 취소합니다. 인증이나 TLS가 없는 단일 사용자용 실험적 서버입니다.

HTTP 엔드포인트:

- `GET /api/health`: 모델 식별 정보, 입력 한도, 샘플레이트와 사용 중 상태.
- `POST /api/speech?id=ID`: `Content-Type: application/octet-stream` 형식의 리틀엔디언 float32 모노 16kHz 원시 PCM. 선택적 `task=asr`은 받아쓰기를 수행합니다.
- `POST /api/text?id=ID`: JSON `text`, 선택적 `task`(`interleaved` 또는 `tts`), `max_steps`(1–512, 기본값 320).
- `POST /api/stop?id=ID`: 일치하는 요청을 취소합니다.

생성은 줄바꿈으로 구분된 JSON `start`, 누적 `text`, `audio`(base64 PCM16, 24kHz 모노), `done` 이벤트를 스트리밍합니다. `done.stop_reason`은 `eos`, `max_steps`, `cancelled`, `callback_stopped`를 구분합니다. `max_steps` 도달은 미완성 응답으로 표시됩니다. 동시 요청에는 409를 반환하며 유효하지 않거나 너무 큰 오디오는 자르지 않고 거부합니다.

## 후보 검증

컴파일러 검사에는 준비된 모델 캐시의 고정 체크포인트가 필요합니다.

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm2_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

Modalix에서 패키징된 샘플링/프런트엔드/파형 회귀 검사와 서버 프로토콜 검사를 후보 라이브러리에 대해 실행합니다.

```bash
ctest --test-dir /tmp/lfm-audio-extras/lib/sima-lmm/tests \
  -L devkit -R '^runtime.audio_generation$' --output-on-failure
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/audio-check --max-silence-seconds 2
```

검증기는 잘못된 입력, 경합, 취소, 연결 종료 정리, 재현성, 자연스러운 EOS, 생성 한도 상태와 선택적 저음량 구간을 검사합니다. 무음은 10ms 창에서 -50dBFS 미만으로 측정합니다. 특정 픽스처의 무음 상한은 단어 단위 음성/텍스트 정렬을 입증하지 않습니다.

프리필 헬퍼는 결정적인 접두 및 이어지는 상태를 비교합니다.

```bash
sima_lmm_lfm2_audio_prefill_test BUNDLE /tmp/hidden.f32
```

`metrics_json`과 서버 `done`은 첫 표시 텍스트, 첫 오디오 코드, 첫 PCM, 완료, 프런트엔드/인코더, 프리필, 깊이 디코더, 파형 디코더와 CPU 역 FFT/중첩 시간을 보고합니다. 녹음, 입력 파일 읽기, 업로드/네트워크와 재생은 서버 요청 시간에서 제외합니다. 첫 PCM은 저음량 청크를 포함하므로 처음 들리는 단어를 뜻하지 않습니다. 첫 요청에는 지연 로딩이 포함됩니다. smoke 실행기는 파형 디코딩 전에 모든 오디오 코드를 버퍼링하므로 스트리밍 첫 PCM 지연은 HTTP 서버에서 측정합니다.

## 음성 수정과 현재 제한

이전의 탐욕적 교차 음성 정책에서는 텍스트가 올바르게 보여도 긴 저음량 꼬리, 누락된 발화 문장과 오디오 끝 토큰 미생성이 재현되었습니다. 캡처한 코드를 FP32 참조 파형 디코더로 디코딩해도 무음이 재현되었습니다. 고정 참조 샘플링 설정으로 선택한 짧은 입력과 15초 입력 픽스처가 수정되었습니다. 자연스러운 종료와 무음 검사는 이제 검증에 포함되며, 무음을 자르거나 생성 한도를 높이는 것이 수정 방법은 아닙니다.

최적화된 15초 프로파일의 이전 SDK 3.0.0 워밍 측정은 1.58초 질문에서 첫 텍스트 약 101ms/첫 PCM 약 366ms, 전체 15초 입력에서 약 268/534ms였습니다. 이 선택된 측정은 녹음, 네트워크와 재생을 제외하며 최신 develop 런타임 이전 작업보다 앞선 결과입니다. p99 결과나 첫 가청 단어 시간, 실시간 보장이 아닙니다.

첫 오디오 200ms 미만 목표, 80ms 생성 기한, 폭넓은 음질, 단어의 완전 일치와 장시간 세션/리소스 동작은 아직 검증하지 않았습니다. 30초 개발 프로파일에는 전체 길이 ASR과 수치 동작 문제가 남아 있어 검증된 고객 설정이 아닙니다. 현재 빌드/장치 증거는 SDK 3.0.0을 사용하지만 브랜치는 3.0.1을 요구하므로 동일 릴리스 검증은 미완료입니다. 기존 텍스트/VLM 인터페이스와 아티팩트 형식은 유지하며 오디오 번들은 실험적입니다.

DevKit CI는 전체 모델에서 ASR, TTS 및 음성 간 변환을 실행합니다. 고정된 픽스처는 CTest 전에 준비되며, 픽스처가 없거나 손상되면 작업이 실패합니다. 준비 방법, 출처 및 필수 `runtime.lfm_audio.lfm25` 검사는 [테스트 가이드](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression)를 참조하세요.
