# LFM3 Audio 기여자 작업 절차

이 실험적 절차는 `LiquidAI/LFM3-Audio-2B`를 Modalix용으로 컴파일하고 `<sima_lmm/AudioModel.hpp>`를 통해 음성 입력, 받아쓰기, 텍스트 음성 변환과 교차 텍스트/음성을 실행합니다. 표준 `llima-compile`, `llima run`, Neat GenAIServer에는 이 오디오 아키텍처가 등록되어 있지 않습니다.

## 체크포인트와 아키텍처

리비전 `58b8831d765fdb2e68e67595b0ff638616c7f8ce`의 부동소수점 safetensors 체크포인트를 사용합니다. 필수 컴파일러 입력은 `config.json`, `generation_config.json`, `model.safetensors`, 토크나이저 JSON 파일과 `audio_tokenizer/{config.json,model.safetensors}`입니다. 수치 참조 테스트에는 고정 체크포인트의 사용자 정의 Python 파일도 필요합니다. 컴파일러 로딩은 해당 파일을 실행하지 않고 설정과 텐서 헤더를 검사합니다. 참조 테스트는 검토하고 고정한 소스를 의도적으로 실행합니다.

LFM2.5 Audio와 비교하면 24층 언어 백본에는 헤드별 스칼라 sigmoid 게이트, sandwich 정규화, 커널 크기 7의 합성곱과 서로 다른 전역/지역 회전 폭이 추가됩니다. 입력 인코더는 인과적 32토큰 창의 LFM2 블록을 사용합니다. 깊이 디코더는 양방향 마스크 패스 3번으로 코드북 12개를 예측하며 패스마다 슬롯 4개를 확정합니다. LiquidCodec은 유한 스칼라 양자화와 LFM3 디코더를 사용합니다. 이를 위해 새로운 그래프와 런타임 처리가 필요합니다.

연산 가중치는 INT8, 활성값/KV는 BF16(`A_BF16_W_INT8`)을 사용합니다. 호스트 임베딩 테이블은 체크포인트 데이터형을 유지합니다. CPU 신호 처리는 log-mel 추출과 역 FFT/중첩 합산을 수행합니다. BF16은 IEEE FP16이 아닙니다.

네이티브 인코더 프로파일에는 `--audio-frames >= 9`가 필요합니다. 패키징은 토크나이저 지문을 확인하고, 런타임은 `[2016, 4]` 형태의 `fsq_codes`를 포함한 조회 테이블의 형태를 검사합니다. 백엔드는 모델 메타데이터, 프롬프트, 작업 설정 및 생성 규칙을 제공합니다. 전체 모델 테스트는 입력 길이와 함께 첫 번째 표시 텍스트 및 첫 PCM까지의 시간을 출력하며, 타이머는 인코딩 전에 `AudioModel::generate`에서 시작됩니다. 런타임 변경 후에는 장치에서 새로운 시간 측정과 음성 검증을 수행해야 합니다.

## 15초 모델 컴파일 및 준비

현재 LLiMa 브랜치에서 선택한 컴파일러 및 런타임 의존성을 사용합니다. 채널 순열을 지원하지 않는 구형 Model SDK 빌드는 현재 회전 위치 임베딩 그래프를 컴파일할 수 없습니다.

Model Compiler 환경에서 저장소 루트부터 실행합니다.

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm3_audio.py /path/to/snapshot \
  -o /path/to/lfm3-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm3_audio_runtime \
  /path/to/snapshot /path/to/lfm3-build
```

이 값은 1,024토큰 언어 컨텍스트를 사용하는 LFM3 기본값입니다. 계획은 **120개 유닛**으로, 백본 76개, 인코더 27개, 깊이 디코더 2개와 오디오 디토크나이저 15개입니다. 빌드는 SDK 그래프, MPK 아카이브와 `audio_compile_manifest.json`을 생성합니다. 패키징은 MLA ELF 파일 120개, 호스트 테이블, 토크나이저 자산, 오디오 프로세서의 BOS 접두 ChatML 템플릿과 `audio_runtime.json`을 포함한 `runtime/`을 만듭니다. 루트 텍스트 템플릿은 format-version-1 오디오 프롬프트가 아닙니다.

패키징은 체크포인트 해시, 그래프 서명과 매개변수, 네이티브 설정, 컴파일된 인터페이스와 아카이브 해시를 검증합니다. 각 아카이브에는 A65 신경망 폴백 없이 MLA 세그먼트 하나가 있어야 합니다. 네이티브 프런트엔드, 회전, 깊이 스케줄과 샘플링 계약은 지원하지 않는 변형을 거부합니다. 컴파일만으로 수치 일치나 음질이 입증되지는 않습니다.

`--list`, `--component encoder`, `--unit 'backbone_n1_layer*'`로 유닛을 확인하거나 선택합니다. 부분 빌드는 완성 모델로 패키징할 수 없습니다. `--resume`은 일치하는 완료 유닛을 재사용합니다. 입력, 옵션이나 버전이 바뀌면 새 빌드 디렉터리가 필요하며 그래프 소스 변경은 재컴파일이 필요합니다.

16kHz에서 이 프로파일은 최대 240,400샘플(15.025초)을 받습니다. 브라우저는 녹음 한도를 15초로 내림합니다. 짧은 클립도 인코더는 컴파일된 버킷 전체를 실행합니다. 실제 음성이 길어지면 언어 프리필 작업이 늘어나지만 깊이 디코더와 파형 디코더 형상은 바뀌지 않습니다.

## 서버 빌드 및 시작

Palette SDK와 저장소에 고정된 Runner 의존성을 사용합니다.

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

Modalix에서 일치하는 후보 core와 Runner 라이브러리를 설치하거나 별도 배치합니다. core 라이브러리 옆에 Runner의 `neat/runtime/` 구조를 유지합니다. 컴파일러 Python과 체크포인트 사용자 정의 코드는 장치 의존성이 아닙니다.

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_audio_server \
  /path/to/lfm3-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/audio 8096 127.0.0.1
```

이전 `sima_lmm_lfm2_audio_server` 이름과 웹 자산 위치도 계속 사용할 수 있습니다. 페이지는 health에서 모델 이름과 녹음 한도를 가져옵니다. 노트북에서 이 터널을 유지하고 **http://localhost:8096**을 엽니다.

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

브라우저 마이크 접근을 허용하고 노트북의 마이크와 스피커 또는 헤드셋을 사용합니다. Modalix에는 USB 오디오 장치가 필요하지 않습니다. localhost는 마이크 캡처에 필요한 보안 브라우저 컨텍스트를 제공합니다. 서버는 한 번에 한 요청을 지원하며 인증이나 TLS는 없습니다.

HTTP 계약, 취소와 설치된 C++ API는 [LFM2.5 Audio 절차](lfm2_audio_development.md)와 공유합니다. LFM3 텍스트는 탐욕적으로 생성하며 오디오는 고정 생성 설정인 temperature 1.0, top-k 128, 이전 4,096프레임에 대한 반복 페널티 1.1을 사용합니다. 각 요청은 상태와 샘플링 시드를 초기화하고 로드된 가중치를 유지합니다.

녹음된 요청이 도착한 뒤 입력을 인코딩합니다. 출력 PCM은 코덱 프레임이 디코딩될 때마다 스트리밍합니다. 첫 콜백은 60ms, 이후 프레임은 80ms이며 종료 시 남은 20ms를 출력합니다. 이 값은 재생 길이이며 보장된 계산 시간이 아닙니다. 점진적 마이크 프리필과 전이중 대화는 이 API의 범위 밖입니다.

## 검증

준비된 모델 캐시의 고정 체크포인트를 사용합니다.

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm3_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

그래프 검사는 백본 합성곱, 게이트 어텐션/회전 경로, 융합된 깊이 디코더, 서브샘플링과 코덱 투영을 고정 참조와 비교합니다. 프롬프트 검사는 오디오 프로세서의 템플릿을 확인합니다.

Modalix에서 후보 패키지와 실행 중인 서버를 테스트합니다.

```bash
sima_lmm_audio_model_test /path/to/lfm3-build/runtime /path/to/question-16k.f32
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/lfm3-check --max-silence-seconds 2
```

비공개 `sima_lmm_lfm2_audio_prefill_test BUNDLE OUTPUT_F32 --long-window`는 LFM3에서도 작동합니다. 256토큰 지역 어텐션 경계를 지나 1,024토큰 컨텍스트 끝까지 접두/이어지는 상태를 기록합니다. `--serial`을 추가하면 토큰 하나씩 평가하며 `--check-serial`은 그룹 및 순차 은닉 상태가 정확히 같아야 합니다.

LFM3 백본 프리필은 LFM2.5와 같은 보호 처리를 사용하여 전체 64토큰 투영을 유지하고 MLP 활성값은 32토큰 영역에서 평가합니다. 분할하지 않은 64토큰 MLA 순전파 경로는 양자화된 SDK 참조 및 순차 실행과 달랐습니다. 합성곱, 게이트 어텐션 후단과 최종 FFN 구성 요소 검사는 이 차이를 재현하고 변환을 검증합니다. 인코더, 깊이 디코더와 코덱 그래프 정책은 기존 동작을 유지합니다.

독립 행이 하나인 백본 RMS 정규화는 동일한 두 행을 평가한 뒤 첫 행을 반환합니다. 다중 헤드 query/key 정규화는 기존 형상을 유지합니다. 단일 행 MLA 정규화는 긴 접두에서 분리한 입력에 대해 양자화 SDK와 다르게 반올림했습니다. 두 행 형태는 SDK 수학, 가중치, epsilon과 공개 형상을 유지하면서 일관된 배치 커널을 선택합니다.

첫 표시 텍스트, 첫 오디오 코드, 첫 PCM과 완료를 별도로 측정합니다. 서버 시간은 녹음, 업로드, 네트워크와 재생을 제외합니다. 첫 PCM은 저음량일 수 있으므로 실제 음성에서 가청 시작, 문장 포함 여부, 자연스러운 EOS, 긴 저음량 구간과 지속 출력 속도도 검사합니다. 구성 요소 시간과 합성 비교만으로 실시간 성능이 입증되지는 않습니다.

DevKit CI는 컴파일된 120개 ELF 전체에서 필수 `runtime.lfm_audio.lfm3` 검사를 실행합니다. 설치된 공개 API로 ASR, TTS, 음성 간 변환, 자연스러운 EOS 및 복구를 검사합니다. 고정된 픽스처와 준비 방법은 [테스트 가이드](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression)를 참조하세요.
