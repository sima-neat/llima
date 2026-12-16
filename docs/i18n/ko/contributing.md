# LLiMa에 기여하기

LLiMa는 호스트에서 실행되는 GenAI 컴파일러와 Modalix용 C++ 런타임으로 구성됩니다.
런타임 패키지는 CLI, HTTP 및 ZMQ 진입점을 제공하며, Python은 CLI 동작을 제어합니다.
컴파일러와 런타임의 환경 및 종속성을 분리하세요.

## 코딩 에이전트 기술

LLiMa 체크아웃에서 기여자 스킬을 사용합니다. `AGENTS.md`는 각 작업에 맞는 `agents/skills/`의 스킬을 안내합니다. Codex는 `.agents/skills/`의 링크를 사용하고 Claude Code는 `.claude/skills/`의 링크를 사용합니다.

저장소 지침을 찾을 때는 `llima-contribute`를, 아키텍처나 체크포인트를 다룰 때는 `llima-add-model-support`를 사용합니다. 지원되는 체크포인트를 컴파일하고 실행할 때는 `sima-llima-compile-run` 플레이북을 사용합니다.

기존에 `sima-contribute-to-llima` 또는 `sima-add-llima-model-support`를 설치했다면,
플레이북을 업데이트하기 전에 설치한 기존 ID마다 `sima-cli playbooks remove <id>`를 실행합니다.

## 저장소 지도

| 면적 | 경로 | 책임 |
| --- | --- | --- |
| 구성 | `sima_lmm/config/` | LLM, VLM 및 ASR 구성 계약 |
| 섭취 | `sima_lmm/hf/`, `sima_lmm/gguf/` | Hugging Face 및 GGUF 로드 및 변환 |
| 컴파일 | `sima_lmm/model/`, `sima_lmm/preproc/` | 모델 구성 요소, 양자화, 그래프, 전처리 |
| 호스트 도구 | `sima_lmm/host/` | 컴파일하고, 배포하고, LoRA를 적용하고, 벤치마크 진입 지점을 설정합니다. |
| 평가 | `sima_lmm/mole/` | MoLE 워크플로우 |
| 런타임 CLI | `runtime/devkit/` | Python CLI를 사용한 오케스트레이션 및 모델 관리 |
| C++ 런타임 | `runtime/src/`, `runtime/include/sima_lmm/`, `runtime/devkit/Binding.cpp` | 모델, 토크나이저, MLA, CLI/HTTP/ZMQ 구현, 그리고 내부 CLI 바인딩 |
| 테스트 | `tests/` | 컴파일러 및 Modalix 런타임 테스트 |
| 포장 | `CMakeLists.txt`, `cmake/`, `build*.sh`, `tools/install_*.sh` | 데비안, 휠, 그리고 아티팩트 패키징 |
| 지속적 통합/캐시 | `.github/workflows/`, `tools/ci/`, `tools/hf-safetensors/` | 빌드, 테스트, 모델 캐시 생성 |
| 문서/기술 | `README.md`, `docs/`, `agents/skills/`, `skills/` | 사용자, 기여자, 그리고 플레이북 안내 |

컴파일러 전용 종속성은 `runtime/` 또는 Modalix 런타임 패키지에 포함되어서는 안 됩니다.

## 런타임 아키텍처

`model`은 로드된 `VisionLanguageModel`이고 사용 가능한 캐시 슬롯이 있다고 가정합니다. 이 요청은 새 토큰을 최대 16개 생성하고 `geography` 컨텍스트를 선택합니다.

```cpp
auto chat = model.create_chat();
chat.add_query("Where is Paris?");
auto result = model.generate(chat, {
    .max_new_tokens = 16,
    .cache_id = "geography",
});
```

1. **`Chat`과 `VisionLanguageModel`이 요청을 시작합니다.** `Chat`은 대화 내용을 보관합니다. `generate()`에서 `ModelLock`은 대상 모델과 연결된 드래프트 모델을 유지하고 이 호출이 진행되는 동안 다른 요청이 해당 모델을 사용하지 못하게 합니다.
2. **`VlmHelper`와 `Tokenizer`가 프롬프트를 준비합니다.** 헬퍼가 모델의 채팅 템플릿을 적용하고 토크나이저가 서식이 적용된 텍스트를 토큰 ID로 변환합니다. 파사드는 캐시 슬롯을 할당하기 전에 준비된 프롬프트를 검증합니다.
3. **`RequestScope`가 `SequenceCache`를 선택합니다.** 호출은 `geography` 슬롯을 활성화합니다. 같은 ID를 사용하고 프롬프트의 앞부분이 일치하는 후속 요청은 저장된 계산 결과를 재사용할 수 있습니다. 다른 ID는 별도의 저장 상태를 선택합니다.
4. **`LanguageModel`이 토큰을 생성합니다.** 프리필에서는 상태를 재사용할 수 없는 프롬프트 토큰을 처리합니다. 디코딩에서는 답변을 생성합니다. 드래프트 모델이 연결된 경우 모델에 맞는 추측 디코딩 방식을 선택합니다.
5. **`LayerExecutor`와 `MlaModelWithBuffer`가 컴파일된 프로그램을 실행합니다.** 실행기가 각 단계에 입력과 출력을 연결합니다. `MlaModelWithBuffer`는 Runner MLA 백엔드를 통해 프로그램을 큐에 넣고, 백엔드가 이를 Modalix 가속기에서 실행합니다.
6. **`TextStreamer`가 콜백을 호출하고 `ChatResult`가 최종 답변을 담습니다.** 텍스트 콜백을 지정하면 호출자가 생성 중에 텍스트 조각을 받을 수 있습니다. 요청은 `generate()`가 디코딩된 텍스트, 토큰 ID, 지표, 종료 이유를 반환하기 전에 콜백 처리를 완료합니다.

| 소유자 | 보관하는 데이터 | 수명 |
| --- | --- | --- |
| `LanguageAssets` | 임베딩과 위치 테이블 등 로드된 모델 데이터 | 호환되는 로드된 모델 간에 공유 |
| `SequenceCache` | 저장된 프롬프트 토큰, 어텐션 KV 데이터, 순환 상태 | 할당된 캐시 슬롯마다 하나 |
| `LanguageWorkspace` | 작업 버퍼와 컴파일된 프로그램 바인딩 | 한 모델에서 여러 요청에 걸쳐 재사용 |
| `RequestScope` | 활성 요청 상태, 취소 확인, 콜백 완료 | 호출 한 번 |

입력 토큰이 잘못되면 프롬프트 준비부터, ID를 전환할 때 문제가 생기면 캐시 선택부터, 컴파일된 프로그램이 실패하면 레이어 실행부터 확인합니다.

## 개발 환경

### 런타임 및 패키징

Palette SDK에서 모든 런타임 패키지와 패키지에 포함되는 테스트를 빌드합니다.

```bash
./build.sh --all --clean
```

일반 빌드에서는 필요한 설정을 처리하며, 여기에는 하위 모듈이 포함됩니다. 표준 워크플로에서는 별도의 종속성 부트스트랩 단계를 실행하지 마십시오.

유용한 세분화된 빌드:

```bash
./build.sh --clean --core
./build.sh --clean --core --dev
./build.sh --clean --cli
./build.sh --no-dist
```

`v1.0.0_B3120`과 같은 빌드별 태그는 Git 태그와 아티팩트 식별자를 그대로 유지합니다. Debian 및 Python 패키지 버전은 `1.0.0+b3120`이며, CMake에는 숫자로 된 릴리스 버전 `1.0.0`을 전달합니다. `v1.0.0`과 같은 일반 릴리스 태그는 버전 `1.0.0`을 유지합니다.

결과는 `build-deb/`에서 생성되고 `dist/`에 저장됩니다. MLA 실행과 실제 `llima run` 검증을 위해서는 Modalix가 필요합니다.

### 컴파일러 개발

Model Compiler에서 설치한 Python 3.12 환경을 사용하세요. 다음 순서대로 검색합니다.

1. `/sdk-extensions/model-compiler`
2. `/sdk-add-on/model-compiler`
3. `$HOME/sdk-extensions/model-compiler`

```bash
source <model-compiler-venv>/bin/activate
python -m pip install -e '.[sdk_ext,tests]'
llima-compile --help
```

설치된 컴파일러 패키지를 가리는 또 다른 환경을 만들지 마십시오. 다음을 사용하여 게시 프로필을 생성하십시오.

```bash
./build_compiler_wheel.sh
./build_mole_package.sh
```

그들은 `build/`에서 휠 도구를 사용하고, `dist/compiler/` 및 `dist/mole/`에서 결과물을 생성합니다.

### Whisper 및 ASR 개발

공개된 `llima-compile` 워크플로는 LLM 및 VLM을 포함합니다. 기존 Whisper 컴파일은 대신 기여자 유틸리티인 `scripts/gen_models--openai--whisper.py`를 사용합니다.

```bash
python scripts/gen_models--openai--whisper.py \
  --model_path /path/to/openai/whisper-small \
  --output /path/to/whisper-output \
  --part all
```

명시적인 모델 경로를 사용하여 Model Compiler 환경에서 실행합니다.

`--part`는 `all`, `encoder`, `language_detect`, `init`, `single_pre`, `single_post` 및 `single_cache`를 허용합니다. 로그 프로브가 활성화된 디코더 출력을 컴파일하려면 `--enable_log_probe`를 추가합니다. 완전한 로그 프로브 빌드를 위해서는 `--part all --enable_log_probe`를 사용합니다.

Whisper 모델 리포지토리에는 인코더 계층마다 하나의 ELF가 포함됩니다. 런타임은 인코더 ELF가 하나로 통합된 기존 리포지토리를 지원하지 않습니다. 계층화된 모델을 다운로드하거나 현재 LLiMa 버전으로 체크포인트를 다시 컴파일하십시오.

컴파일러 변경 사항은 일반적으로 `sima_lmm/config/whisper_config.py`, `sima_lmm/model/whisper_*.py` 및 스크립트에 영향을 미치고, 런타임 변경 사항은 `runtime/src/whisper/`에 영향을 미칩니다. `tests/README.md`에 설명된 패키지된 C++ ASR 런타임 테스트와 Modalix의 대표 오디오를 사용하여 유효성을 검사합니다. 이것은 일반적인 ASR 아키텍처 프레임워크가 아닌 Whisper에 특정한 경로입니다.

### 네이티브 그래프 컴포넌트

`sima_lmm/model/model_graph.py`의 `ModelGraph`를 사용합니다. 컴포넌트의 소스 가중치, 정밀도, 출력 경로를 한 번 설정합니다. 그래프 노드 구성은 클래스 안에 두고, 독립적인 배열 레이아웃 및 이름 지정 유틸리티는 모듈 함수로 유지합니다. 모델 컴포넌트는 그래프 메서드를 사용하므로 구현에서는 토폴로지에 집중할 수 있습니다:

```python
from sima_lmm.model.model_graph import ModelGraph

def generate_graph(self, layer_cfg, quantizable):
    graph = ModelGraph(self, {"hidden": (1, 1, self.num_tokens, self.cfg.d_model)}, quantizable)
    hidden = graph.layer_norm("model.norm", graph.inputs["hidden"])
    output = graph.mlp("model.mlp", hidden, "gelu", residual=graph.inputs["hidden"])
    graph.save([output])
```

독립적인 컴포넌트의 입력, 최상위 토폴로지, `graph.save()`를 `generate_graph()` 안에서 정의합니다. Whisper의 통합 디코더 그래프에 사용되는 pre/cache/post 부분처럼 공유하는 그래프 구성에는 `_build_nodes(graph, inputs)`를 유지합니다.

로그 범위는 `BaseModel.gen_files()`에서 설정하므로 그래프 구성에는 별도의 로그 인수가 필요하지 않습니다.

형상에서 추론하는 입력 유형은 `quantizable=True`일 때 FP32(나중에 양자화할 부동소수점 그래프), `False`일 때 BF16(소스 가중치 정밀도를 사용하는 직접 그래프)입니다. 캐시 같은 정수 입력에는 `input_dtypes={"cache": np.int8}`를 사용하고 이름을 입력 사양과 일치시킵니다. 저수준 호출에는 기존의 명시적인 AFE 텐서 사양도 지원됩니다. 입력과 출력 순서는 제공한 사양을 따르며, 형상과 출력 유형은 AFE가 추론합니다. `constant()`는 부동소수점 데이터를 활성화 정밀도로 변환합니다. 정수 상수에 특정 비트 폭이 필요하면 예를 들어 `dtype=np.int32`를 지정합니다. 노드 이름은 AFE의 결정적인 생성 카운터를 따릅니다.

그래프 노드 유형 주석에는 `model_graph.py`에서 `Node`를 가져옵니다. 헬퍼에는 별도의 `quantizable` 플래그 대신 그래프를 전달합니다. `graph.constant()`는 부동소수점 정밀도를 자동으로 선택합니다. 호스트 측 배열 계산에 해당 정밀도가 필요하면 NumPy `graph.dtype`를 사용합니다. 단계 플래그는 `generate_graph()`와 그래프 생성에만 유지합니다.

`save()`는 MLA 서브넷을 종료하고 외부 그래프의 출력 튜플을 생성합니다. 정수 출력을 유지하고, EV에서 BF16 출력을 FP32로 변환하며, 표준 아티팩트 이름으로 저장합니다(부동소수점 그래프는 `.fp32`). 완성된 네트워크를 얻으려면 `finish()`를 사용합니다. 둘 다 `transform_subnet`를 받아 외부 출력을 추출하기 전에 모델별 재작성을 수행할 수 있습니다. 컴포넌트 헬퍼에는 그래프 자체를 전달하며 입력, 정밀도, 소스 가중치를 같은 객체에 유지합니다.

이름으로 지정한 NumPy 입력을 사용해 완성된 그래프를 실행합니다:

```python
graph.finish([output])
outputs = graph.run(hidden=x)
outputs_jax = graph.run(hidden=x, use_jax=True)
graph.save()
```

입력 이름, 형상, 데이터 유형은 선언한 입력과 일치해야 하며 암시적 유형 변환은 적용하지 않습니다. 출력은 `finish()`에 전달한 순서를 따릅니다. NumPy 실행은 AFE fast mode를 사용하므로 MLA 기준 연산과 결과가 다를 수 있습니다. `use_jax=True`는 JAX 기준 실행을 선택하며 fast mode는 영향을 주지 않습니다. JAX 연산은 설정된 백엔드를 사용하며 호환되는 JAX 설치 환경에서는 GPU를 사용할 수 있습니다. 이 API는 양자화, 컴파일 또는 Modalix 실행을 수행하지 않습니다. 그래프를 한 번만 완료한 뒤 `run()`과 `save()`를 반복 사용합니다. `save(outputs)`로 완료와 저장을 한 번에 수행할 수도 있습니다.

일반적인 연산에는 `add`, `sub`, `mul`, `matmul`, `concat`, `slice`, `transpose`, `reshape`, `softmax`, `topk`, `sum_channels`, `argmax`, `linear`, `conv`, `layer_norm`, `rms_norm`, `activation`, `softcap`, `mlp`, `rope`, `rope2d`, `split_heads`, `merge_heads`, `split_concat`, `clip`, `avgpool2d`, `space_to_depth`, `quant`, `dequant`가 있습니다. 게이트 MLP는 `projections=("gate_proj", "up_proj", "down_proj")`를 사용하며 기본값은 `("fc1", "fc2")`입니다. `rms_norm("model.norm", input)`은 언어 모델 설정의 epsilon과 가중치 오프셋을 사용합니다. vision 및 GDN 정규화에서 `epsilon`을 명시하면 `weight_offset`도 지정하지 않는 한 가중치 오프셋은 0입니다. `rms_norm(None, input, epsilon=...)`는 가중치 없는 채널을 추론합니다. RoPE는 전체, 부분 및 비율 지정 split-half 회전을 지원합니다. `rope2d(input, cos_x, sin_x, cos_y, sin_y)`는 채널의 네 분할을 `[x-real, x-imag, y-real, y-imag]` 순서로 회전합니다. `split_heads(input, heads, repeat=...)`는 grouped-query 패턴을 위해 각 헤드를 반복합니다. `split_concat()`는 reshape만으로 표현할 수 없는 공간/토큰 레이아웃에 AFE의 재그룹화 연산을 제공합니다. `space_to_depth(input, blocksize)`는 완전한 공간 블록을 채널로 병합합니다. `quant(input)`는 `(int8_values, scale)`을 반환하고 `dequant(int8_values, scale)`는 그래프의 활성화 정밀도를 복원합니다. `argmax(input)`는 INT32 채널 인덱스를 반환합니다. `slice(input, begin, end, stride, axis)`는 순위 4 FP32/BF16 텐서의 정렬되지 않은 연속 단일 축 채널 슬라이스에 선택자 컨볼루션을 자동으로 사용합니다. 다른 슬라이스는 AFE의 네이티브 동작을 유지합니다.

`linear("model.proj", input)`는 `model.proj.weight`와 선택적 바이어스를 찾아 OI 소스 가중치를 SiMa 레이아웃으로 변환합니다. 패킹된 가중치 값, 스케일, 정렬되지 않은 그룹 크기, 재배치 메타데이터를 유지합니다. `conv()`는 OIW 또는 OIHW 소스 레이아웃을 추론합니다. 명시적인 변환으로 Qwen의 5차원 패치 가중치 같은 다른 레이아웃도 변환할 수 있습니다. `WeightOptions`는 소스 이름, 레이아웃, 가중치/스케일/바이어스 변환 및 재배치 재정의 옵션을 설명합니다. 그룹 가중치를 슬라이싱할 때는 해당 `scale_process_func`를 제공하고 체크포인트의 실제 그룹 크기를 유지해야 합니다. LoRA 순위와 병합 어댑터 동작은 `linear()` 및 `mlp()`의 명시적 인수입니다.

프로젝션과 헤드 레이아웃 연산으로 attention을 구성합니다. 기존 프로젝션 반올림을 유지하도록 쿼리 스케일링을 `linear()`에 포함합니다:

```python
queries = graph.split_heads(graph.linear("attn.q_proj", hidden, scale=head_dim ** -0.5), heads)
keys = graph.split_heads(graph.linear("attn.k_proj", hidden), heads)
values = graph.split_heads(graph.linear("attn.v_proj", hidden), heads)
context = graph.attention(queries, keys, values)
output = graph.linear("attn.out_proj", graph.merge_heads(context))
```

`split_heads()`는 정렬되지 않은 헤드 채널을 선택자 컨볼루션으로 처리합니다. 표준 vision attention은 이러한 컨볼루션을 피하도록 정렬되지 않은 헤드의 프로젝션 가중치를 패딩합니다. 그룹 출력 가중치는 원래 레이아웃을 유지합니다. `attention()`는 쿼리/키 길이를 사용해 cross-attention을 포함한 큰 attention 텐서에 대해 별도의 헤드 분기를 선택합니다. 가산 `mask`를 받고, `score_scale`를 지정하지 않으면 쿼리가 이미 스케일링되었다고 가정합니다. 이 스케일은 Q×K 이후, 마스크 이전에 적용하여 Qwen vision 같은 모델의 BF16 연산 순서를 유지합니다. 마스크는 순위 4 텐서, 벡터 또는 스칼라이고 `[N,H,T_query,T_key]`로 브로드캐스트할 수 있어야 합니다. 지원하지 않는 형상은 `ValueError`를 발생시킵니다.

`graph.matmul(lhs, rhs)`는 MLA 배치 행렬 곱을 생성합니다. 두 전치 플래그의 기본값은 `False`입니다. Kᵀ×V에는 `transpose_a=True`, Q×Kᵀ에는 `transpose_b=True`를 사용합니다. 입력은 배치와 축약 차원이 일치하는 순위 4 FP32/BF16 텐서여야 합니다. 헤드 수가 나누어떨어지면 grouped-query attention에 암시적 반복을 사용합니다. 잘못된 형상이나 유형은 `ValueError`를 발생시킵니다.

`graph.softmax(x)`는 기본적으로 마지막 축을 사용하며 명시적인 `axis`도 지원합니다. 연속 단일 축 슬라이스에는 `graph.slice(x, start=0, stop=128, axis=-1)`를 사용하고 다중 축에는 기존 `begin`/`end`/`stride`/`axis` 목록을 사용합니다. 단일 축 형식의 시작 기본값은 0이며, 축을 명시하고 범위 안의 비어 있지 않은 경계를 지정해야 합니다. 정렬되지 않은 채널 처리도 유지합니다. 두 형식을 혼합하지 마세요.

`ModelGraph`는 AFE의 `SimaBuilder`를 확장하므로 같은 객체에서 공통 헬퍼와 네이티브 연산을 사용할 수 있습니다:

```python
projected = graph.linear("model.proj", graph.inputs["hidden"])
output = graph.add(projected, graph.inputs["hidden"])
graph.save([output])
```

간결한 기본 연산은 AFE 메서드의 직접 별칭이며 시그니처, 유형 추론, 결정적인 이름 지정을 유지합니다. 일반적이지 않은 연산에는 상속된 `create_*` 메서드를 같은 그래프에서 사용할 수 있습니다. 사용자 정의 다중 서브넷 생명주기가 필요한 그래프는 AFE의 `SimaBuilder`와 저수준 연산 헬퍼를 직접 사용할 수 있습니다.

테셀레이션은 `sima_analysis.get_tessellate_parameters()`에서 중앙 관리하여 추론합니다. HWC16 레이아웃, 자동 타일 크기, 결정적인 영구 버퍼 이름을 사용합니다. 일반 컴포넌트는 `BaseModel`에서 빈 재정의 설정을 상속합니다. 스트라이드 KV 캐시 같은 특수 레이아웃은 기존 `get_mla_input_tessellate_params()` / `get_mla_output_tessellate_params()` 메서드를 재정의합니다. 키는 텐서 인덱스이며 음수 인덱스는 끝에서부터 셉니다.

Whisper 컴포넌트, 모든 네이티브 언어 그래프 부분, 표준 vision tower에서 이 API를 사용합니다. attention, MLP, 회전 헬퍼는 같은 구현을 공유합니다.
DFlash의 컨텍스트 융합, K/V 투영 및 상태 해석기 컴포넌트도 `generate_graph()`와 `ModelGraph`를 사용합니다. 최종 드래프트 그래프는 연결된 타깃의 패킹된 출력 헤드 가중치와 스케일을 유지하며, 검증 그래프는 런타임 상태 해석기가 필요로 하는 S1 및 풀이가 완료된 중간값 출력을 유지합니다.

## 테스트

변경된 동작에 맞는 검증 범위는 [테스트 가이드](https://github.com/sima-neat/llima/blob/develop/tests/README.md)에서 선택합니다.
기존 테스트를 재사용하고 필요한 경우 변경 사항에 초점을 맞춘 테스트를 추가합니다.
필수 테스트가 실행되어 통과했는지 확인합니다.

### 기밀성 테스트

순수 구성, 매핑, 직렬화, 유효성 검사 및 숫자 관련 로직을 모델 다운로드와 독립적으로 유지합니다.

```bash
pytest -q <targeted-test-path>
```

### 모델 기반 컴파일러 테스트

[컴파일러 테스트 명령](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-compiler-tests-locally)에서 변경의 영향을 받는 그룹을 선택하고
필요한 모델 입력을 준비합니다. 네이티브 SDK 그래프와 수치 비교용 아티팩트는 테스트 실행 중에 생성합니다.

### 런타임 유효성 검사

후보 런타임 패키지와 테스트용 extras 아카이브를 빌드합니다.
모델 로딩, 추론, 토큰화, 멀티모달 전처리, 추측 디코딩, CLI/HTTP/ZMQ 또는
리소스 수명 주기를 변경했다면 Modalix에서 [DevKit 테스트 명령](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-runtime-tests-on-a-devkit)을 실행합니다.
필요한 경우 대표 스모크 테스트를 추가합니다.

```bash
llima run <model_dir> --mode cli
```

VLM을 변경했다면 이미지 내용을 바탕으로 답할 수 있는 프롬프트를 포함합니다.

설치된 C++ API, 런타임 패키지 또는 Neat Core의 GenAI API로 제공되는 동작을 변경했다면
후보 `sima-lmm-core` 및 `sima-lmm-dev` 패키지를 사용해 Core를 빌드합니다.
Modalix에서 영향을 받는 Core GenAI C++ 테스트를 실행합니다.

### 포장 검증

개발 환경 섹션의 명령으로 변경의 영향을 받는 각 프로필을 빌드합니다.
패키지 이름, 파일 소유권, 설치 매니페스트, 종속성, 체크섬 및 메타데이터를 확인합니다.

## 코딩 표준

### C++ 스타일

자체 C++ 코드(`runtime/`, `tests/`)는 하나의 스타일을 따릅니다. `.clang-format`은 레이아웃을 정의하고
`.clang-tidy`는 아래의 명명 규칙을 검사합니다. 둘 다 clang-format 및 clang-tidy 18을 사용하여
Code Hygiene CI 작업에서 실행됩니다. `third_party/`는 업스트림 스타일을 그대로 유지합니다.

| 대상 | 규칙 | 예시 |
| --- | --- | --- |
| 유형(class, struct, enum class, 별칭) | `PascalCase` | `VisionLanguageModel`, `MlaBuffer` |
| 메서드 및 자유 함수 | `snake_case`, 보통 동사로 시작 | `generate()`, `get_tool_call_format()` |
| 공개 데이터 필드 | `snake_case` | `ChatResult::token_ids` |
| 비공개 및 보호된 멤버 | 끝에 밑줄을 붙인 `snake_case` | `workspace_` |
| 정적 멤버 및 기타 정적 또는 전역 변수 | `s_snake_case` | `s_instances` |
| `static const` / `constexpr` 구성 값 | `PascalCase` | `SampleRate` |
| 매개변수 및 지역 변수 | `snake_case` | `input_token_ids` |
| 템플릿 매개변수 | `T_PascalCase` | `T_Value` |
| 열거형 값 | `PascalCase` | `FinishReason::Stop` |
| 파일 | `PascalCase.cpp` / `PascalCase.hpp` | `LanguageModel.cpp` |
| 매크로 | `UPPER_CASE` | |
| 네임스페이스 및 폴더 | 소문자 | `simaai::llima`, `runtime/src/language/` |

약어는 하나의 단어처럼 표기합니다: `MlaBuffer`, `KvCache`, `RopeConfig`, `VlmConfig`.

함수 이름은 보통 동사로 시작하며, 불리언을 반환하는 경우에는 질문처럼 읽히도록 짓습니다. 아래
표는 규칙이 아니라 읽기 좋은 이름을 위한 안내이며, 더 명확한 이름이 우선합니다(`ends_with_chinese_char`,
`supports_image`).

| 접두사 | 의미 |
| --- | --- |
| `Get` / `Set` | 속성 읽기 또는 쓰기. 값이 없을 수 있으면 `Get`은 `std::optional`을 반환할 수 있음 |
| `Is` / `Has` / `Contains` / `Should` | 부작용이 없는 불리언 조회 |
| 동사 / 과거분사 | 동사형은 객체를 제자리에서 변경하고, 과거분사형은 변경된 복사본을 반환하며 `const`임 |
| `Create` / `Destroy` | 리소스(버퍼, 프로그램, 컨텍스트)를 소유하는 객체의 생성 또는 해제 |
| `Make` | 해제할 것이 없는 단순 값 유형을 위한 정적 팩터리 |
| `Allocate` / `Free` | 풀이나 할당자에서 슬롯 또는 메모리를 가져오거나 반환 |
| `From` / `To` / `As` | 다른 표현으로부터 생성, 다른 표현으로 변환, 또는 다른 표현으로 재해석 |
| `Find` | 결과가 없을 수 있는 검색. `std::optional` 또는 `std::expected`를 반환 |
| `Try` | 이루어지지 않을 수 있는 시도. 실패는 정상적인 결과이며 반환값이 성공 여부를 알려 줌 |
| `Compute` | 비용이 낮은 `Get`과 달리 실제 연산이 필요한 결과 도출 |
| `Queue` | 나중에 실행할 작업 기록 |
| `Begin` / `End` | 쌍을 이루어야 하는 범위의 시작과 종료 |
| `On` | 직접 호출하지 않고 런타임이 호출하는 콜백 |
| `Load` | 파일 또는 기타 소스에서 데이터 읽기 |

언어 규칙:

- 헤더는 `#pragma once`로 시작하고, 중첩 네임스페이스는 `namespace simaai::llima`로 씁니다.
- 소스 파일 안에서만 쓰는 헬퍼는 `static` 대신 익명 네임스페이스에 둡니다.
- 재정의하는 메서드에는 `override`를, 단일 인수 생성자에는 `explicit`을, 게터에는
  `[[nodiscard]]`를 붙입니다.
- `if`, `else`, `for`, `while`, `do`의 본문은 문장이 하나뿐이더라도 항상 중괄호로 감쌉니다.
- 조건식은 `if (`, `while (`, `for (`, `switch (`와 같은 줄에서 시작합니다. 이어지는 줄은 연산자로 시작하며,
  clang-format이 이를 첫 번째 피연산자 아래에 맞춰 정렬합니다.
- 유형을 장황하지 않게 쓸 수 있다면 `auto`보다 명시적인 유형을 선호합니다
  (`const float scale = static_cast<float>(value);`). 반복자, 람다,
  구조적 바인딩, 긴 템플릿 유형에는 `auto`를 계속 사용해도 됩니다.
- 제어 블록(`if`/`else`, `for`, `while`, `switch`)의 앞뒤와 서로 관련된 문장 묶음 사이에는
  빈 줄을 두어 함수를 단계별로 읽을 수 있게 하는 것을 선호합니다. 도구로 검사하지 않는
  권장 사항입니다.

예외:

- 직렬화되는 구조체의 데이터 멤버는 키를 그대로 이름으로 사용합니다. JSON 구성
  (`VlmConfig.hpp`, `WhisperConfig.hpp`)에는 `// NOLINT(readability-identifier-naming): JSON key`를,
  ZMQ 메타데이터(`ZmqServer.hpp`)에는 `// NOLINT(readability-identifier-naming): MessagePack key`를 붙입니다.
- C++나 라이브러리가 요구하는 이름은 철자를 그대로 유지합니다. `to_json` 및 `from_json`(nlohmann),
  `sink_it_` 및 `flush_`(spdlog 싱크), `main`, 그리고 nanobind의 `NB_MODULE`과 msgpack의
  `MSGPACK_DEFINE`이 생성하는 이름이 이에 해당합니다. 범위 유형이라면 `begin`/`end`를 유지하겠지만, 현재 llima에는 없습니다.
- `runtime/devkit/Binding.cpp`에서 Python용으로 등록하는 이름은 Python 규칙을 따릅니다.

SDK 컨테이너에서 변경 사항을 로컬로 검사합니다. `--changed-only`는 `origin/develop`과의 병합 기준점 이후
변경된 파일을 검사하고(다른 기준은 `--base <ref>`), `--all`은 모든 파일을 검사합니다. SDK
이미지에는 clang 도구가 포함되어 있지 않으며, clang-tidy는 SDK에서 수행한 구성 단계가 만든 컴파일 데이터베이스를 읽습니다:

```bash
sudo apt-get install clang-format-18 clang-tidy-18 libomp-18-dev
./build.sh --configure-only -- -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
tools/ci/run_code_hygiene.sh --changed-only
```

### 호환성과 한계

설치된 C++ 헤더, CLI 명령어, 직렬화된 구성, 패키지 메타데이터 및 생성된 아티팩트 레이아웃을 호환성 영역으로 취급합니다. 점진적인 변경을 선호합니다. 호환성이 깨지는 변경 사항이 있는 경우, 영향을 받는 사용자와 마이그레이션 방법, 릴리스 의도를 문서화하고, 호출자, 테스트, 예제 및 사용자 문서를 업데이트합니다.

컴파일러, 런타임 및 MoLE 종속성을 분리합니다. 런타임 상태는 호스트 컴파일의 입력으로 사용될 수 없습니다. 런타임 패키지 경계에 대한 변경 사항은 `sima-lmm-core`, `sima-lmm-dev` 및 `sima-lmm-cli`의 역할을 유지해야 하며, 적절한 API/ABI 검증을 포함해야 합니다.

### 구현 품질

- `pyproject.toml`에 명시된 대상 C++ 20 및 Python 버전입니다.
- 주변 형식, 명명 규칙, 그룹화 방식을 따르고, 포괄적인 내용을 피하십시오.
  기계적인 재구성.
- 설치된 인터페이스의 수를 최소화하고 구현 세부 사항은 비공개로 유지하십시오.
- 가능한 경우 Python 유형 주석을 추가하세요.
- 코드 주석은 짧게 작성합니다. 소유권, 수치적 가정, 하드웨어 요구 사항과 같은
  제약을 설명하고, 설계 근거는 풀 리퀘스트에 작성합니다.
- 관련 헬퍼를 재사용합니다. 가드와 대체 경로는 실제로 도달 가능한 실패에 근거해 추가합니다.
- 결정론적 모델 선택, 그래프 구조, 직렬화 등을 유지합니다.
  아티팩트 이름. 시드 값을 기록하고 파일 시스템/프로세스 순서 지정은 피합니다.
- 지원되지 않거나 유효하지 않은 입력은 관련 정보와 함께 거부하고, 원래 원인은 보존합니다.
  여러 계층을 거치면서도 다른 실행 경로를 조용히 선택하지 않습니다.
- 바운드된 작업자 조정을 수행하고, 필요한 구성 요소를 분해합니다. 버퍼, 핸들, 스레드 등을 생성합니다.
  임시 파일의 소유권을 명시하고, 부분적으로 완료된 작업을 안전하게 정리합니다.
- 성능에 중요한 영향을 미치는 코드 영역에서는 불필요한 메모리 할당, 복사 및 동기화를 피하십시오.

### 모델, 아티팩트, 종속성, 그리고 비밀 정보

지속적으로 사용할 수 있는 테스트 자료:

- JSON 구성 계약을 검토했습니다.
- 소스 코드로 관리되는 사례, 초기 데이터, 허용 오차, 비교 정책 등을 포함합니다.
- 승인된 변경 불가능한 Hugging Face/GGUF 버전의 매니페스트 파일입니다.

다운로드한 가중치, 고객 데이터 또는 생성된 ONNX, NumPy, 양자화된 파일, MPK, ELF 또는 런타임 모델 트리를 저장소에 커밋하지 마세요. 생성된 출력은 무시하거나 임시 디렉터리에 보관하세요.

패키지/플랫폼 버전을 관리하기 위해 `deps/manifest.json`을 사용하세요. `third_party/`는 외부 라이브러리 코드로 취급하고, 의도적인 서브모듈 업데이트를 분리하고 문서화하세요. 런타임 Debian 패키지에 컴파일러 종속성을 추가하지 마세요.

토큰, SSH 자격 증명, 비공개 저장소, 서명된 URL 또는 개인 경로를 절대로 저장소에 커밋하거나 로그에 기록하지 마세요. 게이트된 모델 권한 부여는 소스 제어 외부로 유지하고, 보고서에는 공개 모델 ID, 변경 불가능한 리비전 및 삭제된 로그를 사용하세요.

## 문서, 기술, 그리고 코드 변경 요청

독자에게 새로운 지침이 필요하면 [설치](setup.md), [컴파일](compilation_genai.md),
[배포](deployment.md), [런타임](runtime.md), [MoLE](mole.md) 중 해당 가이드를 수정합니다.
번역된 페이지에는 [현지화 가이드](https://github.com/sima-neat/llima/blob/develop/docs/i18n/README.md)를 따릅니다.

깨끗한 체크아웃에서 스킬 메타데이터와 검색 여부를 확인합니다.
플레이북 설치를 검증하려면 일회용 Palette SDK의 저장소 루트에서 아래 명령을 실행합니다.
세 번째 명령은 SDK에 사전 설치된 컴파일 및 실행 플레이북을 교체합니다.

```bash
sima-cli playbooks install ./agents/skills/llima-contribute
sima-cli playbooks install ./agents/skills/llima-add-model-support
sima-cli playbooks install --force ./skills/sima-llima-compile-run
```

각 설치 결과는 `detected: 1`, `valid: 1`, `discarded: 0`이어야 합니다.
`sima-cli` 버전은 각 `playbook.yml`의 `min_cli_version`을 충족해야 합니다.

이슈와 풀 리퀘스트는 [CONTRIBUTING.md](https://github.com/sima-neat/llima/blob/develop/CONTRIBUTING.md)에 따라 작성합니다.

## SDK 패키지 잠금 처리

CI의 SDK 호스트 패키지 작업은 `sima-neat/.github@main`의 공유 헬퍼를 사용합니다.
이 헬퍼는 확인된 dpkg/APT 잠금 경합에 대해서만 작업당 최대 120초 동안 재시도하며,
경합 시 잠금 소유자와 프로세스 진단 정보를 제공합니다.
관련 없는 오류는 즉시 실패로 처리하며, 잠금 파일과 잠금을 보유한 프로세스는 그대로 둡니다.
헬퍼는 대상 sysroot나 DevKit 패키지 데이터베이스를 관리하지 않습니다.
로컬 CI 설정 스크립트에서는 검토된 공유 체크아웃에 있는 `scripts/sdk-package.sh`의
절대 경로를 `SDK_PACKAGE_HELPER`로 설정하세요.
[공유 헬퍼 규약](https://github.com/sima-neat/.github/tree/main/actions/setup-sdk-package-helper)을 참조하세요.
