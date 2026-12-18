# Qwen3.5-35B-A3B에서 이미지 토큰 병합 테스트하기

이 통합 기능은 실험 단계입니다. Modalix에서 일반 디코딩을 사용하세요. 전체 35B 모델의 종단 간 검증이 아직 필요합니다. 전문가 스트리밍에서는 DFlash를 지원하지 않습니다.

해당 전문가 ELF와 학습된 전문가 레코드가 들어 있는 컴파일된 번들 경로로 `MODEL_DIR`을 설정하세요. 기본 레코드 디렉터리는 `expert_files`입니다. 외부 저장소의 경우 `SIMA_LLIMA_EXPERT_DIR`을 저장소의 루트로 설정하세요. 템플릿 전문가만 있는 번들로는 모델을 실행할 수 없습니다.

각 명령을 새 세션에서 실행하고 동일한 이미지와 프롬프트를 사용하세요.

```bash
unset COUPANG_VISUAL_GRID
llima run "$MODEL_DIR" --image_token_merge 0
llima run "$MODEL_DIR" --image_token_merge 0.25
llima run "$MODEL_DIR" --image_token_merge 0.5
```

448 × 448 이미지에 대해 각 설정은 토큰을 각각 196개, 147개, 98개 유지합니다. 답변과 첫 토큰까지의 시간을 확인하세요. 비전 인코더는 여전히 전체 이미지를 처리합니다. 프롬프트가 짧아져 그룹 경계를 넘을 때만 프리필 그룹 수가 줄어듭니다. 원래 모델 준비 및 캐시 설정은 `tests/runtime/qwen35-moe-modalix-experiment.md`를 참조하세요.

## 전문가 그룹화 옵션

병합된 INT4 뱅크, n1/n128 그래프, 호스트의 상위 8개 전문가 라우팅과 전문가 8개를 융합한 디코딩 커널이 필요합니다. 기본 템플릿을 컴파일한 뒤 같은 SDK 환경에서 다음 명령을 실행합니다.

- `EXPERT_DIR`에는 전문가 하나의 리틀 엔디언 BF16 파일인 `gate_up_proj.bin`(1024 × 2048)과 `down_proj.bin`(2048 × 512)이 있는 디렉터리를 지정합니다.
- `REFERENCE_RELOC`에는 뱅크의 단일 전문가용 INT4 `*_mla_reloc.json`을 지정합니다. 게이트와 상향 투영은 입력 채널 1024개, 하향 투영은 512개를 한 블록으로 사용합니다.
- `KERNEL_DIR`에는 체크아웃한 저장소 밖의 출력 디렉터리를 지정합니다.

```bash
python -m sima_lmm.host.compile_qwen35_experts \
  --expert-dir "$EXPERT_DIR" --reference-reloc "$REFERENCE_RELOC" \
  --output "$KERNEL_DIR"
```

컴파일러는 각 슬롯의 재배치 맵을 확인한 후 `prefill8x16.elf`, `decode2.elf`, `decode4.elf`를 출력합니다. 해당 디렉터리를 Modalix로 복사하고 보드의 경로를 `KERNEL_DIR`에 지정합니다. 다음 설정은 공유 캐시 16 GiB를 확보하고 레코드 10,240개를 미리 로드합니다. 표준 오류 출력에서 진행 상황을 확인하고 시작 시간은 별도로 측정합니다.

```bash
unset COUPANG_VISUAL_GRID
unset SIMA_LLIMA_EXPERT_MIN_WEIGHT
export SIMA_LLIMA_EXPERT_GROUPED_DIR="$KERNEL_DIR"
export SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=16
export SIMA_LLIMA_EXPERT_PREFILL_SLOTS=128
export SIMA_LLIMA_EXPERT_SLOTS=8
export SIMA_LLIMA_EXPERT_FUSED=1
export SIMA_LLIMA_EXPERT_FUSED_GROUP=8
export SIMA_LLIMA_BATCHED_DISPATCH=0
export SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES=17179869184
export SIMA_LLIMA_EXPERT_PRELOAD_ALL=1
export SIMA_LLIMA_EXPERT_BUFFERED_IO=1
export SIMA_LLIMA_EXPERT_LOAD_PROGRESS=1
export SIMA_LLIMA_EXPERT_DECODE_POLICY=full
llima run "$MODEL_DIR" --image_token_merge 0.25
```

프리필은 16행짜리 작업 8개를 묶어서 제출합니다. 선택된 모든 전문가가 기여하지만 BF16 누적 순서가 달라질 수 있습니다. 같은 병합 비율과 프롬프트로 출력을 비교하세요.

기본 디코딩 모드(`full`)는 전문가 8개를 모두 사용합니다. 근사 디코딩을 시험하려면 `SIMA_LLIMA_EXPERT_DECODE_POLICY=4-2-4`를 설정하고 모델을 다시 시작합니다. 레이어 0–3과 32–39에서는 상위 4개, 레이어 4–31에서는 상위 2개를 유지합니다. 각 가중치를 유지된 가중치 합의 0.65제곱으로 나누므로 응답이 달라질 수 있습니다. 원래 실행 방식으로 돌아가려면 `SIMA_LLIMA_EXPERT_GROUPED_DIR`와 `SIMA_LLIMA_EXPERT_DECODE_POLICY` 설정을 해제합니다.

슬롯당 8행으로 비교하려면 컴파일 명령에 `--packed-rows 8`을 추가하고 `prefill8x8.elf`를 보드에 복사한 뒤 모델을 시작하기 전에 `SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=8`을 설정합니다. 프롬프트 그룹은 여전히 128개 토큰입니다.

## 전문가 뱅크 사전 패킹

모델을 반복해서 시작한다면 모델을 저장한 컴퓨터에서 공유 v2 INT8 뱅크를 한 번 변환합니다. C++20 및 nlohmann/json 헤더를 준비하고 저장소 루트에서 실행하세요. 새 출력 경로에 15.12 GiB와 예비 공간 6 GiB를 확보하세요.

```bash
g++ -std=c++20 -O3 -pthread -Iruntime/src tools/pack_qwen35_experts.cpp -o /tmp/pack_qwen35_experts
bank="$MODEL_DIR/expert_files-int4"
/tmp/pack_qwen35_experts "$MODEL_DIR/expert_files" "$bank" &&
    export SIMA_LLIMA_EXPERT_DIR="$bank"
export SIMA_LLIMA_EXPERT_SLAB_BYTES=50724864
```

n1 및 n128 인덱스는 같은 INT4 레코드를 공유합니다. 16 GiB 캐시와 해당 커널을 계속 사용합니다. 뱅크를 Modalix로 전송했다면 `SIMA_LLIMA_EXPERT_DIR`에 보드의 경로를 설정합니다. 원래 뱅크를 사용하려면 이 설정을 해제합니다.

## 선택적 비전 실험

ToMe와 추측 디코딩을 끄고 128px 또는 448px 인코더에서 `COUPANG_VISUAL_GRID=4x3`을 설정하면 각 이미지를 4열 3행으로 풀링합니다. 27층 128px 인코더에 이미지 6개를 직접 전달할 경우 `SIMA_LLIMA_QWEN_FAST=1`을 설정하면 순서가 보장되는 큐 하나를 사용합니다. 캐시된 이미지와 토큰 병합을 적용하는 이미지는 기존 방식으로 처리합니다. 이 설정은 단어가 끝나기 전에 ASCII 조각을 출력할 수도 있으므로 일반적인 서비스에서는 설정하지 마세요.
