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
