# 在 Qwen3.5-35B-A3B 上測試影像權杖合併

這項整合仍在實驗階段。請在 Modalix 上使用一般解碼。完整的 35B 模型仍需端對端驗證。以串流方式載入專家時不支援 DFlash。

請將 `MODEL_DIR` 設為已編譯的模型套件路徑。套件須包含相符的專家 ELF，並在 `expert_files` 中存放已訓練的專家記錄。若使用外部儲存庫，請將 `SIMA_LLIMA_EXPERT_DIR` 設為其根目錄。僅含範本專家的套件無法執行模型。

請在新工作階段中分別執行各個指令，並使用相同的影像和提示。

```bash
unset COUPANG_VISUAL_GRID
llima run "$MODEL_DIR" --image_token_merge 0
llima run "$MODEL_DIR" --image_token_merge 0.25
llima run "$MODEL_DIR" --image_token_merge 0.5
```

對於 448 × 448 的影像，這些設定會分別保留 196、147 和 98 個權杖。請檢查回答和產生第一個權杖所需的時間。視覺編碼器仍會處理整張影像。只有當提示縮短後跨越群組邊界時，預填的群組數才會減少。如需原始模型準備方式與快取設定，請參閱 `tests/runtime/qwen35-moe-modalix-experiment.md`。
