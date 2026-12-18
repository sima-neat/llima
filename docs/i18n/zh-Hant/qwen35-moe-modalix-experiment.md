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

## 專家分組（選用）

需要合併的 INT4 專家庫、n1/n128 運算圖、主機端前八名專家路由及融合八個專家的解碼核心。編譯基礎範本後，請在相同的 SDK 環境中執行以下命令。

- 將 `EXPERT_DIR` 設為存放單一專家小端序 BF16 檔案 `gate_up_proj.bin`（1024 × 2048）與 `down_proj.bin`（2048 × 512）的目錄。
- 將 `REFERENCE_RELOC` 設為專家庫的單一專家 INT4 `*_mla_reloc.json`。閘控與升維投影每區塊使用 1024 個輸入通道，降維投影則使用 512 個。
- 將 `KERNEL_DIR` 設為儲存庫工作目錄外的輸出目錄。

```bash
python -m sima_lmm.host.compile_qwen35_experts \
  --expert-dir "$EXPERT_DIR" --reference-reloc "$REFERENCE_RELOC" \
  --output "$KERNEL_DIR"
```

編譯器會先驗證每個槽位的重定位對應表，再輸出 `prefill8x16.elf`、`decode2.elf` 和 `decode4.elf`。請將目錄複製到 Modalix，並將 `KERNEL_DIR` 設為開發板上的目錄路徑。以下設定會保留 16 GiB 共用快取並預先載入 10,240 筆記錄。請從標準錯誤輸出查看進度，並分開測量啟動時間。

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

預填時每次提交八個工作，每個工作處理 16 列。所有選取的專家都會參與運算，但 BF16 累加順序可能改變。請使用相同的合併比例與提示詞比較輸出。

預設解碼模式（`full`）使用全部八個專家。若要測試近似解碼，請設定 `SIMA_LLIMA_EXPERT_DECODE_POLICY=4-2-4` 並重新啟動模型。第 0–3 層及第 32–39 層會保留前四名專家，第 4–31 層則保留前兩名。執行階段會將每個保留的權重除以保留權重總和的 0.65 次方，因此回答可能改變。取消設定 `SIMA_LLIMA_EXPERT_GROUPED_DIR` 和 `SIMA_LLIMA_EXPERT_DECODE_POLICY` 即可恢復原本的執行方式。

若要比較每個槽位 8 列的情況，請在編譯命令加上 `--packed-rows 8`，將 `prefill8x8.elf` 複製到開發板，並在啟動模型前設定 `SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=8`。提示詞群組仍包含 128 個權杖。

## 預先封裝專家庫

若需重複啟動模型，請在存放模型的電腦上將共用的 v2 INT8 專家庫轉換一次。請準備 C++20 與 nlohmann/json 標頭檔，從儲存庫根目錄執行。請使用新的目的地，確保有 15.12 GiB 可用空間，並額外保留 6 GiB。

```bash
g++ -std=c++20 -O3 -pthread -Iruntime/src tools/pack_qwen35_experts.cpp -o /tmp/pack_qwen35_experts
bank="$MODEL_DIR/expert_files-int4"
/tmp/pack_qwen35_experts "$MODEL_DIR/expert_files" "$bank" &&
    export SIMA_LLIMA_EXPERT_DIR="$bank"
export SIMA_LLIMA_EXPERT_SLAB_BYTES=50724864
```

n1 和 n128 索引共用相同的 INT4 記錄。請保留 16 GiB 快取與相符的核心。若將專家庫傳送到 Modalix，請將 `SIMA_LLIMA_EXPERT_DIR` 設為開發板上的目錄路徑。取消此設定即可使用原始專家庫。

## 選用的視覺實驗

停用 ToMe 與推測解碼後，在 128px 或 448px 編碼器上設定 `COUPANG_VISUAL_GRID=4x3`，即可將每張影像池化為四欄三列。直接傳入六張影像給 27 層的 128px 編碼器時，設定 `SIMA_LLIMA_QWEN_FAST=1` 可使用單一循序佇列。快取影像和套用權杖合併的影像仍依一般流程處理。此設定也可能在單字結束前輸出 ASCII 片段，一般服務請勿設定。
