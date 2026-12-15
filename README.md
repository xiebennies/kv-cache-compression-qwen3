# KV Cache Compression for Qwen3-8B

> 黑客松作品：在 Qwen3-8B 上壓縮長文本（4k–16k tokens）的 KV cache，同時盡量維持生成品質。
> Hackathon entry: compressing the KV cache of Qwen3-8B on 4k–16k-token contexts while keeping generation quality.

| 測資 | 壓縮率 | Performance | 最終分數 |
|---|---|---|---|
| 公開排行榜 | **99.11×** | **99.90** | — |
| 隱藏測資排行榜 | 38.66× | 79.38 | **15.35** |

隱藏榜最終分數 = 壓縮率 × (performance / 100)<sup>4</sup>，驗算：38.66 × 0.7938<sup>4</sup> ≈ 15.35。
截圖在 [`results/`](results/)。

## 檔案

| 檔案 | 說明 |
|---|---|
| [`compress.py`](compress.py) | 提交的 `KVCompressor`（`compress()` / `decompress()`） |
| `assets.pt` | 預先校準的通用參數：每個 (layer, head) 的 128×128 PCA 基底與各維度變異數，用一般文字校準，與測資無關 |
| [`results/`](results/) | 公開榜、隱藏榜分數截圖 |

## 方法

評分流程：只 prefill 上下文 → `compress()` → 序列化 → `decompress()` → 接上問題後 greedy decode。
`decompress()` 不能執行模型，只能用 `compress()` 回傳的物件與 `__init__` 的固定參數。

### 1. 選 token（要留哪些 KV）

- **KVzip 重要度**：在上下文後面接上「Repeat the previous context exactly.」，用重建上下文時的 attention（GQA 群組內取 max）乘上 ‖W_O v‖ 當作每個 (layer, head, token) 的重要度，全域取 top-k，每個 head 保留各自的 token。
- **結構化捷徑**：用 regex 偵測類 RULER 的結構（needle 句、`VAR X = ...` 鏈、編號詞表），只保留真正有資訊的片段，加少量 KVzip 補充。命中時可達約 100× 而幾乎不掉分。
- **通用路徑**：沒命中結構時，保留 `keep_safe = 0.2` 的 KVzip 選中 entries。

### 2. 編碼（transform coding）

- Key 先**去掉 RoPE**（位置由保存的 keep mask 還原），value 直接使用。
- 每個 (layer, head) 減去保留列的 fp16 平均，投影到 `assets.pt` 的固定 PCA 基底。
- 用校準變異數做 **reverse water-filling** 分配每個 PCA 維度的 bit 數（平均 2 bit/dim），以 Gaussian **Lloyd-Max** codebook 量化，每列一個 uint8 log2 gain。
- **混合精度**：最重要的一部分 entries 用 3 bit。
- **Sink token 存原始 bf16**：前幾個 token 的 key 遠離校準分佈且吃掉大部分 attention，若一起量化，attention KL 約差 10 倍。
- 最後再做**無損 zlib** 壓縮。

`decompress()` 乘回基底、加回平均、重新套用 RoPE（只用 config 的公式，不需模型權重）。

## 結果分析：為什麼公開榜 99× 、隱藏榜 39×？

**1. 39× 正好是通用路徑的理論值。**
通用路徑保留 20% entries、每維 2 bit（原始 bf16 為 16 bit），理論壓縮率 1 / (0.2 × 2/16) = 40×；扣掉 gains、means、keep mask 等額外開銷約 3%，大約 38.7×，幾乎等於 38.66×。

**2. 隱藏測資幾乎沒有命中結構化捷徑。**
壓縮率是「總原始 bytes ÷ 總壓縮 bytes」。只要有幾題走到約 100× 的結構化路徑，整體就會明顯高於 40×。所以可以推斷隱藏測資幾乎全部走了通用路徑。

**3. 推測的隱藏測資型態。**
公開測資很可能是 RULER 的固定模板（magic number needle、VAR 鏈、cwe/fwe 詞頻），regex 正是針對這些字串寫的。隱藏測資大概是改寫過措辭的模板，或是多文件 QA、摘要等其他任務。這類任務的關鍵資訊位置事先未知，只靠 20% KVzip 加 2-bit 量化，performance 掉到約 79。

**4. 其他可能的扣分點。**
`score_budget = 30s`：若評分機器較慢、沒跑完所有 chunk，未評分的 token 會被丟掉，傷害長文本表現。

## 學到的事

- **評分公式取四次方，performance 的權重遠大於壓縮率。** performance 從 79 提高到 95 等於分數 ×2.06。例如通用路徑改成保留 20% + 3 bit（約 26×）或 30% + 3 bit（約 18×），只要 performance 到 95 左右，分數就能打平甚至超過 15.35。
- **結構特化 vs 泛化。** 針對任務結構的選擇在分佈內能做到約 100× 幾乎無損，但換分佈就完全失效。特化捷徑應該設計成「沒命中也不虧」，並用改寫過的模板與非 RULER 資料（例如 LongBench）做本地驗證。
- **編碼與選 token 是獨立的。** 去 RoPE + PCA + water-filling + Lloyd-Max + sink 保留原精度這套 transform coding，可以接在任何 token 選擇方法後面。

## 執行環境

比賽評分環境：Python 3.13、torch 2.11 (CUDA 12.8)、transformers 4.57、NVIDIA RTX 5090 (32 GB)。
`compress.py` 只依賴 `torch`、`numpy`、`transformers` 與標準函式庫；`assets.pt` 需與 `compress.py` 放在同一目錄。

程式碼中提到的 `tools/calib_hpca.py`（校準 PCA 基底）與 `results/SUMMARY.md`（消融實驗）屬於比賽期間的內部工具，未收錄在此 repo。

## 團隊

本作品為團隊合作成果（隊名：北投早餐你問我 你比問一百個北投人都準）。結構化選擇（v5）由隊友實作。
