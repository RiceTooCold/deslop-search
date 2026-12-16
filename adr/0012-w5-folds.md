# 0012 W5 把 1,000 題切成 5 個 fold 輪流測試，每個方法交出合併 5 輪的 run

- 狀態：已接受（2026-12-16）
- 決定者：@imbensonchiu（W5 內；W4 的統一評估會用到）
- 相關：0006、0007、0008、0010、#33、#34、#39；12/15 會議

## 決定

- 切分：`subset_1000_query_ids.txt` 的 1,000 題分成 5 個 fold，各 200 題。一題對應一個家族（原文和它的版本，0007），所以切題目就是切家族。
- 切分檔：Drive `queries/subset_1000_fold<k>_query_ids.txt`，k 為 0–4，每行一個 query_id，跟子集檔同一種格式。由 `uv run python -m deslop.rerank.folds` 產生：題目先依 `grade`、再依 query_id 的 SHA-256 排序，輪流發給 5 個 fold。
- 第 k 輪用 fold k 測試，其餘 800 題訓練。調參只能用這 800 題；需要 validation 時建議拿 fold (k+1) mod 5。
- 測試 fold 的家族不能出現在該輪的訓練資料，包含被 BM25 撈進其他題候選的情況；`deslop.rerank.candidates.family_docs` 給出要排除的 doc_id。
- 交接：每個方法 5 輪各訓練一次，每題的排序來自沒看過它的那一輪，合成一份 1,000 題的 run（0006），檔名 `<方法>-<kind>.run`、`<方法>-<kind>-ctrl.run`。
- 候選用 W4 的（0008）：`deslop.rerank.candidates.load_candidates` 從 `bm25-<kind>.run` 和 `bm25-<kind>-ctrl.run` 讀出真實和控制設定的候選，`save_run` 檢查交回來的就是這些候選，再照 0006 補滿 100 筆。

## 理由

- 輪流測試而不是固定留 200 題：12/15 會議決定不再生成資料，1,000 題要同時當訓練和測試。只測 200 題的話數字不穩，同一份 run 在 5 個 fold 上的 pairwise accuracy[non-slop>slop]：

  | run | 1,000 題 | 各 fold 的範圍 |
  |---|---|---|
  | `qwen3-kw-ctrl` | 0.584 | 0.540–0.628 |
  | `luna-quality-kw-ctrl-shuf3` | 0.874 | 0.859–0.894 |

  方法之間的差距可能比這個範圍小。合併 5 輪後每題都被測到一次，題目跟 baseline 完全相同，數字可以直接並列，評估程式也不用改。
- 依家族切：同一家族的三篇內容幾乎相同，拆到兩邊等於讓模型看過測試題。1,000 個家族來自 1,000 篇不同條目，所以不用再依條目分組。
- 依 grade 分層：FA 只有 143 題。分層後每個 fold 是 FA 28 或 29 題、GA 171 或 172 題。
- 用雜湊不用隨機種子：結果只取決於 query_id 和 grade，誰來跑都一樣（W2 排 query 表、0011 打散同分也是用雜湊）。
- 切分檔沿用子集檔的格式：直接當 `deslop.eval.evaluate` 的 `--queries` 和 W4 排序器的題目參數，不用新的讀檔程式。
- 候選從 W4 的 run 讀，不重算：把 `qwen3` 的分數經過 `load_candidates` 和 `save_run` 重寫一次，kw、kwsub、nl 的真實和控制設定都跟 W4 原本的 run 相同（文件和名次一致，分數只差 float32 的捨入）；控制設定加進來的家族文件是 776、740、862 篇，跟 PR #25 的數字一樣。
- 排除其他題候選裡的測試家族：BM25 前 20 名裡有 0.9% 是別題家族的文件（kw 20,000 筆中 184 筆）；其中屬於測試 fold 的，5 輪合計 145 筆。只拿家族訓練的方法不受影響，拿候選當負例的方法（#38）要排除。

## 影響

- W5：四個方法（#35–#38）照這份切分訓練，交出的 run 經過 `save_run`。訓練資料從 `slop/dataset.parquet` 取 `query_id` 在訓練題裡的列。
- W4：統一評估（#39）用合併後的 run 算 1,000 題的分數；各 fold 的分數用 `--queries` 指定切分檔。
- 子集、`grade` 或 `folds.py` 的排序規則改了，切分就會變，已經訓練的結果全部要重跑，這時要寫新的 ADR。
- 每個方法要訓練 5 次；訓練久的方法先用一個 fold 確認流程。
