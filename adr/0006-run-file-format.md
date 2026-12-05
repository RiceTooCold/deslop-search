# 0006 排序結果用 TREC run 格式，doc_id 沿用 W1 的 passage id

- 狀態：已接受（2026-12-04）；同分規則已被 0011 取代
- 決定者：@RiceTooCold（W4 內；格式影響 W5）
- 相關：0002、0005、#6

## 決定

- 每個排序器、每種設定輸出一個純文字檔，每行一筆，空白分隔六欄：`query_id Q0 doc_id rank score run_name`。
  - `query_id`：W2 query 表的 `query_id`，跟 qrels 一致。
  - `Q0`：固定字串，沒有用途。
  - `doc_id`：W1 passage 表的 `doc_id`（`{page_id}_s{k}`，見 0002）。
  - `rank`：從 1 起算的名次。
  - `score`：排序器的分數，越大越前面。
  - `run_name`：排序器與設定，例如 `bm25`、`bm25-ce`。只用小寫英數字和 `-`，整個檔案相同，檔名用 `<run_name>.run`。
- 每題輸出前 100 名。只重排第一階段前 k 名的 reranker，在重排後的 k 筆後面接上第一階段第 k+1 名以後的結果，順序不變，分數低於重排的部分，所以檔案裡每題還是 100 筆。
- 檔案裡出現的題目就是評估的題目：只跑前 N 題時，分數是這 N 題的平均。要大家在同一組測試題上比較時，用 `--queries <檔案>`（每行一個 query_id）只評估列出的題目，run 裡多出來的題目（例如訓練用的）不算。
- 評估：`uv run python -m deslop.eval.evaluate <run> <qrels> [versions] [--measures ...] [--queries ...]`。預設輸出 nDCG@10、RR@10（即 MRR@10）、R@100 的各題平均；`--measures` 可以換成其他 ir_measures 寫法，例如 `"nDCG@10 RR@10 R@20"`。給了版本表時另加品質指標（0007）。

## 理由

- TREC run 是 IR 評估工具（trec_eval、ir_measures、pyserini）共通的格式，W5 用現成工具產生的結果不必轉換，W2 的 qrels 也已經是 TREC 格式（0005）。
- 前 100 名：預設最深的指標是 R@100，再多不影響分數，只讓檔案變大。
- reranker 補滿 100 名：檔案格式跟第一階段一樣，評估程式不用區分是哪種排序器。重排不改變前 100 名有哪些文件，所以 reranker 的 R@100 跟第一階段相同、沒有比較意義；比較 reranker 時用 `--measures` 改看重排深度內的指標，例如只重排前 20 名就看 R@20。
- 只算檔案裡的題目：W2 的 query 表依隨機順序排列，取前 N 題就是隨機樣本（0005）。如果把沒跑到的題目算 0 分，只跑一部分題目的結果會被拉低。

## 影響

- trec_eval 和 ir_measures 依 `score` 排序，不看 `rank`；兩者不一致時以 `score` 為準。同分時依 doc_id 由大到小排（跟 trec_eval 相同），排序器最好不要輸出同分。
- 排序器要對每一題都輸出結果。某題一筆都沒有，那題就不會算進平均。
- 待定：slop 版本的 doc_id 怎麼編，由 W3 決定；版本與原文的對應見 0007。
