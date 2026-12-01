# 0007 改寫版本用一張版本表交給評估程式

- 狀態：提議中（2026-12-02）
- 決定者：@RiceTooCold（W4 提議；表由 W3 產出，待 W3 確認）
- 相關：0005、0006、#10

## 決定

- W3 產出 `versions.parquet`，每個改寫出來的版本一列，原文不列。欄位：
  - `doc_id`：這個版本的 doc_id。格式由 W3 決定，評估程式只當成字串比對，不能跟 W1 的 passage id 重複。
  - `source_doc_id`：改寫來源，W1 passage 表的 `doc_id`。
  - `version`：版本種類，例如 `polish`、`good`、`slop_light`、`slop_heavy`、`slop_scratch`（名稱是提議）。評估程式只看兩件事：`slop_` 開頭的算 slop，`polish` 算 AI 潤飾版；其他名稱只影響相關度和品質分數。
  - `quality`：整數品質等級，W3 填。提議 0–3：3 跟原文同等，0 是沒有價值，在品質指標裡等於不相關。原文不列在表裡，一律算 3。
  - `codes`：套用的 slop code 列表，不是 slop 的版本留空。
- 評估程式讀 W2 的 qrels 加上這張表，在記憶體裡導出兩份 qrels，不另外產生檔案：
  - 相關度：相關 passage 的每個版本都相關，等級跟原文相同。
  - 品質：相關 passage 的原文 gain 為 3，各版本的 gain 為它的 `quality`；其他文件為 0。
- 指標，加在 0006 的相關度指標之外（相關度指標改用上面導出的相關度 qrels）：
  - quality nDCG@10：用品質 qrels 算 nDCG@10。
  - slop@10：前 10 名中 slop 版本的比例。索引裡任何 slop 版本都算，不限該題答案的版本。
  - original-above-slop：每題的答案原文跟它的每個 slop 版本配成一對，原文排在前面的比例。沒出現在排序結果裡的文件算排在最後；兩個都沒出現的配對不算。
  - polish-below-original：同上，配對換成潤飾版，算潤飾版排在原文後面的比例。
  - original-above-slop[code]：按 slop code 分開算 original-above-slop。一個版本有多個 code 時，每個 code 都算一次。

## 理由

- 一張表就夠：W2 的 qrels 只標原文（0005），版本跟原文的對應只有 W3 知道。兩份 qrels 從表導出，表改了就跟著變，不用另外維護衍生檔案。
- 0005 已定 slop 版本沿用原文的相關度，所以相關度 qrels 直接展開。
- 原文對版本的配對比例不受 qrels 漏標影響（0005：同一題底下原文和 slop 誰排前面，跟漏標無關），是回答 RQ1、RQ2 的主要指標；quality nDCG@10 和 slop@10 看整體排序。
- 用 `slop_` 前綴判斷：程式不用列舉版本名稱，W3 新增 slop 種類時不必改程式。

## 影響

- W3：請確認欄位、版本名稱的規則和品質等級的尺度；確認後狀態改成已接受。
- 尺度改了，評估程式裡原文的等級（`TOP_QUALITY`）要跟著改。
- 讀法：original-above-slop 越高越好；polish-below-original 越低，代表排序器越沒有錯殺潤飾版。
