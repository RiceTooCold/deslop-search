# 0007 改寫版本用一張版本表交給評估程式，主要指標是 pairwise accuracy

- 狀態：提議中（2026-12-02）
- 決定者：@RiceTooCold（W4 提議；表由 W3 產出，待 W3 確認）
- 相關：0005、0006、#10

## 決定

- W3 產出 `versions.parquet`，每個改寫出來的版本一列，原文不列。欄位：
  - `doc_id`：這個版本的 doc_id。格式由 W3 決定，評估程式只當成字串比對，不能跟 W1 的 passage id 重複。
  - `source_doc_id`：改寫來源，W1 passage 表的 `doc_id`。
  - `version`：版本種類，例如 `polish`、`good`、`slop_light`、`slop_heavy`、`slop_scratch`（名稱是提議）。評估程式只看兩件事：`slop_` 開頭的算 slop，`polish` 算 AI 潤飾版；其他名稱都算非 slop。
  - `quality`：整數品質等級，W3 填。提議 0–3：3 跟原文同等，0 是沒有價值。原文不列在表裡，一律算 3。
  - `codes`：套用的 slop code 列表，不是 slop 的版本留空。
- 一個「家族」是一篇原文加上它的所有版本。評估程式讀 W2 的 qrels 加上這張表，在記憶體裡導出兩份 qrels，不另外產生檔案：
  - 相關度 qrels：相關原文的整個家族都相關，等級跟原文相同。
  - 品質 qrels：相關家族裡每份文件的 gain 是它的品質等級（原文 3），其他文件為 0。
- 指標分三組：
  1. 相關性：0006 的相關度指標（預設 nDCG@10、RR@10、R@100，越高越好），給了版本表時改用相關度 qrels，所以找到相關原文的任何版本都算找到。
  2. 品質：只比較同一家族裡的版本，不受 qrels 漏標影響。配對規則：沒出現在排序結果裡的文件算排在最後；兩份都沒出現的配對不算。
     - **pairwise accuracy[non-slop>slop]（主要指標）**：每題的相關家族裡，原文或非 slop 版本跟 slop 版本配成一對，前者排在前面的比例。只看版本種類，不看品質等級。理想值 1。
     - pairwise accuracy[non-slop>slop, code]：同上，只看帶有該 slop code 的 slop 版本；一個版本有多個 code 時，每個 code 都算一次。理想值 1。
     - pairwise accuracy：家族裡品質等級不同的每一對，等級高的排在前面的比例。理想值 1。
     - source bias (Relative Δ)：(nDCG@10_原文 − nDCG@10_潤飾) / ((nDCG@10_原文 + nDCG@10_潤飾) / 2) × 100。nDCG@10_原文 只把原文當相關，nDCG@10_潤飾 只把它的 polish 版本當相關，兩者都只算原文有 polish 版本的題目。正值代表偏好原文，負值代表偏好潤飾版。理想值 0。
  3. 綜合：整體排序同時看相關性和品質。
     - quality-biased nDCG@10：用品質 qrels 算 nDCG@10。越高越好。
     - slop@10：前 10 名中 slop 版本的比例。索引裡任何 slop 版本都算，不限該題答案的版本。越低越好。

## 理由

- 一張表就夠：W2 的 qrels 只標原文（0005），版本跟原文的對應只有 W3 知道。兩份 qrels 從表導出，表改了就跟著變，不用另外維護衍生檔案。0005 已定 slop 版本沿用原文的相關度，所以相關度 qrels 直接展開。
- pairwise accuracy 是評估偏好模型、reward model 的標準指標，等同 concordance（C-index）：在已知誰該在前的配對裡，排序對了幾成。它只比較同一家族內的文件，所以不受 qrels 漏標影響（0005：同一題底下原文和 slop 誰排前面，跟漏標無關）。
- 主要指標只看版本種類：RQ1、RQ2 問的就是 slop 有沒有排在非 slop 後面，不必等品質等級的尺度定案。品質等級用在 pairwise accuracy 和 quality-biased nDCG@10。
- source bias：潤飾版跟原文品質相同，理想是不偏好任何一方，所以不是越低越好，要看偏離 0 多少。公式沿用 Cocktail（Dai et al. 2024，arXiv 2405.16546，第 4 節）的 Relative Δ，它是用來量檢索模型偏好 LLM 生成內容的程度。
- quality-biased nDCG@10：最接近的前例是 uRBP（Zuccon 2016，ECIR），把 RBP 每份文件的 gain 乘上可理解度的 gain。這裡用品質等級取代可理解度，指標用 nDCG。

## 影響

- W3：請確認欄位、版本名稱的規則和品質等級的尺度；確認後狀態改成已接受。doc_id 格式仍由你們決定。
- 尺度改了，評估程式裡原文的等級（`TOP_QUALITY`）要跟著改。
- pairwise accuracy 和 quality-biased nDCG@10 要等 W3 填好 `quality` 才有意義；主要指標、source bias、slop@10 只需要 `version` 和 `codes`。
