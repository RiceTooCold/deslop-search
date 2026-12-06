# 0005 query 用條目標題加小節標題，每篇一題，出題的 passage 就是答案

- 狀態：已接受（2026-11-30）
- 決定者：@yolin-tsai（W2 內；出題範圍影響 W3，qrels 影響 W4）
- 相關：0002、0004

## 決定

- 出題範圍：FA/GA 中不是導言、不是 `list_like`、50–800 字的 passage。每篇條目隨機抽一個（seed 0），共 40,630 題。
- query：條目標題加第二層標題，例如 `Rudolf Abel Release and later life`。passage 有小節時，另存一欄 `query_subsections`：query 後面接上小節標題。
- qrels：出題的 passage 相關度為 1，其他 passage 一律算不相關。不用 LLM，也不人工標。
- query 表依隨機順序排列；只要一部分題目時，取前 N 題就是隨機樣本。

## 理由

- 不用 LLM：W3 多半會用 LLM 改寫 slop。如果 query 也由 LLM 生成，用詞可能跟 slop 相近，slop 排到前面時就分不清原因。標題是原作者寫的，而且 W1 已經把小節標題移出內文（0002），所以 query 不會直接抄到內文。
- 有前例：TREC CAR（2017）也是用條目標題加小節標題從 Wikipedia 出題，並把該節的內容當答案。
- 每篇一題：題目的主題比較分散，同一篇的 passage 也不會互為答案。
- 出題範圍：
  - 導言沒有小節標題，拿來出題只剩條目標題。
  - `list_like` 的 passage 是清單，不像文章段落。這個標記可靠：Track listing、Personnel 等清單型標題有 88–95% 已被標上。
  - 超過 800 字的 passage，dense 模型讀不完（0002）。要切開就得改 doc_id，所以先不切。
- 試做：抽 2,000 題，用 BM25 搜全部 293,533 個 passage。

| query | 第 1 名 | 前 10 名 | 前 100 名 | MRR@100 |
|---|---|---|---|---|
| 標題（`query`） | 0.18 | 0.68 | 0.85 | 0.35 |
| 標題＋小節（`query_subsections`） | 0.22 | 0.69 | 0.85 | 0.38 |

  答案大多找得到，但很少直接排第一，所以題目不會太簡單。

## 影響

- W3：要改寫的原文就是 query 表的 `source_doc_id`；只改寫一部分時，取前 N 題。slop 版本沿用原文的標註（相關度 1）。
- W4：qrels 會漏標。同一篇的導言和其他段落，以及別篇講同一件事的段落，都算不相關。試做中 BM25 排第 1 名的 passage 有 79% 來自同一篇條目，其中多數不是答案。因此各排序器的絕對分數會偏低，但同一題底下原文和 slop 版誰排前面，不受漏標影響。
- 結論只涵蓋 50–800 字、不是導言的 FA/GA passage。導言、超過 800 字的 passage 和 B/C 仍然留在索引裡，當干擾文件。
- 產出放 Drive 的 `queries/`：
  - `queries.parquet`：`query_id`、`source_doc_id`、`query`、`query_subsections`（沒有小節時跟 `query` 相同）、`grade`
  - `qrels.txt`：TREC 格式，每行 `query_id 0 doc_id 1`
