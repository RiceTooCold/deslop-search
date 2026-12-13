# 0009 長版 query 用模板把標題 query 改寫成句子，不用 LLM

- 狀態：已接受（2026-12-13）
- 決定者：@juihsuanting（W2 內；query 影響 W4、W5）
- 相關：0005、0006、0008；Notion 12/01 會議「長版 query 改成句子形式」

## 決定

- 每題標題 query（0005）另外產生一個句子版 `query_sentence`，存成 `queries_sentence.parquet`，欄位 `query_id`、`source_doc_id`、`query_sentence`、`template`。沿用同一個 `query_id` 和順序，所以 `qrels.txt` 和「取前 N 題」都不用改。
- 依第二層標題選模板：常見的 32 種標題各有一句，例如 Plot → `What is the plot of {title}?`、Early life → `Tell me about the early life of {title}.`、Reception → `How was {title} received?`；其他標題用通用句型 `Find information about the {heading} of {title}.`。`template` 欄記用了哪個模板（通用句型記 `generic`），方便分開報告。
- 跑排序時用不同的 run 名稱區分，例如 `bm25` 和 `bm25-sentence`（0006）。

## 理由

- 不用 LLM：W3 的 slop 和潤飾版用 Claude 生成（0008）。query 也用 LLM 寫的話，用詞可能跟 slop 相近，slop 排到前面時分不清原因（同 0005 的理由）。模板只用原作者寫的標題，結果完全可重現，也不花錢。
- 涵蓋率：前 1,000 題有 501 種不同標題，前 30 種只涵蓋 43%，所以只給常見標題專屬句型，其他用通用句型。全部 40,630 題中 38.7% 用專屬句型，前 1,000 題是 40.8%。
- 試做：前 1,000 題用 BM25 搜全部 293,533 個 passage，答案排名跟標題 query 幾乎一樣，代表模板沒有改變 query 的關鍵字：

| query | 第 1 名 | 前 10 名 | 前 100 名 | MRR@100 |
|---|---|---|---|---|
| 標題（`query`） | 0.18 | 0.65 | 0.84 | 0.33 |
| 標題＋小節（`query_subsections`） | 0.22 | 0.67 | 0.84 | 0.36 |
| 句子（`query_sentence`） | 0.17 | 0.64 | 0.83 | 0.32 |

  句子版的差異預期出現在 dense 檢索和 LLM 重排器，它們會讀整句的語意。

## 影響

- W4、W5：多一種 query 可以跑，讀 `queries_sentence.parquet` 的 `query_sentence` 欄。
- 已知限制：模板不加冠詞，標題是年份或專有名詞片語時句子會少一個 the，例如 `Find information about the statistical summary of 1994 Gator Bowl.`；通用句型對冷門標題比較生硬。這些不影響關鍵字，對 dense 和 LLM 的影響要等 W4 的結果。
- 要更自然的句子可以改用 LLM，但要選跟 W3 不同家族的模型，並另寫 ADR。
