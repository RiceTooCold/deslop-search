# 0010 W3 用 Claude Haiku 5.5 為每篇來源段落各產生一個 slop 版和潤飾版，交出三張表

- 狀態：提議中（2026-12-04）
- 決定者：@imbensonchiu（W3 內；表給 W4、W5 用）
- 相關：0005、0006、0007、0008、PR #4、#22

## 決定

- 來源段落：W2 子集 `subset_1000_query_ids.txt` 裡 1,000 題的 `source_doc_id`，共 1,000 段（GA 857、FA 143）。子集是 query 表前 1,001 題扣掉 q00143，原因見理由。
- 每段生成兩個版本，模型都是 `claude-haiku-5-5`：
  - `slop_all`：prompt 在 `deslop/slop/prompts.py` 的 `SLOP_SYSTEM`，7 種 slop code，coverage 為 all，長度上限是原文字數的 1.1 倍。用 structured outputs 拿回 JSON，裡面記錄每個改動，effort 設 `medium`。
  - `polish`：prompt 沿用 PR #4，只修文法和流暢度、不改內容，effort 設 `low`。
- 生成後的檢查：沒通過就重送，最多 3 次，重送時把被打回的回覆和原因一起告訴模型；3 次都沒通過的版本不收進表裡，重跑時從上次被打回的回覆接著重試。被模型拒答的版本不再重試，因為每次都會被同樣擋下。
  - `slop_all`：字數不超過上限、跟原文不同、段落數跟原文一樣、每個改動的文字都出現在改寫後的段落裡、至少用到一種 code。
  - `polish`：空行和單一換行的位置、數字、Markdown、字數比 0.85–1.15、跟原文不同（PR #4 的檢查，段落改成連單一換行一起比對）。
- doc_id：`{source_doc_id}_{version}`，例如 `123_s4_slop_all`、`123_s4_polish`。
- 品質等級（0007 的 `quality`）：原文和 `polish` 為 1，`slop_all` 為 0。`codes` 是 slop 版本實際改動用到的 code。
- 產出三張表，放在 Drive 的 `slop/`：

| 檔案 | 一列是 | 欄位 |
|---|---|---|
| `dataset.parquet` | 一篇文件（原文或版本），3,000 列 | `doc_id`、`source_doc_id`、`query_id`、`version`（`original`／`polish`／`slop_all`）、`quality`、`codes`、`text`、`words`、`title`、`section_title`、`grade` |
| `versions.parquet` | 一個版本，2,000 列：`dataset` 去掉原文 | 同上；給 `deslop.eval.evaluate` 當 0007 的版本表 |
| `slop_spans.parquet` | slop 版本的一個改動 | `doc_id`、`span_id`、`text`、`codes`、`subtypes`、`source_text`、`rationale` |

- 產生方式：`uv run python -m deslop.slop.generate data/corpus data/queries data/slop data/queries/subset_1000_query_ids.txt`。

## 理由

- **一張含原文的主表**：W4 建索引、W5 訓練都需要原文和版本並排；但 0007 的版本表不能含原文，含了原文會被當成自己的版本重複計算，所以另外導出 `versions.parquet`。
- **doc_id 帶版本名**：以後加其他 slop 程度（例如 `slop_top3`）時 id 不會撞到；只看 id 就知道是哪個版本。
- **品質只分兩級**：主要指標（0007）只看是不是 slop；潤飾版跟原文同級，source bias 才有意義。
- **改動另存一張表**：一段有多個改動，每個改動有六個欄位，放進主表會讓主表難讀；分析時用 `doc_id` 接回主表。
- **同步呼叫、不用 Batch API**：20 篇試跑花了 US$0.13，全量估計約 US$6–7（slop 每次請求約 9,300 個輸出 tokens，大多是 thinking）。Batch 只省一半，但要等最多數小時，重試也要再送一輪。
- **保留分段和換行**：第一次 20 篇試跑，slop 版有 12 篇把多段原文併成一段，排序器光看格式就能認出 slop（同 0003 的理由）；潤飾版遇到用單一換行隔開的小標題會多空一行（前 1,000 段有 82 段）。兩個 prompt 都加上保留分段和換行的要求，並由程式檢查。
- **跟排序器不同家族**：生成用 Claude，0008 的 LLM 排序器都是 GPT，避免排序器偏好自家寫的文字。
- **重試時告訴模型錯在哪**：第一輪 slop 988/1000、潤飾 928/1000 通過，失敗的多半連續 3 次錯在同一處（大多是段落）。把被打回的回覆和原因放進重試的對話後，slop 補到 999/1000、潤飾補到 1000/1000。換行的回饋要指出是哪個換行（前後幾個字），不然句子中間的換行看起來像錯字，模型每次都會修掉。
- **拒答的那題換掉，不繞過**：q00143（Turquoise parrot / Pathogens）的原文在講病毒，slop prompt 要求竄改事實，觸發模型的安全過濾，15 次請求都被拒答。換模型或只對這篇改 prompt，都會讓一篇的生成方式跟其他篇不同，所以改成在子集裡換成下一題 q01000，每題都有完整的三個版本（#22）。q01000 的兩個版本都一次通過。
- 全量結果：
  - 共 3,000 列，1,000 個家族都有三個版本；花費 US$6.49（slop US$5.71、潤飾 US$0.78），含 q00143 被拒答的請求。
  - slop 版 874 篇用到全部 7 種 code，每篇中位數 9 個改動，字數是原文的 0.91–1.10 倍（中位數 1.05）。
  - 潤飾版字數是原文的 0.94–1.09 倍（中位數 1.00）。
  - 段落都跟原文一致。

## 影響

- W4、W5：`versions.parquet` 直接給評估程式；建索引時從 `dataset.parquet` 取全部 3,000 篇的 `text`。
- W2 的子集從「前 1,000 題」改成「前 1,001 題扣掉 q00143」，FA/GA 從 144/856 變成 143/857。評估一律用 Drive 上的 `subset_1000_query_ids.txt`。
- slop prompt 拿掉了「要文法正確、像合理的百科段落」這個限制，所以 slop 版可能有文法錯誤或不像百科。排序器分出 slop 時，可能有一部分靠的是這些表面線索。
- prompt、模型或 effort 改了，程式會重新生成全部版本（`raw.jsonl` 以 prompt 的雜湊區分），這時要寫新的 ADR。
