# De-Slop Search

搜尋結果裡有些文件切題，但寫得空洞、重複、浮誇，甚至內容有錯，也就是 slop。這個專案研究排序器能不能把這種「相關但 slop」的文件往後排，不論作者是人還是 AI。

- **RQ1**：現有的排序器分得出 slop 嗎？
- **RQ2**：能不能把 slop 往後推，又不犧牲相關性？

## 做法

1. **語料**：英文 Wikipedia 在 2022-11-30（ChatGPT 公開日）前的版本，53,996 篇條目依第二層標題切成 293,533 個段落。
2. **Query**：條目標題加小節標題，例如 `Rudolf Abel Release and later life`，出題的段落就是答案。另有一份句子形式的版本。
3. **改寫**：取 1,000 題的答案段落，用 Claude Haiku 5.5 各改寫成兩個版本：只修文句的**潤飾版**，和刻意寫差的 **slop 版**。
4. **比較**：把原文、潤飾版和 slop 版放在一起檢索，看 slop 版有沒有排在另外兩版後面。

潤飾版也是 AI 寫的，但品質沒有變差，所以可以分辨排序器是在避開 slop，還是只是在避開 AI 的文字。

## 結果

1,000 題標題 query，重排 BM25 的前 20 名：

- **控制設定**：三個版本一定都在候選裡。
- **真實設定**：只有 BM25 撈到的候選。
- **品質**：原文或潤飾版排在 slop 版前面的比例（pairwise accuracy），隨機是 0.5。
- **相關性**：nDCG@10，三個版本都算相關。

| | 方法 | 控制：相關性 | 控制：品質 | 真實：相關性 | 真實：品質 |
|---|---|---:|---:|---:|---:|
| Baseline | BM25 | 0.468 | 0.691 | 0.468 | 0.688 |
|  | MiniLM | 0.589 | 0.558 | 0.508 | 0.582 |
|  | Qwen3-Reranker | 0.644 | 0.584 | 0.529 | 0.600 |
|  | Luna（`gpt-6-luna`） | 0.901 | 0.801 | 0.681 | 0.771 |
|  | Luna，prompt 要求兼顧品質 | 0.902 | 0.874 | 0.680 | 0.838 |
| 分數融合 | Qwen3 + Fast-DetectGPT | 0.638 | 0.774 | 0.525 | 0.769 |
|  | Qwen3 + TF-IDF | 0.625 | 0.986 | 0.515 | 0.939 |
|  | Qwen3 + ModernBERT | 0.623 | 0.981 | 0.512 | 0.934 |
|  | Luna + Fast-DetectGPT | 0.897 | 0.874 | 0.679 | 0.831 |
|  | Luna + TF-IDF | 0.883 | 0.991 | 0.666 | 0.933 |
| 微調重排器 | MiniLM | 0.703 | 0.981 | 0.545 | 0.925 |

- **RQ1**：MiniLM 和 Qwen3 幾乎分不出 slop。Luna 好一些，在 prompt 裡要求兼顧品質會再進步。
- **RQ2**：融合訓練出來的 slop 分數（TF-IDF、ModernBERT），slop 大多會排到後面，nDCG@10 降約 0.02。微調 MiniLM 則是兩項都進步，但相關性仍不如 Luna。

解讀時要注意：

- slop 只有一種生成方式（同一個模型、同一份 prompt），換一種 slop 不一定成立。
- 品質分數有捷徑：控制設定下，只按字數由短到長排就有 0.924；訓練出來的分數也有一部分是在認 slop prompt 的例句。

指標的完整定義見 [ADR 0007](adr/0007-versions-table.md) 和 [ADR 0013](adr/0013-plus-one-gain.md)。

## 安裝

需要 [uv](https://docs.astral.sh/uv/)。

```sh
uv sync
uv run pytest
```

## 重現

repo 只有程式，不含語料、改寫版本、模型權重和排序結果。以下步驟可以從頭重建，但 B/C 級條目是隨機抽的，LLM 的輸出也不固定，所以數字不會完全相同。每支程式的選項和輸出寫在檔案開頭。

**1. 語料、query 和改寫版本**

```sh
uv run python -m deslop.corpus.fetch       # 從 Wikipedia API 抓，可以中斷後續跑
uv run python -m deslop.corpus.passages
mkdir -p data/corpus && mv data/passages.parquet data/corpus/
uv run python -m deslop.queries.heading
uv run python -m deslop.queries.sentence
```

從 `queries.parquet` 取前 1,000 題，`query_id` 每行一個存成 `data/queries/subset_1000_query_ids.txt`；`qrels.txt` 裡對應的列存成 `data/queries/qrels_subset_1000.txt`。

```sh
SUBSET=data/queries/subset_1000_query_ids.txt
# 付費，約 US$6.5，需要 ANTHROPIC_API_KEY
uv run python -m deslop.slop.generate data/corpus data/queries data/slop $SUBSET
```

**2. Baseline**

```sh
uv run python -m deslop.eval.retrieve bm25 $SUBSET     # 先跑，其他方法都重排它的候選
uv run python -m deslop.eval.rerank bm25 $SUBSET       # 控制設定的候選
uv run python -m deslop.eval.rerank qwen3 $SUBSET      # 或 minilm
uv run python -m deslop.eval.quality fast-detectgpt $SUBSET
# 付費，需要 OPENAI_API_KEY；或 luna-quality
uv run python -m deslop.eval.rerank luna $SUBSET --kinds kw nl --shuffle 3
```

**3. De-Slop 方法**（5-fold）

```sh
uv run python -m deslop.rerank.folds
uv run python -m deslop.rerank.tfidf
uv run python -m deslop.rerank.encoder       # ModernBERT
uv run python -m deslop.rerank.finetune      # MiniLM

# 融合；重排器換成 Luna 時，把 qwen3 改成 luna，並加上 --suffix=-shuf3
uv run python -m deslop.rerank.fusion qwen3 fast-detectgpt
uv run python -m deslop.rerank.fusion qwen3 "data/quality/tfidf-fold{k}.jsonl" --tuning "data/quality/tfidf-fold{k}-tuning.jsonl"
uv run python -m deslop.rerank.fusion qwen3 "data/quality/encoder-fold{k}.jsonl" --tuning "data/quality/encoder-fold{k}-tune.jsonl"
```

**4. 評估**

```sh
QRELS=data/queries/qrels_subset_1000.txt
VERSIONS=data/slop/versions.parquet
uv run python -m deslop.eval.evaluate <run> $QRELS $VERSIONS --queries $SUBSET                             # 一個 run 的全部指標
uv run python -m deslop.eval.compare <base run> <run> --qrels $QRELS --versions $VERSIONS --queries $SUBSET  # 差距和 95% CI
```

## 結構

```
src/deslop/
  corpus/    抓 Wikipedia snapshot、清理 wikitext、切段落
  queries/   產生 query 和 qrels
  slop/      產生 slop 版與潤飾版
  eval/      baseline 和評估程式
  rerank/    De-Slop 方法：分數融合、slop 分數、微調重排器
adr/         設計決定和理由
tests/
```

協作規範見 [AGENTS.md](AGENTS.md)，會議和分工在 [Notion](https://bensonchiu.notion.site/115-1-IRTM-3dee8b2dfbec80b482d0f80d07ed45d7)。
