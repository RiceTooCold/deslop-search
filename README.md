# deslop-search

檢索時把「相關但 slop」的文件往後排，不論作者是人還是 AI。

語料是 2022-11-30（ChatGPT 公開前）的 Wikipedia snapshot，以 passage（第二層 section）為文件單位；我們把好的原文各改寫成一個 slop 版和一個只修文句的 AI 潤飾版，看排序器能不能分辨，再提出能把 slop 往後推、又不犧牲相關性的 reranker。

## 結果

1,000 題標題 query，重排 BM25 的前 20 名。控制設定保證原文、潤飾版和 slop 版都在候選裡；真實設定只用 BM25 撈到的。

| | 方法 | 控制 nDCG@10 | 控制 PA | 控制 QB | 真實 nDCG@10 | 真實 PA | 真實 QB |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | BM25 | 0.468 | 0.691 | 0.447 | 0.468 | 0.688 | 0.447 |
|  | MiniLM | 0.589 | 0.558 | 0.559 | 0.508 | 0.582 | 0.483 |
|  | Qwen3-Reranker | 0.644 | 0.584 | 0.611 | 0.529 | 0.600 | 0.502 |
|  | Luna（`gpt-6-luna`） | 0.901 | 0.801 | 0.879 | 0.681 | 0.771 | 0.663 |
|  | Luna，prompt 要求看品質 | 0.902 | 0.874 | 0.889 | 0.680 | 0.838 | 0.670 |
| 分數融合 | Qwen3 + Fast-DetectGPT | 0.638 | 0.774 | 0.618 | 0.525 | 0.769 | 0.508 |
|  | Qwen3 + TF-IDF | 0.625 | 0.986 | 0.622 | 0.515 | 0.939 | 0.511 |
|  | Qwen3 + ModernBERT | 0.623 | 0.981 | 0.620 | 0.512 | 0.934 | 0.508 |
|  | Luna + Fast-DetectGPT | 0.897 | 0.874 | 0.885 | 0.679 | 0.831 | 0.668 |
|  | Luna + TF-IDF | 0.883 | 0.991 | 0.889 | 0.666 | 0.933 | 0.669 |
| 微調重排器 | MiniLM | 0.703 | 0.981 | 0.715 | 0.545 | 0.925 | 0.551 |

- PA：pairwise accuracy，同一篇文章的好版本排在 slop 版前面的比例，隨機是 0.5。QB：quality-biased nDCG@10 (+1)，同時看相關性和品質。定義見 `adr/0007`、`adr/0013`。
- MiniLM 和 Qwen3 幾乎分不出 slop，Luna 好一些。融合訓練出來的 slop 分數（TF-IDF、ModernBERT）或微調重排器之後，slop 大多會排到好版本後面；融合的代價是 nDCG@10 降約 0.02。
- 解讀 PA 要小心：slop 只有一種生成方式，控制設定下只看字數就有 0.924，訓練出來的分數也有一部分是在認 slop prompt 的例句。

## 連結

- [Notion](https://bensonchiu.notion.site/115-1-IRTM-3dee8b2dfbec80b482d0f80d07ed45d7)：會議、方向、分工
- [Google Drive](https://drive.google.com/drive/folders/185V_I5BmqbPGai_PwNCpdee-s0O3vkfT)：資料與產出（不放 git）
- 協作規範：[AGENTS.md](AGENTS.md)

## 安裝

需要 [uv](https://docs.astral.sh/uv/)。

```sh
uv sync
uv add <package>   # pyproject.toml 和 uv.lock 一起 commit
```

語料從 Drive 的 `corpus/` 下載，整個資料夾放到 `data/corpus/`；欄位與來源見裡面的 `README.md`。

## 重現

從 Drive 下載 `queries/`、`slop/` 到 `data/` 的同名資料夾，就可以從 baseline 開始跑。每支程式的選項和輸出寫在檔案開頭。

```sh
SUBSET=data/queries/subset_1000_query_ids.txt

# baseline：BM25 要先跑，其他都重排它的候選
uv run python -m deslop.eval.retrieve bm25 $SUBSET
uv run python -m deslop.eval.rerank bm25 $SUBSET       # 控制設定的候選
uv run python -m deslop.eval.rerank qwen3 $SUBSET      # 或 minilm
uv run python -m deslop.eval.rerank luna $SUBSET --kinds kw nl --shuffle 3   # 或 luna-quality；要付費，需要 OPENAI_API_KEY
uv run python -m deslop.eval.quality fast-detectgpt $SUBSET                  # 或 qualt5、wqrm

# De-Slop 方法，5-fold
uv run python -m deslop.rerank.tfidf
uv run python -m deslop.rerank.encoder
uv run python -m deslop.rerank.finetune
uv run python -m deslop.rerank.fusion qwen3 fast-detectgpt
uv run python -m deslop.rerank.fusion qwen3 "data/quality/tfidf-fold{k}.jsonl" --tuning "data/quality/tfidf-fold{k}-tuning.jsonl"
uv run python -m deslop.rerank.fusion qwen3 "data/quality/encoder-fold{k}.jsonl" --tuning "data/quality/encoder-fold{k}-tune.jsonl"
# 融合 Luna：把 qwen3 換成 luna，並加上 --suffix=-shuf3

# 評估：一個 run 的全部指標；幾個 run 跟同一個 base 的差距和 95% CI
uv run python -m deslop.eval.evaluate <run> data/queries/qrels_subset_1000.txt data/slop/versions.parquet --queries $SUBSET
uv run python -m deslop.eval.compare <base run> <run> --qrels data/queries/qrels_subset_1000.txt --versions data/slop/versions.parquet --queries $SUBSET
```

## 結構

```
src/deslop/
  corpus/    W1：抓 Wikipedia snapshot、normalize、切 passage
  queries/   W2：生成 query、標相關性
  slop/      W3：產生 slop 版與 AI 潤飾版
  eval/      W4：評估程式與 baselines
  rerank/    W5：De-Slop reranker
adr/         決定紀錄，格式與規則見 adr/template.md
tests/       uv run pytest
```
