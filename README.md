# deslop-search

檢索時把「相關但 slop」的文件往後排，不論作者是人還是 AI。

語料是 2022-11-30（ChatGPT 公開前）的 Wikipedia snapshot，以 passage（第二層 section）為文件單位；我們把好的原文改寫成不同程度的 slop，看排序器能不能分辨，再提出能把 slop 往後推、又不犧牲相關性的 reranker。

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

語料從 Drive 的 `corpus/` 下載，整個資料夾放到 `data/corpus/`；欄位與來源見裡面的 `DATA_README.md`。

## 結構

```
src/deslop/
  corpus/    W1：抓 Wikipedia snapshot、normalize、切 passage
  queries/   W2：生成 query、建索引、標相關性
  slop/      W3：產生各種 slop 版本與 AI 潤飾版
  eval/      W4：評估程式與 baselines
  rerank/    W5：De-Slop reranker
adr/         決定紀錄，格式與規則見 adr/template.md
tests/       uv run pytest
```
