# 0002 文件單位是 passage：第二層 section

- 狀態：已接受（2026-11-25）
- 決定者：@RiceTooCold（W1 內）
- 相關：Notion 11/24 會議

## 決定

以第二層標題（`== X ==`）切出的 section 當一份文件，稱為 passage（IR 裡依文件結構切出的 discourse passage）。第三層以下併入所屬大節；小節標題移出內文，另存一欄給 query 生成用。導言保留成一列並標 `is_lead`，要不要當文件由下游決定。文末區塊（References、See also 等）丟棄。

## 理由

- 整篇條目時，長度本身就能預測等級（AUC 0.78），排序會變成「越長越好」；以 passage 為單位、在同長度區間內只剩 0.51（2017 資料）。
- passage 字數中位數約 330–530（依等級，2017 資料），接近 cross-encoder 能讀的長度（約 512 tokens，約 380 字）。
- 小節標題是作者寫的子主題，拿來生成較長的 query，比留在內文裡更有用。

## 影響

- W2 生成 query、W3 改寫都以 passage 為單位；文件 id 為 `{page_id}_s{k}`。
- 約 20% 的 passage 超過 800 字，字數上限另外決定；已存小節切分位置，之後要再切不用重跑。
