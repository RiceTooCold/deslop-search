# 0008 W4 的 baseline：排序器每類一個代表，品質訊號三個，比較時共用候選和測試題

- 狀態：已接受（2026-12-02）
- 決定者：@RiceTooCold（W4 內；比較對象影響 W5）
- 相關：0006、0007、#8、#7、#11

## 決定

排序器，每類取一個廣泛使用的模型；mini 跑得動的話再加一個較新的：

| 類別 | 模型 | 方式 |
|---|---|---|
| 字詞比對 | BM25（`bm25s`） | 檢索 |
| dense | Contriever（`facebook/contriever-msmarco`）、E5（`intfloat/e5-base-v2`） | 檢索 |
| cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` | 重排，pointwise |
| LLM reranker | `Qwen/Qwen3-Reranker-0.6B` | 重排，pointwise |
| 提示式 LLM，一般版 | `gpt-6-luna`，只問相關性 | 重排，listwise（RankGPT 式） |
| 提示式 LLM，品質版 | `gpt-6-luna`，要求同時看品質 | 重排，listwise |

品質訊號，只看段落本身、不看 query：

| 訊號 | 判斷什麼 | 出處 |
|---|---|---|
| WQRM（`Salesforce/WQRM`） | 寫作品質，0–10 分。照 model card 的建議，逐段落算再平均 | Chakrabarty et al. 2025，arXiv 2504.07532，研究 AI slop 的寫作品質 |
| Fast-DetectGPT（評分模型 `EleutherAI/gpt-neo-2.7B`） | 像不像 LLM 寫的，零樣本 | Bao et al.，ICLR 2024 |
| QualT5（`pyterrier-quality/qt5-base`） | 這段會不會對任何查詢有用。原本用在靜態剪枝：建索引前先刪掉估計沒用的段落 | Chang et al.，SIGIR 2024 |

比較規則：

- 檢索器各自從全部 passage 撈每題前 100 名。重排器一律重排同一份 BM25 前 20 名，比較時用 `--measures` 看重排深度內的指標（0006）。
- 所有排序器都在同一組測試題上報告，用 `--queries` 指定（0006）。訓練和測試怎麼切，跟 W5 一起定。
- 兩種候選設定：
  - 真實設定：候選就是 BM25 前 20 名。
  - 控制設定：BM25 前 20 名，再加上該題來源 passage 的所有版本，依 BM25 分數排進去。
- 品質訊號在控制設定的候選上，只依自己的分數排序，跟排序器用同一組品質指標比較（0007）。它們不看 query，所以沒有相關性指標。

## 理由

- 每類一個代表：RQ1 問的是現有排序器看不看得出 slop，要涵蓋各類，不用追最強。Contriever、MiniLM 跟 Cocktail（Dai et al. 2024，研究檢索器偏好 LLM 文字）用的相同，結果可以對照文獻；E5、Qwen3-Reranker 是較新的模型。
- 提示式 LLM 的一般版和品質版用同一個模型，只差 prompt，兩者的差距就只來自品質提示。品質版不是上限，W5 有機會贏，它是「直接叫 LLM 看品質」的參考點。只用 Luna：換成更強的 LLM 會不會更好不在這次範圍，需要時再補。
- pointwise 和 listwise 都有：pointwise 給每段一個分數，W5 的分數融合要用；listwise 會把原文和 slop 版並排看。
- 三個品質訊號代表三種觀點：寫作品質、AI 偵測、IR 系統既有的品質過濾。AI 偵測器可能把 AI 潤飾版也判成差的，source bias（0007）會顯示這一點。
- 重排 20 名：LLM reranker 重排 100 名太貴、太慢；主要指標是 nDCG@10，20 名夠用。
- 控制設定：slop 版本沒被 BM25 撈進前 20 名時，重排器看不到它，量到的是 BM25 而不是重排器。加上控制設定後，W3 生成 slop 時不用顧慮 BM25 撈不撈得到。
- 可行性：全部都在 mini（M4 Pro，24 GB）或 API 上試跑過。本地模型在 1,000 題的規模下，各自幾分鐘到幾小時能跑完；`gpt-6-luna` 跑 1,000 題約 US$1。
- 沒選的：
  - Binoculars：兩個 7B 模型放不進 24 GB。
  - 經 Gemini API 的 Gemma 4：免費額度每分鐘只能輸入 16k token，大模型常回 503。
  - RankZephyr：跟 GPT listwise 重疊，又是 7B。
  - 2019 年的 RoBERTa GPT-2 偵測器：太舊。

## 影響

- W5：方法的起點不限於這份名單。W5 從別的模型出發時，把那個模型的原始版本補進 baseline。
- W3：排序器最好跟生成 slop 的模型不同家族，避免偏好自家文字。本名單的 LLM 都是 GPT，生成用 Claude 或 Gemini 都沒問題。
- 重排器讀到 512 token 就截斷，BM25 撈到的段落約一半超過這個長度。slop 改在段落後半時，重排器可能讀不到，分析結果時要考慮。
- 用付費 API 的模型，正式跑之前先用小樣本確認費用。
