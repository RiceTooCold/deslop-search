# De-Slop Search

**Reranking retrieved documents by quality**

Search engines rank passages by relevance, so a passage that is on topic but vague, repetitive or inaccurate can rank as high as a well-written one. We call such text *slop* and ask:

- **RQ1**: Can existing rankers and quality signals distinguish slop from higher-quality versions of the same passage?
- **RQ2**: Can a reranker demote slop without reducing relevance?

Final project of Information Retrieval and Text Mining, Fall 2026, National Taiwan University.

## Test collection

- **Corpus**: English Wikipedia as of 30 November 2022, the day ChatGPT was released. 53,996 articles, split into 293,533 passages, one per section.
- **Queries**: 1,000 sampled passages with two queries each, a keyword query (`Star Trek Generations Plot`) and a natural-language one (`What is the plot of Star Trek Generations?`). The sampled passage is the relevant one.
- **Versions**: Claude Haiku 5.5 rewrites each of these passages twice.
  - *polished*: better grammar and fluency, same facts.
  - *slop*: worse on purpose, with as many as fit of the seven features of slop described by [Shaib et al. (2026)](https://doi.org/10.52202/087202-0675): density, relevance, factuality, bias, structure, coherence and tone.

The polished and the slop version come from the same model, so a ranker cannot tell them apart just by detecting AI-generated text.

## Results

1,000 keyword queries, reranking BM25's top 20. In the *control* setting all three versions are always among the candidates; in the *real* setting only those BM25 found.

- **Pairwise accuracy**: how often the original or the polished version ranks above the slop version. Chance is 0.5.
- **nDCG@10**: relevance only; all three versions count as relevant, so it drops when slop leaves the top ten.

| | Method | Control: pairwise accuracy | Control: nDCG@10 | Real: pairwise accuracy | Real: nDCG@10 |
|---|---|---:|---:|---:|---:|
| Existing rankers | BM25 | 0.691 | 0.468 | 0.688 | 0.468 |
|  | MiniLM | 0.558 | 0.589 | 0.582 | 0.508 |
|  | Qwen3-Reranker | 0.584 | 0.644 | 0.600 | 0.529 |
|  | Luna (`gpt-6-luna`) | 0.801 | 0.901 | 0.771 | 0.681 |
|  | Luna + quality prompt | 0.874 | 0.902 | 0.838 | 0.680 |
| Score fusion | Qwen3 + Fast-DetectGPT | 0.774 | 0.638 | 0.769 | 0.525 |
|  | Qwen3 + TF-IDF | 0.986 | 0.625 | 0.939 | 0.515 |
|  | Qwen3 + ModernBERT | 0.981 | 0.623 | 0.934 | 0.512 |
|  | Luna + Fast-DetectGPT | 0.874 | 0.897 | 0.831 | 0.679 |
|  | Luna + TF-IDF | 0.991 | 0.883 | 0.933 | 0.666 |
| Fine-tuning | MiniLM, fine-tuned | 0.981 | 0.703 | 0.925 | 0.545 |

- **RQ1**: Existing rankers notice slop only in part. MiniLM and Qwen3 are close to chance; Luna does better, and better still when prompted for quality.
- **RQ2**: Adding a trained slop score (TF-IDF or ModernBERT) with a small weight places slop below the good versions in most pairs and costs about 0.02 nDCG@10. Fine-tuning MiniLM improves both measures, but its relevance stays below Luna's.

**Limitations.** All slop comes from one prompt and one model, and no human rated the passages. Part of the gain is a shortcut: ranking shorter passages first already reaches 0.924 in the control setting, and the trained scores partly learn the wording of our slop prompt.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
```

## Reproducing the results

The data and the ranking runs are in the [releases](https://github.com/RiceTooCold/deslop-search/releases), not in git. Each module's docstring lists its options and outputs.

### Recompute the table

Download `deslop-experiments.tar.gz` (84 MB) and unpack it in the root of the repository. It holds the runs of every method.

```sh
tar -xzf deslop-experiments.tar.gz

QRELS=data/queries/qrels_subset_1000.txt
VERSIONS=data/slop/versions.parquet
SUBSET=data/queries/subset_1000_query_ids.txt

# every measure of one run
uv run python -m deslop.eval.evaluate data/runs/qwen3-tfidf-kw-ctrl.run $QRELS $VERSIONS --queries $SUBSET
# difference from its base reranker, with 95% confidence intervals
uv run python -m deslop.eval.compare data/runs/qwen3-kw-ctrl.run data/runs/qwen3-tfidf-kw-ctrl.run \
    --qrels $QRELS --versions $VERSIONS --queries $SUBSET
```

### Run the rankers and methods

Also unpack `deslop-corpus.tar.gz` (441 MB). New runs overwrite the files of the same name in `data/runs/`.

```sh
SUBSET=data/queries/subset_1000_query_ids.txt

# existing rankers and quality signals
uv run python -m deslop.eval.retrieve bm25 $SUBSET     # first: everything else reranks its candidates
uv run python -m deslop.eval.rerank bm25 $SUBSET       # candidates of the control setting
uv run python -m deslop.eval.rerank qwen3 $SUBSET      # or minilm
uv run python -m deslop.eval.quality fast-detectgpt $SUBSET
# paid, needs OPENAI_API_KEY; or luna-quality
uv run python -m deslop.eval.rerank luna $SUBSET --kinds kw nl --shuffle 3

# our methods, 5-fold cross-validation
uv run python -m deslop.rerank.folds
uv run python -m deslop.rerank.tfidf
uv run python -m deslop.rerank.encoder       # ModernBERT
uv run python -m deslop.rerank.finetune      # MiniLM

# score fusion; for Luna, replace qwen3 with luna and add --suffix=-shuf3
uv run python -m deslop.rerank.fusion qwen3 fast-detectgpt
uv run python -m deslop.rerank.fusion qwen3 "data/quality/tfidf-fold{k}.jsonl" --tuning "data/quality/tfidf-fold{k}-tuning.jsonl"
uv run python -m deslop.rerank.fusion qwen3 "data/quality/encoder-fold{k}.jsonl" --tuning "data/quality/encoder-fold{k}-tune.jsonl"
```

### Rebuild the data

A rebuilt collection will differ from ours: some articles are sampled at random and the model's output varies.

1. `deslop.corpus.fetch`, then `deslop.corpus.passages`: fetch the articles from the Wikipedia API and split them. Move `data/passages.parquet` to `data/corpus/`.
2. `deslop.queries.heading`, then `deslop.queries.sentence`: make the queries and qrels. Pick your own 1,000-query subset.
3. `deslop.slop.generate`: write the polished and slop versions. Paid, about US$6.5, needs `ANTHROPIC_API_KEY`.

## Structure

```
src/deslop/
  corpus/    fetch the Wikipedia snapshot, clean the wikitext, split it into passages
  queries/   make the queries and qrels
  slop/      write the polished and slop versions
  eval/      existing rankers, quality signals and evaluation
  rerank/    our methods: score fusion, slop scores, fine-tuned reranker
adr/         design decisions and their reasons (in Chinese)
tests/
```

Team conventions are in [AGENTS.md](AGENTS.md) (in Chinese).

## License

The code is under the [MIT License](LICENSE). The data in the releases is derived from English Wikipedia and licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The slop versions contain false statements on purpose; do not use them as a source of facts.
