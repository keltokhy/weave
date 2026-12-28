<p align="center">
  <img src="docs/assets/weave-cover.png" alt="Weave Large Relational Model" width="280" />
</p>

# Weave-8B (Research Preview v0.1)

Weave-8B is an open-weights 8B relational model built on `Qwen/Qwen3-Embedding-8B` (text-only, licensed under `CC-BY-NC-4.0`).

Give it a set of texts (up to ~200 short items or ~7 long documents) and a plain-English rule, or just a few labeled example pairs. In a single forward pass, with no output tokens generated, it returns the full `N × N` matrix of calibrated relationships across the entire set.

It runs locally on one NVIDIA GPU (24 GB+ VRAM) or an Apple Silicon Mac (32 GB+ unified memory), so private or restricted data never leaves your machine.

## Why a relational model

Most non-generative models read one text at a time (embeddings and classifiers), one pair at a time (`1 × 1` cross-encoders), or one query against a list (`1 × K` rerankers and decision models). If you want the full web of relationships across 200 items, you have to split the job into 19,900 pairwise calls or ~1,000 grouped calls. Every call sees only a small slice of the data, costs add up quickly, and answers often contradict each other if you swap `(A, B)` or shuffle the candidate list.

Weave works at `N × N`. Every item in the set attends to every other item in the same forward pass, and the model reads out the full relationship matrix at once.

That single change solves two problems at the same time. First, cost and latency stay flat as the graph gets dense: scoring all 19,900 pairs in a 200-item set takes about 2.2 seconds on one GPU (under half a cent) instead of thousands of API calls. Second, the answers stay coherent across the whole set. Swapping `(A, B)` flips Weave's answer 0.6% of the time on ordering and 0.3% on stance, compared to 7.2% to 66.6% for current decision models. One-to-one matches do not collide, rankings satisfy `P(A > B) + P(B > A) = 1`, and ordering calls return a `curl_ratio` that flags when a rubric cannot be flattened onto one scale.

You can swap the plain-English rule on the same set of texts to get a completely different graph, or skip writing a rule and pass a few example pairs instead.

## Benchmarks

<p align="center">
  <img src="docs/assets/eval-table.png" alt="Weave-8B v0.1 vs. System 1 Decision Models" width="760" />
</p>

<p align="center">
  <img src="docs/assets/score-vs-cost.png" alt="Weave-8B v0.1 Score vs. Cost" width="680" />
</p>

<p align="center">
  <img src="docs/assets/cost-scaling.png" alt="Weave-8B v0.1 Cost Scaling" width="680" />
</p>

## Five verbs

Every call returns a `Relation` object with calibrated probabilities, ID tracking, `.to_df()`, `.to_networkx()`, a `.review` queue of borderline pairs, and one-line `.refine()`.

| Verb | Question | Output | Common uses |
|---|---|---|---|
| **`same`** | Are these two items the same thing, or in the same group? | Symmetric `N × N` probabilities, clusters, `.review` queue | Company and product deduplication, grouping records under a custom rule |
| **`link`** | Which row on the left matches which row on the right? | `1:1`, `n:1`, and `n:m` matching with an explicit "no match" option | Firm/patent crosswalks, schema matching, semantic diffs between two policy drafts |
| **`order`** | Which item ranks higher under this rule? | Skew-symmetric `N × N` probabilities, global ranking, `curl_ratio` | Ranking FOMC speeches by hawkishness, ordering timelines, sorting from examples |
| **`edge`** | Does A directly cause, entail, reply to, or depend on B? | Directed graph (`A → B`) | Causal and dependency graphs, clause edit trees, taxonomies |
| **`stance`** | Do two items agree, disagree, or talk past each other? | 3-way signed graph (`support` / `oppose` / `neither`), `.camps`, `.bridges` | Mapping opposing camps in public comments or debates without a fixed claim list |

### Fast and Deep modes

One checkpoint includes two inference modes:

- `mode="fast"` (default): scores the full `N × N` matrix in one forward pass.
- `mode="deep"`: feeds the predicted graph back into the upper layers for a second pass on harder multi-hop or dense problems, still without generating output tokens.

## Quickstart

### Install

```bash
uv add "git+https://github.com/keltokhy/weave.git"
# or clone locally
git clone https://github.com/keltokhy/weave.git && cd weave
uv sync
```

### Python

Pass `list[str]`, `list[dict]`, or a pandas / polars DataFrame directly.

```python
from weave import Weave

# Downloads standalone BF16 weights (~14.2 GiB, CC-BY-NC-4.0)
# Auto-selects CUDA, Apple Silicon (MPS), or CPU
w = Weave.from_pretrained("eltokh7/weave-8b-v0.1")

# 1. Deduplicate or cluster records under a plain-English rule
groups = w.same(
    vendors_df,
    on="company_name",
    id="vendor_id",
    criterion="Same legal corporate entity",
    precision=0.95,
)

# 2. 1:1 record linkage with explicit unmatched rows and human-in-the-loop refinement
join = w.link(
    patents_df, firms_df, on="name", id="id",
    criterion="A parent company and its subsidiary are different firms; Inc. to LLC is the same firm.",
    cardinality="1:1",
    precision=0.95,
)
# Label a few borderline pairs from `join.review` (blank rows are ignored) and refine
join = join.refine([{"a": "P14", "b": "F09", "label": "yes"}, {"a": "P22", "b": "F31", "label": "no"}])
matched_df = join.to_df()

# 3. Rank texts on a custom rule and check whether they sit on one clean scale
ranked = w.order(fomc_statements, "More hawkish about inflation")
print(ranked.ranking[:5])   # highest -> lowest
print(ranked.curl_ratio)    # near 0 = clean 1D scale; >0.25 = rubric is multi-dimensional or contradictory

# 4. Directed dependency or causal graph (Deep 2-pass mode)
dag = w.edge(clauses, "Clause A directly modifies or depends on Clause B", mode="deep")

# 5. Map opposing camps in public comments without predefined topics
debate = w.stance(comments, "Comment A supports or opposes Comment B")
print(debate.camps)         # detected opposing camps
print(debate.bridges)       # moderate voices connecting camps

# Sort from a few labeled example pairs instead of writing a rule
sorted_items = w.order(
    listings,
    examples=[(3, 7, "yes"), (12, 1, "yes"), (40, 7, "yes")],
)
```

### Command line

The CLI checks inputs, columns, IDs, and examples before loading weights. It prints a table in a terminal or JSONL when piped, and includes `--dry-run` and `weave doctor`.

```bash
export WEAVE_MODEL=eltokh7/weave-8b-v0.1

# Check GPU / Apple Silicon memory and environment
weave doctor

# Preview room count, pair coverage, and truncations without loading weights
weave link patents.csv firms.csv --left-on assignee --right-on name \
  -c "Same legal entity" --dry-run

# Deduplicate at 95% expected precision and export borderline pairs for review
weave same vendors.csv --on company_name --id vendor_id \
  -c "Same legal entity" --precision 0.95 --review-out review.jsonl

# Re-run with labeled review rows (blank rows are skipped automatically)
weave same vendors.csv --on company_name --id vendor_id \
  -c "Same legal entity" --precision 0.95 --examples review.jsonl --hard-clamp

# Semantic 1:1 diff between two statement files
weave link march.txt may.txt -c "Same policy point, possibly reworded" --cardinality 1:1

# Rank documents and print Hodge curl_ratio on stderr
weave order speeches.jsonl --on text --id speech_id -c "More hawkish about inflation"

# Directed graph or signed stance camps
weave edge items.txt -c "Item A directly depends on Item B" --mode deep
weave stance comments.jsonl --on body --id comment_id -c "Supports or opposes"
```

## Working with tables and larger sets

- **ID-preserving outputs:** Pass lists, dicts, or DataFrames with `on=` and `id=`. Look up any pair with `res.at(a, b)`, change the threshold without re-running inference via `res.select(precision=0.98)`, and join results back onto your rows with `.to_df(how="matched"|"left"|"outer")`.
- **Incremental indexing:** Cache a reference set with `idx = w.index(items, criterion)` and score new items as they arrive with `idx.add(new_items)`.
- **Room budgets:** On `>=64 GB` CUDA GPUs, Weave defaults to `32,768`-token rooms (`16,000` tokens on smaller GPUs and Apple Silicon), fitting up to ~200 short texts (~110 words each) or ~7 long (2,000-token) documents per room.
- **Scaling past one room (`strategy=`):**
  - `strategy="auto"` (default): single pass when everything fits in one room, overlapping `exact` tiling up to 600 items, and `interlaced` or `blocking` beyond that.
  - `strategy="exact"`: overlapping rooms for 100% pair coverage without relying on embeddings.
  - `strategy="interlaced"`: shuffled overlapping rooms for global rankings across large corpora.
  - `strategy="blocking"`: candidate shortlisting for very large datasets.

## Hardware requirements

- **Weights:** Standalone merged BF16 checkpoint (~14.2 GiB, built on `Qwen/Qwen3-Embedding-8B`, `CC-BY-NC-4.0`). The loader also reads LoRA checkpoints.
- **NVIDIA GPU:** 24 GB+ VRAM (pure PyTorch with CUDA FlexAttention when available; no custom CUDA build step). GPUs with 64 GB+ VRAM use 32,768-token rooms by default.
- **Apple Silicon Mac:** Runs on `mps` (32 GB+ unified memory recommended).

## Further reading

- [Examples](examples/): five runnable scripts covering all five verbs (`same`, `link`, `order`, `edge`, `stance`).
- [Model Card](MODEL_CARD.md): checkpoint details, scope, and limitations.

## Tests

```bash
uv run --extra dev pytest -q
```

## License

- **Code and model weights (`github.com/keltokhy/weave`, `eltokh7/weave-8b-v0.1`):** [Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)](https://creativecommons.org/licenses/by-nc/4.0/), free for academic, personal, and non-commercial research and evaluation; see [LICENSE](LICENSE). Commercial use, hosted commercial serving, or commercial distillation requires a separate license.
- **Base model:** Built on `Qwen/Qwen3-Embedding-8B` (Apache 2.0, modified). For commercial licensing, reach out.
