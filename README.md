<p align="center">
  <img src="docs/assets/weave-cover.png" alt="Weave Large Relational Model" width="280" />
</p>

# Weave-8B (Research Preview v0.2)

Weave-8B is an open-weights, text-only 8B relational model (`CC-BY-NC-4.0`) based on `Qwen/Qwen3-Embedding-8B` (`Apache 2.0`).

Give it a set of texts (up to ~200 short items or ~7 long documents per 32,768-token room) and a plain-English rule, or just a few labeled example pairs. In a single forward pass, with no output tokens generated, it returns the full `N × N` matrix of calibrated relationships across the entire set.

It runs locally on one NVIDIA GPU or an Apple Silicon Mac, so private or restricted data never leaves your machine.

## Why a relational model

Most non-generative models read one text at a time (embeddings and classifiers), one pair at a time (`1 × 1` cross-encoders), or one query against a list (`1 × K` rerankers and decision models). If you want the full web of relationships across 200 items, you have to split the job into 19,900 pairwise calls or ~1,000 grouped calls. Every call sees only a small slice of the data, costs add up quickly, and answers often contradict each other if you swap `(A, B)` or shuffle the candidate list.

Weave works at `N × N`. It reads the whole set together in one forward pass and outputs the full relationship matrix at once.

That single change solves two problems at the same time. First, cost and latency stay flat as the graph gets dense: scoring all 19,900 pairs in a 200-item set takes 2.33 seconds on one B200 (about $0.004) instead of thousands of API calls. Second, the answers stay coherent across the whole set. Swapping `(A, B)` flips Weave's answer 0.28% of the time on ordering and 0.31% on stance. One-to-one matches do not collide, rankings satisfy `P(A > B) + P(B > A) = 1`, and ordering calls return a `curl_ratio` that flags when a rubric cannot be flattened onto one scale.

You can swap the plain-English rule on the same set of texts to get a completely different graph, or skip writing a rule and pass a few example pairs instead.

## Benchmarks

All v0.2 measurements below were run on one NVIDIA B200.

**Where v0.2 clearly improved over v0.1:**
- **Directed `edge` graphs:** Global `edge` F1 @ 0.50 rose from `0.33%` to `48.07%` across 21 suites (`13.1M` pairs), with direction accuracy rising from `51.74%` to `85.40%`.
- **Far fewer false matches when nothing matches:** On 67K out-of-domain null pairs, the false-positive rate @ 0.50 dropped from `25.51%` to `1.76%` (calibration error ECE `0.158 → 0.041`).
- **Large sets with distractors:** On the 200-item distractor-flooding test, full-set quality retention doubled from `33.03%` to `65.47%`.

**Important context for reading these numbers:**
- **29-suite evaluation:** We built 21 of the 29 suites ourselves, and the full 29-suite set was used during development. While the overall macro score rose `+20.89 pp` (`43.21% → 64.10%`), on the **8 public suites** the primary metric rose **5.3 points on average (median 2.3)**.
- **Role binding generalization:** Strict six-world accuracy reached `49.51%` (`101/204`) on our main role-binding suite, but was **`0.9%` (`2/220`)** on a separate cross-domain confirmation set (excluded from training, though checked during development), where edge F1 rose from `15.8%` to `38.2%` with `role_binding` on.
- **Original 20 benchmarks:** Overall performance **held steady** (`90.98 → 91.29`; v0.1 re-run on the same B200: `90.96`).

### 29 harder suites (5,475 rooms, 35.6M pairs)

Includes 21 suites we built (domain tasks, role binding, cross-verb consistency, and stress tests) and 8 public suites. All 29 suites were used during development.

| Slice | `v0.1` | `v0.2` | Δ |
|---|---:|---:|---:|
| **Overall macro (all 29 suites)** | `43.21%` | **`64.10%`** | **`+20.89 pp`** |
| **8 public suites, primary metric avg / median** | — | — | **`+5.3 / +2.3 pts`** |
| Domain verticals (8 internal suites) | `54.37%` | **`69.76%`** | `+15.39 pp` |
| Role binding & cross-verb consistency (3 internal suites) | `14.03%` | **`71.99%`** | `+57.96 pp` |
| Stress & calibration (9 internal suites) | `41.15%` | **`67.05%`** | `+25.91 pp` |
| Public & frontier (8 public + 1 internal suite, macro) | `45.08%` | **`53.47%`** | `+8.39 pp` |

| Key diagnostic | `v0.1` | `v0.2` |
|---|---:|---:|
| Global `edge` F1 @ 0.50 (21 suites, 13.1M pairs) | `0.33%` | **`48.07%`** |
| Global `edge` PR-AUC / Direction Acc | `7.85% / 51.74%` | **`50.17% / 85.40%`** |
| False-positive rate on empty sets @ 0.50 (67K null pairs) ↓ | `25.51%` | **`1.76%`** |
| Out-of-domain E-AURC / ECE ↓ | `0.0573 / 0.158` | **`0.0161 / 0.041`** |
| Distractor flood (`N = 200`, full-set quality retention) | `33.03%` | **`65.47%`** |
| Global `same` PR-AUC / ECE ↓ | `53.22% / 0.052` | **`66.58% / 0.018`** |
| Global `link` PR-AUC / Top-1 | `58.14% / 72.31%` | **`72.68% / 83.01%`** |
| Global `order` Acc / `curl_ratio` ↓ | `78.70% / 0.280` | **`85.14% / 0.162`** |
| Global `stance` Macro-F1 / ECE ↓ | `72.67% / 0.103` | **`84.46% / 0.031`** |
| Negated / paraphrased rule flip consistency | `63.86%` | **`89.71%`** |
| Cross-verb consistency / violation rate ↓ | `26.73% / 8.9%` | **`57.77% / 0.97%`** |
| Role-swap flip accuracy (`edge` vs `link`) | `0.00%` | **`31.46%`** |
| Six-world strict joint acc (main suite / confirmation set)* | `0.00%` / — | **`49.51%` / `0.9%`** |

*\*Main six-world suite: `49.51%` (`101/204`) strict joint accuracy, `79.46%` edge F1. Separate cross-domain confirmation set (excluded from training, though checked during development): `0.9%` (`2/220`) strict joint accuracy, with edge F1 rising from `15.8%` to `38.2%` with `role_binding` on.*

On the 8 public suites, primary-metric changes from `v0.1` to `v0.2` are: LegalCiteBench `+21.3` (`59.4% → 80.7%`), Evidence Inference `+9.5` (`51.6% → 61.1%`), SWE-rebench `+3.8` (`93.0% → 96.7%`), MuSiQue `+2.4` (`25.5% → 27.9%`, though macro fell `22.7% → 17.5%`), BRIGHT `+2.1` (`80.5% → 82.6%`), LIMIT `+2.1` (`7.5% → 9.5%`), FinQA `+1.5` (`44.2% → 45.7%`), and SciNLI `−0.6` (`53.0% → 52.4%`).

### Original 20 benchmarks (v0.1 suite)

Same 20 benchmarks and harness as the v0.1 release. Overall results **held steady** (`90.98` for the published `v0.1` reference, `90.96` re-run on the same B200, and `91.29` for `v0.2`).

| Verb | Benchmark | Metric | `v0.1` | `v0.2` | Δ |
|---|---|---|---:|---:|---:|
| `order` | Order consistency | 100 − A/B flip % | 99.40 | 99.72 | +0.32 |
| `stance` | Stance consistency | 100 − A/B flip % | 99.70 | 99.69 | −0.01 |
| `link` | Double-match, clean | 100 − 1:1 collision % | 100.00 | 100.00 | 0.00 |
| `stance` | Debate map: issues (200) | ARI | 99.40 | 99.35 | −0.05 |
| `stance` | Debate map: stance (200) | Structured PR-AUC | 64.00 | 63.63 | −0.37 |
| `stance` | Public debate camps (VAST) | Structured PR-AUC | 70.00 | 72.33 | +2.33 |
| `same` | Criterion switching (2 rules) | PR-AUC | 99.50 | 98.21 | −1.29 |
| `link` | Third item: link (crowded) | Acc after 1:1 assignment | 100.00 | 100.00 | 0.00 |
| `stance` | Third item: stance (crowded) | Focus acc | 95.00 | 95.00 | 0.00 |
| `link` | Blind person matching (no IDs) | F1 | 98.00 | 98.31 | +0.31 |
| `same` | Contractor deduplication | PR-AUC | 94.00 | 94.56 | +0.56 |
| `same` | Public-works specs (2-bench avg) | PR-AUC | 96.40 | 96.31 | −0.09 |
| `link` | Record linkage (3-dataset avg) | F1 | 90.20 | 90.42 | +0.22 |
| `link` | Schema matching (Valentine) | PR-AUC, two-way | 91.80 | 91.72 | −0.08 |
| `same` | Author disambiguation (S2AND) | PR-AUC | 92.40 | 93.19 | +0.79 |
| `same` | Subtopic clustering (TREC CAR) | Fine ROC-AUC | 83.80 | 84.52 | +0.72 |
| `edge` | Directed graphs (W9 + MAVEN) | Direction acc | 91.00 | 91.37 | +0.37 |
| `stance` | Policy and legal debates (SCOTUS/FOMC) | Polarity AUC | 92.40 | 92.19 | −0.21 |
| `order` | Event timelines (TORQUE) | Acc | 78.50 | 81.97 | +3.47 |
| `order` | Hidden-rule ordering (8 examples) | AUC | 84.20 | 83.22 | −0.98 |
| | **Average (20)** *(held steady)* | | **90.98** | **91.29** | **+0.31** |
| | **Consistency & mapping (first 9)** | | **91.89** | **91.99** | **+0.10** |

*Each row uses the setting defined by the benchmark (Deep mode, two-way scoring, or 1:1 assignment where noted). The plain single-pass v0.2 average is **85.60** (crowded third-item link is 5.0 raw vs 100.0 after 1:1 assignment; crowded third-item stance is 80.0 raw vs 95.0 focus accuracy).*

### Speed and consistency (200-item Debate Map, one B200)

| | `v0.1` | `v0.2` |
|---|---:|---:|
| `N × N` pairs scored | 19,900 | 19,900 |
| Warm latency, Fast (p50) | 2.29 s | 2.33 s |
| Warm latency, Deep (2 passes) | 4.36 s | 4.47 s |
| Cost per 200-item set (Fast) | ≈ $0.004 | ≈ $0.004 |
| Order A/B flip rate | 0.28% *(published: 0.60%)* | 0.28% |
| Stance A/B flip rate | 0.94% *(published: 0.30%)* | 0.31% |

### Known trade-offs and limitations

- **Benchmark caveats:** Twenty-one of the 29 new suites were built by us, and all 29 were used during development. Gains on the 8 public suites (`+5.3` pts average, `+2.3` pts median on primary metrics) are more modest than the `+20.89 pp` macro headline, and macro score on MuSiQue fell (`22.7% → 17.5%`).
- **Role binding on unseen domains:** On our main six-world suite, strict joint accuracy is `49.51%` (`101/204`) and role-swap flip accuracy is `31.46%`. On a separate cross-domain confirmation set (excluded from training, though checked during development), strict six-world accuracy drops to **`0.9%` (`2/220`)**, even though edge F1 still improves from **`15.8%` to `38.2%`** with `role_binding` on. Strict simultaneous role reversals across unfamiliar domains remain unreliable; inspect calibrated probabilities and `.review` queues on high-stakes graphs.
- **Negated edge criteria:** On negated edge rules, flip consistency stays at `89.71%`, while default `role_binding` lowers negated edge F1 from `58.85%` to `50.57%` (`84.14% → 82.48%` suite macro). Pass `role_binding=False` on negated edge criteria.
- **Crowded near-duplicate rooms:** On the third-item crowding test, raw `same` accuracy is `25%` (minimal) and `5%` (crowded); raw crowded `link` is `5%` and `100%` after 1:1 assignment (`cardinality="1:1"`). Use `cardinality=` and `.review` queues on dense sets.
- **Subtle stance polarity:** Separating issue similarity from within-issue disagreement on short or implicit posts remains challenging (`63.63` Debate Map 200 stance structured PR-AUC; SciNLI macro-F1 `52.40%` vs v0.1 `52.97%`).

## Five verbs

Every call returns a `Relation` object with calibrated probabilities, ID tracking, a `.review` queue of borderline pairs, and one-line `.refine()`. `.to_df()` uses optional `pandas` and `.to_networkx()` uses optional `networkx`; neither is installed by default.

| Verb | Question | Output | Common uses |
|---|---|---|---|
| **`same`** | Are these two items the same thing, or in the same group? | Symmetric `N × N` probabilities, clusters, `.review` queue | Company and product deduplication, grouping records under a custom rule |
| **`link`** | Which row on the left matches which row on the right? | `1:1`, `n:1`, and `n:m` matching with an explicit "no match" option | Firm/patent crosswalks, schema matching, semantic diffs between two policy drafts |
| **`order`** | Which item ranks higher under this rule? | Skew-symmetric `N × N` probabilities, global ranking, `curl_ratio` | Ranking FOMC speeches by hawkishness, ordering timelines, sorting from examples |
| **`edge`** | Does A directly cause, entail, reply to, or depend on B? | Directed graph (`A → B`), optional `is_dag=True` mutual exclusion | Causal and dependency graphs, clause edit trees, lineage/citation chains |
| **`stance`** | Do two items agree, disagree, or talk past each other? | 3-way signed graph (`support` / `oppose` / `neither`), `.camps`, `.bridges` | Mapping opposing camps in public comments or debates without a fixed claim list |

### Fast and Deep modes

One checkpoint includes two inference modes:

- `mode="fast"` (default): scores the full `N × N` matrix in one pass.
- `mode="deep"`: runs a second pass for harder multi-hop or dense problems, still without generating output tokens (~2× Fast latency).

### Directed acyclic graphs (`edge`)

Pass `is_dag=True` when the relation cannot contain mutual cycles (citations, amendments, dependency chains). On single-room `edge(..., is_dag=True, mode="fast")` calls without `examples=`, `role_binding` is enabled by default to improve directed edge separation; pass `role_binding=False` (or `--no-role-binding` in the CLI) to disable it—for example on negated edge criteria.

## Quickstart

### Install

```bash
uv add "git+https://github.com/keltokhy/weave.git"
# optional, for .to_df() and .to_networkx()
uv add pandas networkx
```

### Python

Pass `list[str]`, `list[dict]`, or a pandas / polars DataFrame directly.

```python
from weave import Weave

# Downloads Weave-8B v0.2 (~15.4 GB, CC-BY-NC-4.0).
# Auto-selects CUDA, Apple Silicon (MPS), or CPU.
w = Weave.from_pretrained("eltokh7/weave-8b-v0.2")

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

# 4. Directed acyclic dependency graph
dag = w.edge(
    clauses,
    "Clause A directly modifies or depends on Clause B",
    is_dag=True,
    mode="fast",
)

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
export WEAVE_MODEL=eltokh7/weave-8b-v0.2

# Check GPU / Apple Silicon memory, environment, and local checkpoint integrity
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

# Rank documents and print curl_ratio on stderr
weave order speeches.jsonl --on text --id speech_id -c "More hawkish about inflation"

# Directed acyclic graph (pass --no-role-binding to disable role binding)
weave edge items.txt -c "Item A directly depends on Item B" --is-dag
weave stance comments.jsonl --on body --id comment_id -c "Supports or opposes"
```

## Working with tables and larger sets

- **ID-preserving outputs:** Pass lists, dicts, or DataFrames with `on=` and `id=`. Look up any pair with `res.at(a, b)`, change the threshold without re-running inference via `res.select(precision=0.98)`, and join results back onto your rows with `.to_df(how="matched"|"left"|"outer")`.
- **Incremental indexing:** Cache a reference set with `idx = w.index(items, criterion)` and score new items as they arrive with `idx.add(new_items)`.
- **Room budgets:** On CUDA GPUs with `>=44 GiB` VRAM, Weave defaults to `32,768`-token rooms; smaller GPUs, Apple Silicon (`mps`), and CPU default to `16,000` tokens. A `32,768`-token room fits up to ~200 short texts (~110 words each) or ~7 long (2,000-token) documents per pass. Override with `max_native_tokens=`.
- **Scaling past one room (`strategy=`):**
  - `strategy="auto"` (default): single pass when everything fits in one room. Otherwise, for `same`, `order`, `edge`, and `stance`, overlapping `exact` tiling up to 600 items, then `interlaced` (or `blocking` when shortlisted); for `link`, `exact` tiling up to 400 combined (left + right) rows, then `blocking`.
  - `strategy="exact"`: overlapping rooms for 100% pair coverage without relying on embeddings.
  - `strategy="interlaced"`: shuffled overlapping rooms for global rankings across large corpora.
  - `strategy="blocking"`: candidate shortlisting for very large datasets.

## Hardware requirements

- **Weights:** ~15.4 GB in BF16 (`eltokh7/weave-8b-v0.2`, `CC-BY-NC-4.0`), loaded directly with `Weave.from_pretrained(...)`.
- **NVIDIA GPU:** 24 GB+ VRAM recommended for BF16 weights + activations (pure PyTorch; no custom CUDA build step). GPUs with `>=44 GiB` VRAM use 32,768-token rooms by default.
- **Apple Silicon Mac:** Runs on `mps` with 16,000-token rooms by default (32 GB+ unified memory recommended).

## Further reading

- [Examples](examples/): five runnable scripts covering all five verbs (`same`, `link`, `order`, `edge`, `stance`).
- [Model Card](MODEL_CARD.md): summary of results, scope, and limitations.

## Tests

```bash
uv run --extra dev pytest -q
```

## License

- **Code and model weights (`github.com/keltokhy/weave`, `eltokh7/weave-8b-v0.2`):** [Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)](https://creativecommons.org/licenses/by-nc/4.0/), free for academic, personal, and non-commercial research and evaluation; see [LICENSE](LICENSE). Commercial use, hosted commercial serving, or commercial distillation requires a separate license.
- **Base model:** Based on `Qwen/Qwen3-Embedding-8B` (Apache 2.0, modified). For commercial licensing, reach out.
