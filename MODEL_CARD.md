---
license: cc-by-nc-4.0
language:
  - en
base_model: Qwen/Qwen3-Embedding-8B
tags:
  - relational-model
  - system-1
  - set-to-graph
  - entity-resolution
  - record-linkage
  - stance-detection
  - ranking
  - research-preview
---

<p align="center">
  <img src="docs/assets/weave-cover.png" alt="Weave Large Relational Model" width="280" />
</p>

# Weave-8B (Research Preview v0.2)

Weave-8B is an open-weights, text-only 8B relational model (`CC-BY-NC-4.0`) based on `Qwen/Qwen3-Embedding-8B` (`Apache 2.0`).

Give it a set of texts (up to ~200 short items or ~7 long documents per 32,768-token room) and a plain-English rule, or just a few labeled example pairs. In a single forward pass, with no output tokens generated, it returns the full `N × N` matrix of calibrated relationships across the entire set.

It ships as a ~15.4 GB BF16 checkpoint and runs locally on one NVIDIA GPU or an Apple Silicon Mac, so private or restricted data never leaves your machine.

## Why a relational model

Most non-generative models read one text at a time (embeddings and classifiers), one pair at a time (`1 × 1` cross-encoders), or one query against a list (`1 × K` rerankers and decision models). If you want the full web of relationships across 200 items, you have to split the job into 19,900 pairwise calls or ~1,000 grouped calls. Every call sees only a small slice of the data, costs add up quickly, and answers often contradict each other if you swap `(A, B)` or shuffle the candidate list.

Weave works at `N × N`. It reads the whole set together in one forward pass and outputs the full relationship matrix at once.

That single change solves two problems at the same time. First, cost and latency stay flat as the graph gets dense: scoring all 19,900 pairs in a 200-item set takes 2.33 seconds on one B200 (about $0.004) instead of thousands of API calls. Second, the answers stay coherent across the whole set. Swapping `(A, B)` flips Weave's answer 0.28% of the time on ordering and 0.31% on stance. One-to-one matches do not collide, rankings satisfy `P(A > B) + P(B > A) = 1`, and ordering calls return a `curl_ratio` that flags when a rubric cannot be flattened onto one scale.

You can swap the plain-English rule on the same set of texts to get a completely different graph, or skip writing a rule and pass a few example pairs instead.

## Benchmarks

All v0.2 measurements below were run on one NVIDIA B200.

**Main gains over v0.1:** directed `edge` graphs (`0.33% → 48.07%` global F1 across 21 suites; direction accuracy `51.74% → 85.40%`), far fewer false matches when nothing matches (`25.51% → 1.76%` false-positive rate on 67K OOD null pairs), and large sets with distractors (`33.03% → 65.47%` full-set quality retention at 200 items).

**Important context:**
- **29-suite benchmark:** We built 21 of the 29 suites ourselves, and the full set was used during development. Across all 29 suites, macro score rose `+20.89 pp` (`43.21% → 64.10%`); on the **8 public suites**, the primary metric rose **5.3 points on average (median 2.3)**.
- **Role binding generalization:** Strict six-world accuracy reached `49.51%` (`101/204`) on our main suite, but was **`0.9%` (`2/220`)** on a separate cross-domain confirmation set (excluded from training, though checked during development), where edge F1 rose from `15.8%` to `38.2%` with `role_binding` on.
- **Original 20 benchmarks:** Overall scores **held steady** (`90.98 → 91.29`; v0.1 re-run on the same B200: `90.96`).

### 29 harder suites (5,475 rooms, 35.6M pairs)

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
| Cross-verb consistency / violation rate ↓ | `26.73% / 8.9%` | **`57.77% / 0.97%`** |
| Role-swap flip accuracy (`edge` vs `link`) | `0.00%` | **`31.46%`** |
| Six-world strict joint acc (main suite / confirmation set)* | `0.00%` / — | **`49.51%` / `0.9%`** |

*\*Main six-world suite: `49.51%` (`101/204`) strict joint accuracy, `79.46%` edge F1. Separate cross-domain confirmation set (excluded from training, though checked during development): `0.9%` (`2/220`) strict joint accuracy, with edge F1 rising from `15.8%` to `38.2%` with `role_binding` on.*

### Original 20 benchmarks (v0.1 suite)

Overall performance **held steady** against `v0.1`.

| Summary | `v0.1` | `v0.2` | Δ |
|---|---:|---:|---:|
| **Average (20 benchmarks)** *(held steady)* | `90.98` | **`91.29`** | `+0.31` |
| **Consistency & mapping (first 9)** | `91.89` | **`91.99`** | `+0.10` |
| Plain single-pass 20-bench average | — | `85.60` | — |
| Debate Map 200 warm latency (Fast p50 / Deep) | `2.29 s / 4.36 s` | **`2.33 s / 4.47 s`** | `+0.04 s` |
| Order / Stance A/B flip rate | `0.28% / 0.94%` *(published: `0.60% / 0.30%`)* | **`0.28% / 0.31%`** | — |

See the [README](README.md) for the full 20-row breakdown.

## Five verbs

| Verb | Question | Output | Common uses |
|---|---|---|---|
| **`same`** | Are these two items the same thing, or in the same group? | Symmetric `N × N` probabilities, clusters, `.review` queue | Company and product deduplication, grouping records under a custom rule |
| **`link`** | Which row on the left matches which row on the right? | `1:1`, `n:1`, and `n:m` matching with an explicit "no match" option | Firm/patent crosswalks, schema matching, semantic diffs between two policy drafts |
| **`order`** | Which item ranks higher under this rule? | Skew-symmetric `N × N` probabilities, global ranking, `curl_ratio` | Ranking FOMC speeches by hawkishness, ordering timelines, sorting from examples |
| **`edge`** | Does A directly cause, entail, reply to, or depend on B? | Directed graph (`A → B`), optional `is_dag=True` | Causal and dependency graphs, clause edit trees, lineage/citation chains |
| **`stance`** | Do two items agree, disagree, or talk past each other? | 3-way signed graph (`support` / `oppose` / `neither`), `.camps`, `.bridges` | Mapping opposing camps in public comments or debates without a fixed claim list |

One checkpoint includes two inference modes: `mode="fast"` (default, 1 pass) and `mode="deep"` (2 passes, ~2× latency). For acyclic directed graphs, call `edge(..., is_dag=True, mode="fast")`; `role_binding` is enabled by default on single-room calls without `examples=`, or pass `role_binding=False` to disable it per call.

## Quickstart

```bash
uv add "git+https://github.com/keltokhy/weave.git"
# optional, for .to_df() and .to_networkx()
uv add pandas networkx
```

```python
from weave import Weave

# Auto-selects CUDA, Apple Silicon (MPS), or CPU
w = Weave.from_pretrained("eltokh7/weave-8b-v0.2")

# 1. Deduplicate or cluster records
groups = w.same(records, "Same real-world corporate entity")

# 2. 1:1 matching with explicit unmatched items
matches = w.link(left_cols, right_cols, "Same database attribute", cardinality="1:1")

# 3. Order-invariant ranking + scale consistency check
ranked = w.order(fomc_statements, "More hawkish about inflation")
print(ranked.ranking, ranked.curl_ratio)

# 4. Directed acyclic dependency graph
dag = w.edge(
    clauses,
    "Clause A directly modifies or depends on Clause B",
    is_dag=True,
    mode="fast",
)

# 5. Signed stance graph (no predefined claim list)
graph = w.stance(comments, "Comment A supports or opposes Comment B")
print(graph.camps, graph.bridges)
```

Code, CLI, and examples: [github.com/keltokhy/weave](https://github.com/keltokhy/weave)

## Scope and limitations

- **Text-only:** `Weave-8B v0.2` does not take image, audio, or video inputs.
- **Single-pass relational scope:** Built for fast relational judgment, matching, clustering, ranking, and stance graphs, not multi-step math, code execution, or open-ended text generation.
- **Benchmark caveats:** Twenty-one of the 29 new suites were built by us, and all 29 were used during development. Gains on the 8 public suites (`+5.3` pts average, `+2.3` pts median on primary metrics) are smaller than the overall `+20.89 pp` macro gain, and macro score on MuSiQue dropped (`22.7% → 17.5%`).
- **Context budget:** Defaults to `32,768`-token rooms on CUDA GPUs with `>=44 GiB` VRAM (`16,000` tokens on smaller GPUs, Apple Silicon, and CPU), fitting up to ~`200` ~110-word records or ~`7` long (`2,000`-token) documents per room. Larger sets are tiled automatically (exact tiling up to 600 items, or 400 combined `link` rows).
- **Role binding on unseen domains:** Strict six-world accuracy is `49.51%` (`101/204`) on our main suite (`31.46%` role-swap flip accuracy), but **`0.9%` (`2/220`)** on a separate cross-domain confirmation set (excluded from training, though checked during development), where edge F1 still rises from **`15.8%` to `38.2%`** with `role_binding` on. Inspect calibrated probabilities and `.review` queues on high-stakes directed graphs.
- **Negated edge criteria:** On negated edge rules, primary flip consistency stays at `89.71%`, while default `role_binding` lowers negated edge F1 from `58.85%` to `50.57%` (`84.14% → 82.48%` suite macro). Pass `role_binding=False` on negated edge criteria.
- **Crowded near-duplicate rooms:** Raw `same` accuracy on the third-item crowding test is 25% (minimal) and 5% (crowded); crowded third-item `link` is 5% raw and 100% after 1:1 assignment (`cardinality="1:1"`). Use `cardinality=` and `.review` queues on dense high-stakes sets.
- **Subtle stance polarity:** Telling issue similarity apart from within-issue disagreement on short, implicit, or sarcastic social posts is still hard for single-pass models (Debate Map 200 stance structured PR-AUC `63.6`; SciNLI macro-F1 `52.4%` vs v0.1 `53.0%`).

## License

- **Model weights and inference code (`eltokh7/weave-8b-v0.2`, `github.com/keltokhy/weave`):** [Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)](https://creativecommons.org/licenses/by-nc/4.0/), free for academic, personal, and non-commercial research and evaluation. Commercial use, hosted commercial serving, or commercial distillation requires a separate license.
- **Base model:** Based on `Qwen/Qwen3-Embedding-8B` (Apache 2.0, modified).
