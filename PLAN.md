# NexusGraph: Revised Implementation Plan

This plan revises the 12-week roadmap in [`overview.txt`](overview.txt) after a design review.
Research goals, contributions (C1–C5) and hypotheses (H1–H4) are unchanged. The changes concern
**ordering, schema gaps, evaluation validity and practicality**.

---

## 1. Decisions locked

| Decision | Choice |
|---|---|
| LLM provider | **Google Gemini** via API key (`langchain-google-genai`) |
| Neo4j | **Local Docker** (Neo4j 5.x + APOC, via `docker-compose.yml`) |
| Starting point | **Synthetic enterprise dataset + gold graph first** |
| Scope | **Full 12-week plan**, revised as below |

Gemini usage:
- Key lives in `.env` (`GOOGLE_API_KEY`) and is never committed. Only `.env.example` is tracked.
- Model names are set in config, not hard-coded. Use a fast/cheap tier for extraction and
  classification and a stronger tier for answer generation. Confirm the current model names at setup.
- All LLM calls go through one wrapper with **response caching, retry/backoff, rate limiting,
  temperature 0 and token/call counting**. This is required for reproducibility, for staying
  within API quotas, and for the cost metrics (C5).

### Working model split (development process)

| Activity | Model |
|---|---|
| Planning, design, review of approach | **Opus** |
| Implementation (writing code, tests, scaffolding) | **Sonnet** |

Each week starts with a short Opus-written plan. Sonnet subagents implement it, and the results are
checked by running the tests. This is a tooling choice for development and is separate from the Gemini
models the application itself uses.

---

## 2. Review findings and changes

### 2.1 Ordering: the dataset must come first
**Issue:** The original plan builds the benchmark in weeks 9–10, but ingestion, extraction, entity
resolution and every baseline need it to be developed and tested.
**Change:** The synthetic world, gold graph and benchmark questions move to **weeks 1–2**. An
evaluation harness exists from **week 6**, so every later component is measured as it is built.

### 2.2 Gold truth must not come from an LLM
**Issue:** If Gemini both generates the "facts" and later extracts them, errors in generation become
silent errors in the gold standard.
**Change:**
1. Generate the **world as structured data in Python** (seeded and deterministic). This is the gold graph.
2. Render documents *from* those facts (templates, plus Gemini for natural prose).
3. Check that each generated document still contains its required facts, and regenerate it if not.
4. Generate benchmark questions **from gold-graph paths**, so every question has an exact answer,
   path, evidence documents and time constraint.

### 2.3 Schema gaps
The overview's own examples need relationships that its schema doesn't define. Added:

| Source | Relationship | Target | Needed for |
|---|---|---|---|
| Technology / System | `DEVELOPED_BY` | Team | Motivating example in problem statement |
| Employee | `MANAGES` | Project | "Who manages Project X?" |
| Team | `PART_OF` | Department | Org structure / aggregation |
| Employee | `REPORTS_TO` | Employee | Org hierarchy |
| Decision | `INFLUENCED_BY` | Policy | Cross-document benchmark category |
| Policy | `SUPERSEDES` | Policy | Policy versioning (C3) |
| Chunk | `MENTIONS` | *any entity* | Original limited it to 3 entity types |

Also:
- **Uniqueness constraints for every node type.** The original example MERGEs `Technology` by name only.
- Every node and edge carries `tenant_id` and `access_level` **from the start**, not added in week 11.

### 2.4 Temporal modelling
**Issue:** `MERGE (e)-[:WORKS_ON]->(p)` merges all assignments into one edge, which loses history.
**Change:**
- Time-varying relationships use `valid_from` / `valid_to`. The MERGE key includes `valid_from`,
  so a past assignment and a current one exist as separate edges.
- Define "as-of" query semantics: a relationship is valid at time *t* if
  `valid_from ≤ t < valid_to`, where a null `valid_to` means "still current".
- Define a **conflict-resolution rule** for contradictory documents (newer effective date wins,
  then source authority). The overview asks for conflicting information but doesn't say how to resolve it.

### 2.5 How graph retrieval produces Cypher
**Issue:** The overview doesn't say how a question becomes a Cypher query.
**Change:**
- **Primary:** entity linking, then parameterised **template / bounded path queries** (max 3 hops). This is predictable, safe and measurable.
- **Optional (later experiment):** LLM-generated Cypher, run through a **read-only** session and
  validated against the schema before execution.
- Access filters (`tenant_id`, `access_level`) are applied **inside the Cypher / vector query**,
  never only in the prompt.

### 2.6 Evaluation validity
- **Measure extraction and entity resolution** against the gold graph (entity and relation P/R/F1,
  merge precision). Graph quality limits every graph-based result, and the overview never measures it.
- **Measure the query classifier** (accuracy per category) against a simple rule-based baseline.
- Tune the scoring weights (α, β, γ, δ) and thresholds on **dev only**. Run the test set once per final configuration.
- **LLM-as-judge bias:** using Gemini both to answer and to judge is a known bias. Rely primarily on
  deterministic metrics (EM/F1, Recall@K, GEPA, ERE, citation checks against gold evidence), and
  manually verify a sample of answers.
- **Budget:** about 500 questions × 5 systems × 6 ablations × several trials means many API calls. The cache
  plus the dev/test split keep this manageable. Record cost per run.

### 2.7 Scope control
- **External datasets:** the overview lists five, which is too many for 12 weeks. Primary: the synthetic benchmark.
  Secondary (week 11, optional): **one** external check, either a HotpotQA subset (multi-hop
  generalisation) or a small Enron sample (realism). DocRED only if extraction needs a separate benchmark.
- **Parsing:** synthetic documents are generated in known formats, so start with lightweight parsers
  (PyMuPDF, python-docx, markdown/HTML). Add Docling only if real-world documents need it.
- **UI:** a minimal React app (chat, sources, graph explorer). It is not the research contribution.
- **Buffer:** week 12 includes slack. Paper sections (related work, method) are drafted continuously, not only at the end.

---

## 3. Revised 12-week schedule

Each week ends with **tests passing** and a short note in `experiments/` where results exist.

| Week | Work | Deliverable / exit criterion |
|---|---|---|
| **1** | Repo scaffold, `docker-compose.yml` (Neo4j + APOC), config and `.env.example`, Gemini wrapper (cache, retry, rate limiting, usage logging). Schema constraints and indexes. **Synthetic world generator** (seeded): employees, departments, teams, projects, technologies, systems, policies, meetings, decisions, risks, vendors, plus temporal changes, aliases and access levels. | `make up` starts Neo4j; gold graph generated deterministically and loadable into Neo4j |
| **2** | **Document generator** (reports, meeting transcripts, emails, policies, SOPs in md/txt/docx/pdf/csv) with fact verification. **Benchmark generator**: single-hop, multi-hop, cross-document, temporal, aggregation; with answers, paths, evidence docs and permissions. Dev/test split. | Dataset v1 (~100 docs) + benchmark v1 (300–500 Qs) |
| **3** | Ingestion: loaders, parsing (keep page/section info), heading-aware chunking, embeddings, `Document`/`Chunk` storage, vector index. | All docs ingested; vector search returns chunks |
| **4** | Entity and relation extraction (Gemini structured output), validated against the schema. Provenance, temporal and access properties on every edge. | Extracted graph; **extraction P/R/F1 vs gold** |
| **5** | Entity resolution (exact ID, normalised name, embedding, context, LLM check for ambiguous cases). Idempotent graph builder. | **Resolution metrics vs gold**; knowledge graph v1 |
| **6** | **B1** vector RAG, **B2** graph retrieval (entity linking + template/path Cypher), answer generation with citations, access filtering. **Evaluation harness** (Recall@K, MRR, nDCG, EM/F1, citation metrics). | First B1/B2 numbers on dev |
| **7** | **B3** always-on hybrid. LangGraph workflow (state, nodes, bounded retry). Minimal FastAPI `/chat`. | B3 on dev; end-to-end API answers |
| **8** | Query analyser and classifier (LLM + rule-based baseline). **B4** adaptive router. Temporal as-of retrieval. | Classifier accuracy; B4 on dev |
| **9** | Evidence-guided expansion, scoring function `S(e)`, reranker, evidence fusion. **B5** (AEG-GraphRAG). GEPA and ERE metrics. Tune weights on dev. | B5 on dev; tuned config frozen |
| **10** | Final **test-set** runs B1–B5, the six ablations, repeated trials, latency/p95/tokens/cost. Manual verification sample. | Results tables (measured only) |
| **11** | Failure analysis. Optional external dataset check. React UI: chat, source viewer, graph explorer (Cytoscape.js), document upload. | Working demo UI |
| **12** | Paper write-up, demo, README/setup docs. **Buffer** for slippage. | Research prototype + paper draft |

---

## 4. Revised project structure (additions to overview §11)

```
backend/
  llm/                 gemini_client.py (cache, retry, rate limit, usage tracking)
  ...                  (ingestion, knowledge_graph, retrieval, orchestration,
                        generation, security, evaluation, api as in overview)
data_generation/       world_generator.py, document_generator.py,
                       question_generator.py, fact_verifier.py
datasets/              raw/, processed/, benchmark/{dev,test}/, gold_graph/
experiments/           configs/, runs/, results/
tests/
docker-compose.yml
pyproject.toml
.env.example
```

---

## 5. Open questions (do not block week 1)

1. **Embeddings:** local BGE (`bge-base-en-v1.5`, 768-dim; needs PyTorch, which is a large install) **or**
   Gemini embeddings (no local model, but another API dependency and quota). Recommendation:
   **BGE local**, because it is free, deterministic and gives the same embedder for all baselines.
2. **Python tooling:** `uv` (recommended) or `pip` + `venv`.
3. **Python version:** 3.11 or 3.12 recommended.

---

## 6. Execution notes (added during week 6)

**LLM budget is the binding constraint.** Both API keys are free tier. Measured limits: Gemini `gemini-3.5-flash-lite`
500 requests/day (extraction, prose rewriting); Gemini `gemini-3.5-flash` only 20/day; Groq `gpt-oss-120b`
1000 requests/day and 8000 tokens/minute. Consequences:

- Answer generation for **all systems uses one model (Groq `gpt-oss-120b`)**, keeping retrieval the only variable.
- Retrieval metrics (evidence recall, hit, MRR, nDCG, edge recall) need no LLM, so they are computed on the whole split.
- Answer metrics are run on a **stratified sample** first; the runner counts uncached calls and aborts above `--max-calls`.
- The **test split stays untouched** until final evaluation (week 10). At 8000 tokens/minute the week-10 runs (5 systems,
  6 ablations, repeated trials) must be spread over several days or use shorter prompts; plan for this early.

**Benchmark bug found and fixed in week 6.** Technology-based questions had been generated for the wrong technology
(late-binding closure). Fixed with regression tests and the benchmark regenerated (498 questions). Any number computed
on the old benchmark is void.

## 7. Execution notes (added during week 8)

**Temporal as-of retrieval.** The graph holds an explicit `valid_to` on only 24 of 3,311 edges (transition emails), so a
plain as-of filter kept relationships that had ended. Documents do carry a signal: each edge has a first and last
observation date, and later documents list the entity's other relationships but omit the ended one. Rule: for
`WORKS_ON/USES/MEMBER_OF/MANAGES/OWNS` edges with no `valid_to`, if the as-of date is after `last_observed` and a later
snapshot exists for the same entity and relationship type, the edge is treated as ended. Event relationships (meetings,
decisions) are excluded; including them cost 9 points of cross-document edge recall. Measured on all 199 dev questions with
no LLM calls (edge precision among facts of the needed relation types): temporal 0.818 to 0.950, aggregation 0.856 to 0.976,
multi-hop 0.466 to 0.559; edge recall unchanged except temporal 0.995 to 0.992 and aggregation 0.983 to 0.977.
A second fix: when the question names an alias or code (e.g. "DV-117") the evidence now says which canonical entity it is;
without it the model abstained.

**Classifier (dev).** Templated dev questions: rule 0.990, LLM 0.980. On 38 reworded dev questions (Gemini rewrites that
keep every entity and date): rule 0.711, LLM 0.947. The rules were written after seeing the question templates, so the
templated number flatters them; the reworded set (small, n=38) is the fairer comparison. Reworded questions drift a little
in meaning in places ("team developing X"), so treat it as a robustness probe, not a second benchmark.

**Routing.** All five dev categories are about structure in the graph, so the route map sends four of them to graph only
and cross-document to hybrid. This benchmark has no pure text-lookup questions, so it cannot show when vector retrieval
should win; B4's saving is therefore specific to this question mix.

**Dev results, 40 questions (8 per category), same Groq model, current retrieval code:**

| | F1 | EM | Citation coverage | Prompt tokens (est.) |
|---|---|---|---|---|
| B1 vector | 0.550 | 0.45 | 0.646 | ~1667 |
| B2 graph | 0.809 | 0.75 | 0.912 | 419 |
| B3 hybrid | 0.857 | 0.75 | 0.873 | 1144 |
| B4 adaptive (LLM classifier) | 0.838 | 0.78 | 0.923 | 521 |

B4 is within one question of B3 at about 45% of its prompt size. On 199 dev questions retrieval is the same (evidence
recall 0.980 for B3 and B4). n=40, so differences under about 0.05 F1 are noise.

**Quota.** Gemini flash-lite also has a 15 requests/minute limit; the client now paces to 13/min. The LLM classifier
silently fell back to rules for 21 questions when two jobs overlapped; the evaluation now counts fallbacks and warns.

## 8. Execution notes (added during week 9)

**B5 (AEG-GraphRAG)** = the week 8 router plus evidence-guided expansion and scored fusion (`backend/retrieval/aeg.py`).
Traversal is guided hop by hop: every candidate fact gets `S(e) = aV + bG + cC + dT` (V: cosine of the question to the
fact's source chunks; G: mean over the path of confidence x relation relevance, as in the design doc; C: confidence raised by
support count; T: confirmed at or after the as-of date). Facts below tau are neither kept nor expanded from, and a leg that
doubles back along the same relation is excluded outright. For hybrid questions, chunks are pooled from vector search and from
chunks that back the kept facts, then ranked by similarity plus a small bonus for backing a kept fact. New metrics: **GEPA**
(share of expected evidence edges retrieved; equals edge recall), **path exact** (all expected edges retrieved) and **ERE**
(relevant retrieved items / all retrieved items).

**Tuning (dev only, no LLM calls).** Grid over 8 settings of (alpha, beta, gamma, delta, tau) on the 199 dev questions. Frozen:
alpha 0.20, beta 0.50, gamma 0.10, delta 0.20, tau 0.72, 40 facts, 5 fused chunks. Setting alpha to 0 raised nothing and cut
precision to 0.81, so the vector term does help. The threshold is a precision/recall trade: tau 0.73 to 0.76 raised precision
to 0.93 but cost 4 to 6 points of recall.
A first fusion that used only fact-supporting chunks lost cross-document evidence (recall 0.82 vs 0.93) and answer F1 there;
pooling vector and supporting chunks fixed it.

**Retrieval on all 199 dev questions (edge metrics over graph facts of the needed relation types):**

| | edge recall (GEPA) | edge precision | path exact | ERE | prompt tokens (est.) |
|---|---|---|---|---|---|
| B2 graph | 0.966 | 0.805 | 0.909 | 0.775 | 449 |
| B3 hybrid | 0.965 | 0.806 | 0.904 | 0.563 | 1164 |
| B5 | 0.966 | 0.959 | 0.909 | 0.899 | 437 |

**Ablations on dev retrieval (no LLM; each switch off alone):** no guided expansion: precision 0.806, ERE 0.783. No temporal
handling: precision 0.857, ERE 0.818 (recall 0.968). No adaptive routing: same quality, prompt 924 tokens vs 428. No reranking:
identical on these set-based metrics, because ordering only matters when the cut-off truncates or when the LLM reads the list;
its effect needs the answer-level test in week 10 (and may be nil). No entity resolution needs a graph built without it (week 10).

**Answers, 40 dev questions (8 per category), Groq `gpt-oss-120b`:**

| | F1 | EM | Citation coverage | Citation precision | Prompt tokens |
|---|---|---|---|---|---|
| B1 vector | 0.550 | 0.45 | 0.646 | | ~1667 |
| B2 graph | 0.809 | 0.75 | 0.912 | | 419 |
| B3 hybrid | 0.857 | 0.75 | 0.873 | 0.904 | 1144 |
| B4 adaptive | 0.838 | 0.78 | 0.923 | 0.963 | 521 |
| B5 AEG | 0.834 | 0.78 | 0.931 | 0.965 | 457 |

**Honest reading.** B5 does not beat B4 or B3 on answer F1 here; the differences are within one question at n=40. Its measurable
gains are in retrieval precision and ERE (0.96 / 0.90 vs 0.81 / 0.56 for B3), and in cost (about 60% smaller prompts than B3
at equal quality). H3 (guided expansion improves faithfulness) is **not supported** by this sample: citation precision moves
from 0.963 (B4) to 0.965 (B5). The weights were tuned on the same dev questions, so the retrieval gains are optimistic until
the test split is run in week 10. B5 is not yet wired into the API workflow.

**Scorer change.** Answers "title, 2025-06-02" and "title (2025-06-02)" now count as equal for every system (the model's date
format varied with evidence order). All systems were rescored from cache; B1 to B4 numbers moved by under 0.01.
