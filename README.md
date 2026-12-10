# NexusGraph

**An adaptive, relationship-aware enterprise knowledge retrieval and reasoning system (EnterpriseGraphRAG).**

NexusGraph is a research prototype of an enterprise knowledge assistant. It combines semantic document retrieval (vector search) with structured reasoning over a knowledge graph (Neo4j), so it can answer complex questions that span multiple documents, entities and points in time, and back every answer with traceable evidence.

> **Status:** Planning / early development. The original design is in [`overview.txt`](overview.txt) and the reviewed, revised implementation plan is in [`PLAN.md`](PLAN.md). No implementation exists yet.

---

## Motivation

Enterprise knowledge is spread across technical docs, HR policies, project reports, meeting transcripts, emails, SOPs and more. Traditional RAG retrieves chunks by semantic similarity, which struggles with questions such as:

> *"Which employees are working on projects that use the payment gateway developed by the Hyderabad engineering team, and which security policies apply to those projects?"*

Answering this requires following a chain of relationships:

```
Employee → WORKS_ON → Project → USES → Technology → DEVELOPED_BY → Team
Project  → GOVERNED_BY → Security_Policy
```

A knowledge graph captures these relationships explicitly. NexusGraph combines them with text evidence.

## Research focus: AEG-GraphRAG

The core contribution is **Adaptive Evidence-Guided GraphRAG (AEG-GraphRAG)**, a *proposed* method (not an established algorithm) that decides per question whether to use vector retrieval, graph traversal, or both.

| # | Contribution | Idea |
|---|---|---|
| C1 | Adaptive retrieval strategy | Classify the question and route it to vector, graph or hybrid retrieval |
| C2 | Evidence-guided graph expansion | Expand graph neighbourhoods only along relationships supported by retrieved evidence |
| C3 | Temporal enterprise knowledge | Model changing ownership, assignments, policies and versions with validity periods |
| C4 | Relationship-aware provenance | Link every important claim to its source documents and graph relationships |
| C5 | Quality vs. cost | Minimise unnecessary graph expansion and LLM calls |

### Hypotheses

- **H1:** Hybrid vector + graph retrieval improves multi-hop QA accuracy over vector-only RAG.
- **H2:** Adaptive retrieval reduces unnecessary retrieval operations compared with always-on graph retrieval.
- **H3:** Evidence-guided graph expansion improves answer faithfulness.
- **H4:** Temporal graph modelling improves answers to historical/current questions.

These are to be tested empirically; no results are claimed yet.

## Architecture

```
1. Enterprise Data Sources        PDF · DOCX · Emails · Wikis · Transcripts · CSV
2. Processing & Extraction        Parsing · Chunking · Entity/relation extraction · Entity resolution
3A. Vector Knowledge Base         Text chunks + embeddings
3B. Graph Knowledge Base          Entities + relationships + provenance
4. Adaptive Retrieval Engine      Query classification · Vector search · Graph traversal · Evidence ranking
5. LLM Reasoning & Generation     Context fusion · Multi-hop reasoning · Citation generation
6. Enterprise Assistant UI        Answers · Sources · Graph visualisation · Follow-ups
```

### Query routing

| Query type | Example | Strategy |
|---|---|---|
| Semantic | Explain our leave policy | Vector |
| Entity-based | Who manages Project X? | Graph |
| Multi-hop | Which teams use technology X? | Graph + Vector |
| Temporal | Who managed Project X last year? | Temporal graph + Vector |

### Retrieval workflow (LangGraph)

```
question → query_analyzer → entity_extractor → strategy_selector
        → vector_retriever / graph_retriever → evidence_expander
        → evidence_fusion → reranker → [sufficient evidence? else bounded retry]
        → answer_generator → citation_validator → answer
```

Proposed evidence score (to be validated against simpler rankers):

```
S(e) = α·V(e) + β·G(e) + γ·C(e) + δ·T(e)
```

where V = vector relevance, G = graph path relevance, C = evidence confidence, T = temporal relevance.

## Planned technology stack

| Layer | Technology |
|---|---|
| Document parsing | Docling / PyMuPDF |
| Chunking | LangChain |
| Embeddings | BGE / Sentence Transformers (e.g. `BAAI/bge-base-en-v1.5`, 768-dim) |
| LLM | Google Gemini (`langchain-google-genai`) |
| Knowledge graph + vector index | Neo4j 5.x in local Docker (Cypher, native vector index, APOC) |
| Orchestration | LangChain + LangGraph |
| Backend | FastAPI |
| Frontend | React + Cytoscape.js |
| Evaluation | RAGAS + custom pipeline |

Neo4j is used for both the graph and the vector index initially to keep chunks and entities directly connected.

## Knowledge graph schema (initial)

**Nodes:** Employee, Department, Team, Project, Document, Chunk, Technology, System, Policy, Meeting, Decision, Requirement, Risk, Vendor.

**Relationships:** `WORKS_IN`, `MEMBER_OF`, `WORKS_ON`, `OWNS`, `USES`, `DEPENDS_ON`, `GOVERNED_BY`, `HAS_REQUIREMENT`, `HAS_RISK`, `DISCUSSED_IN`, `PRODUCED`, `HAS_CHUNK`, `MENTIONS`, `AFFECTS`, `PROVIDES`.

Every extracted relationship carries provenance and temporal metadata, for example:

```
(:Employee)-[:WORKS_ON {
    confidence: 0.96,
    source_chunk_id: "chunk_102",
    source_document_id: "doc_15",
    valid_from: "2026-01-01",
    valid_to: null,
    extraction_method: "llm"
}]->(:Project)
```

Additional properties: `tenant_id`, `access_level`, `created_at`, `updated_at`. Entity resolution maps aliases (e.g. *Banking Application*, *Banking App*, *BA-101*) to a single canonical node. Entities are never merged on name similarity alone.

## Evaluation plan

**Datasets:** Enron Email, AMI Meeting Corpus, SEC EDGAR, DocRED, HotpotQA, plus a **synthetic enterprise benchmark** (≈100 employees, 10 departments, 20 teams, 30 projects, 50 technologies, 30 policies, 100 documents) with a gold-standard graph and 300–500 questions across single-hop, multi-hop, cross-document, temporal and aggregation categories.

**Baselines:**

| System | Description |
|---|---|
| B1 | Vector-only RAG |
| B2 | Graph-only retrieval |
| B3 | Always-on hybrid GraphRAG |
| B4 | Adaptive vector + graph retrieval |
| B5 | Proposed AEG-GraphRAG |

**Metrics:** Recall@K, Precision@K, MRR, nDCG@K · EM, F1, answer correctness · faithfulness, context precision/recall, citation precision/coverage · latency (avg, p95), tokens, LLM calls, graph queries, cost per query.

**Proposed project metrics:**
- **GEPA** (Graph Evidence Path Accuracy) = correct evidence edges / total expected evidence edges
- **ERE** (Evidence Retrieval Efficiency) = relevant retrieved evidence / total retrieved evidence

**Ablations:** without adaptive retrieval, evidence-guided expansion, temporal relationships, entity resolution, or reranking, compared with the full system.

## Roadmap (≈12 weeks)

Summary below; see [`PLAN.md`](PLAN.md) for the full revised plan and the reasons for each change.

| Weeks | Phase | Deliverable |
|---|---|---|
| 1–2 | Docker/Neo4j setup, Gemini client, schema, **synthetic world + gold graph, documents, benchmark questions** | Dataset + benchmark v1 |
| 3–5 | Ingestion, extraction, entity resolution, provenance/temporal/access properties | Knowledge graph + extraction metrics vs gold |
| 6–7 | B1 vector RAG, B2 graph retrieval, B3 hybrid, LangGraph workflow, evaluation harness | Baselines measured on dev |
| 8 | Query classifier (rule + LLM), adaptive router (B4), temporal as-of retrieval | B4 on dev (done) |
| 9 | Evidence-guided expansion + scoring (B5), GEPA/ERE | AEG-GraphRAG, tuned on dev (done) |
| 10 | Test-set runs, ablations, latency/cost | Experimental results |
| 11–12 | Failure analysis, React UI, paper, buffer | Research prototype + paper draft |

## Planned project structure

```
backend/
  ingestion/         document loading, parsing, chunking, embeddings
  knowledge_graph/   schema, extraction, entity resolution, graph building, provenance
  retrieval/         query analysis/classification, vector & graph retrieval, routing, expansion, fusion, reranking
  orchestration/     LangGraph state, nodes, workflow, prompts
  generation/        answer generation, citations, validation
  security/          authentication, authorization, access filtering
  evaluation/        metrics, ablations, benchmarks
  api/               FastAPI routes (documents, chat, graph)
frontend/            React app (chat, source viewer, graph explorer, uploader)
datasets/            raw, processed, benchmark, gold_graph
experiments/         per-baseline runs and results
tests/
```

## Security note

All graph and vector retrieval must enforce tenant isolation and user permissions **before** evidence reaches the LLM. Prompt instructions are not an access-control mechanism.

## Getting started

Requires Docker (Colima or Docker Desktop with `docker-compose`) and [`uv`](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # then set GOOGLE_API_KEY (never commit .env)
uv sync                       # Python 3.12 environment
make up                       # start Neo4j (browser: http://localhost:7474)
make schema                   # constraints + 768-dim vector index
make data                     # gold graph, template documents (datasets/raw), benchmark (datasets/benchmark)
make prose                    # optional: Gemini rewrites documents in natural prose (fact-checked; ~10 min first run, then cached)
make ingest                   # parse, chunk, embed (BGE) and store documents in Neo4j
make extract                  # Gemini relation extraction with provenance (resumable; free-tier quota!)
make resolve                  # entity resolution ablation + build the knowledge graph in Neo4j
uv run python -m backend.evaluation.benchmark --system b1 --split dev --retrieval-only   # free retrieval metrics (b1 vector, b2 graph)
uv run python -m backend.evaluation.benchmark --system b2 --split dev --per-category 8     # answer metrics on a stratified sample (LLM calls: Groq)
uv run python -m backend.evaluation.benchmark --system b4 --classifier llm --retrieval-only  # B4 adaptive router (rule|llm classifier)
uv run python -m backend.evaluation.classifier_eval --llm                                   # classifier accuracy vs the rule baseline
make api                      # FastAPI on http://localhost:8000 (docs at /docs)
make test                     # unit tests
uv run pytest -m integration  # needs Neo4j running and a valid Gemini key
```

## Adaptive routing (week 8)

`backend/orchestration/query_analyzer.py` classifies each question as `single_hop`, `multi_hop`, `cross_document`,
`temporal` or `aggregation` (a rule-based classifier and a cached fast-LLM classifier share one interface) and routes it:
structural questions go to graph retrieval only, cross-document questions to hybrid, and a question with no entity the
graph knows falls back to vector search. The route map was set from dev results (see `PLAN.md` section 7).
Use it from the API with `"strategy": "adaptive"`.

Temporal questions use as-of retrieval: a relationship counts at date *t* if `valid_from ≤ t < valid_to`. Documents rarely
state that an assignment ended, so for time-varying relationships with no explicit end date, a later document that lists
the entity's other relationships of that type but omits this one marks it as ended after its last confirmation.

## AEG-GraphRAG, B5 (week 9)

`backend/retrieval/aeg.py` scores graph facts with `S(e) = αV + βG + γC + δT` while it traverses, expands only from facts
above a threshold, excludes legs that double back, and fuses the facts with the chunks that back them. Run it with
`--system b5 --classifier llm`; override settings with `--aeg tau=0.7,expansion=0` (switches: `adaptive`, `expansion`,
`rerank`, `temporal`). Retrieval-only runs cost no LLM calls. Results and an honest reading are in `PLAN.md` section 8.

## API (week 7)

```bash
make api
curl -s localhost:8000/chat -H "Authorization: Bearer dev-internal" -H "Content-Type: application/json" \
  -d '{"question": "Which team owns Data Lake?", "strategy": "hybrid"}'
```

`strategy` is `vector`, `graph`, `hybrid` or `adaptive` (classify the question, then route it). The user's tenant and access level are
looked up from the bearer token on the server and can never be set from the request. The `dev-public`, `dev-internal` and
`dev-confidential` tokens are for local development only; set `API_USERS` (JSON) in `.env` to replace them.
