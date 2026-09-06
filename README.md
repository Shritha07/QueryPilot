````markdown
<div align="center">

# QueryPilot

### Source-aware AI orchestration for SQL, private documents, and live web research.

QueryPilot is a multi-source conversational AI system that determines **which source should answer a query before generating the response**.

**SQL · RAG · Web · Voice**

</div>

---

## Architecture

```text
                         USER
                          │
                          ▼
                    Streamlit UI
                          │
                          ▼
                 Intelligent Router
                  /        |        \
                 /         |         \
                ▼          ▼          ▼
            Document      SQL        Web
              RAG        Agent      Search
                │          │          │
                ▼          ▼          ▼
             FAISS      SQLite      DDGS
                │          │          │
          CrossEncoder     │          │
                │          │          │
                └──────────┼──────────┘
                           ▼
                    Groq GPT-OSS-20B
                           │
                           ▼
                    Grounded Response
````

---

## Core Design

QueryPilot separates **source selection**, **retrieval or execution**, and **generation**.

| Query Type                           | Route       | Source       | Output                             |
| ------------------------------------ | ----------- | ------------ | ---------------------------------- |
| Sales / revenue / customer / product | SQL         | SQLite       | Database-derived answer            |
| PDF / document / fire-safety         | RAG         | Uploaded PDF | Grounded answer + page citations   |
| Current / general information        | Web         | DDGS         | Search-grounded response           |
| Voice question                       | Input layer | Whisper      | Transcribed query → normal routing |

The LLM is not treated as the source of truth.

The selected source provides the underlying evidence or computation, while
**Groq GPT-OSS-20B** performs reasoning and response synthesis.

---

## Query Routing

```text
User Query
    │
    ▼
Intelligent Router
    │
    ├── Document signals
    │       └── Document RAG
    │
    ├── SQL signals
    │       └── SQLite SQL Agent
    │
    └── Otherwise
            └── Live Web Search
```

Document-specific signals are prioritized where appropriate, followed by
strong SQL and database-related signals. Unmatched queries fall back to web
search.

---

## Document RAG

The document subsystem is implemented as a reusable `RAGEngine`.

```text
PDF
 │
 ▼
Page-aware extraction
 │
 ▼
Paragraph-aware chunking
 │
 ▼
all-MiniLM-L6-v2
 │
 ▼
384-dimensional embeddings
 │
 ▼
FAISS IndexFlatIP
 │
 └── Top 12 candidates
          │
          ▼
CrossEncoder
 │
 └── Top 4 passages
          │
          ▼
Context Builder
          │
          ▼
Groq GPT-OSS-20B
          │
          ▼
Answer + [Page X]
```

### Retrieval Configuration

| Parameter           |                                    Value |
| ------------------- | ---------------------------------------: |
| Embedding model     | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimension |                                      384 |
| Vector index        |                      `FAISS IndexFlatIP` |
| Dense retrieval     |                                   Top 12 |
| Reranked context    |                                    Top 4 |
| Reranker            |    `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Target chunk size   |                          2400 characters |
| Maximum chunk size  |                          3200 characters |
| Chunk overlap       |                           450 characters |
| Metadata            |                          PDF page number |

Embeddings are normalized before insertion into `IndexFlatIP`, allowing inner
product search to operate as cosine-similarity retrieval.

Each chunk retains its originating page, allowing generated answers to cite
the relevant source using `[Page X]`.

---

## RAG Cache

QueryPilot uses SHA-256 hashing to identify document content.

```text
                    PDF
                     │
                     ▼
                  SHA-256
                     │
              ┌──────┴──────┐
              │             │
          unchanged       changed
              │             │
              ▼             ▼
        Cached FAISS    Rebuild index
           index        + embeddings
```

If the source document has not changed, the existing local retrieval index can
be reused instead of rebuilding it.

---

## SQL Agent

Structured data remains structured.

QueryPilot connects the SQL route directly to SQLite rather than converting
database records into vector embeddings.

```text
Natural-language Query
          │
          ▼
    Intelligent Router
          │
          ▼
   LangChain SQL Agent
          │
          ▼
        SQLite
          │
     ┌────┼───────────────┐
     │    │               │
     ▼    ▼               ▼
 regions products      customers
     │                    │
     ▼                    ▼
 salespersons ────────── sales
          │
          ▼
    Database Answer
```

### Database Schema

| Table          | Purpose                         |
| -------------- | ------------------------------- |
| `regions`      | Region definitions              |
| `products`     | Product catalogue and prices    |
| `customers`    | Customer records                |
| `salespersons` | Salesperson records             |
| `sales`        | Transaction-level sales records |

The SQL path supports:

* joins
* aggregation
* filtering
* grouping
* sorting
* numerical calculations

---

## Web Search

Queries requiring current external information are routed to live search.

```text
User Query
    │
    ▼
   DDGS
    │
    ▼
Search Results
    │
    ▼
Result Extraction
    │
    ▼
Groq GPT-OSS-20B
    │
    ▼
Synthesized Response
```

The web route is intentionally separate from private-document RAG because
external information and private source material have different retrieval
requirements.

---

## Voice Pipeline

Voice is treated as an input modality rather than a separate agent.

```text
Microphone
    │
    ▼
  Whisper
    │
    ▼
Transcribed Text
    │
    ▼
Intelligent Router
    │
    ├── SQL
    ├── Document
    └── Web
```

---

## Grounded Generation

For document queries, the generation layer receives only the retrieved
document context.

```text
1. Answer from retrieved document context.
2. Cite relevant pages using [Page X].
3. Do not invent document facts.
4. If evidence is insufficient, acknowledge it.
```

This separates **retrieval evidence** from **LLM knowledge**.

---

## Model Responsibilities

| Component             | Technology            | Responsibility                   |
| --------------------- | --------------------- | -------------------------------- |
| Reasoning / synthesis | Groq GPT-OSS-20B      | Final response generation        |
| Document embeddings   | all-MiniLM-L6-v2      | Dense vector representation      |
| Reranking             | ms-marco-MiniLM-L6-v2 | Query-passage relevance          |
| Vector search         | FAISS                 | Candidate retrieval              |
| SQL orchestration     | LangChain             | Database reasoning and execution |
| Speech recognition    | Whisper               | Speech-to-text                   |
| Web retrieval         | DDGS                  | Live search                      |

---

## Validation

The system was validated component-by-component during development.

| Validation             | Result                           | Status |
| ---------------------- | -------------------------------- | :----: |
| MiniLM embedding       | 384-dimensional vector generated |    ✅   |
| RAG cache loading      | Existing index reused            |    ✅   |
| FAISS retrieval        | Candidate passages retrieved     |    ✅   |
| CrossEncoder reranking | 4 final passages produced        |    ✅   |
| Page metadata          | Source page retained             |    ✅   |
| SQL schema discovery   | SQLite schema accessed           |    ✅   |
| DDGS search            | Search + synthesis functioning   |    ✅   |
| Whisper integration    | Speech-to-text integrated        |    ✅   |
| Document switching     | Conversation state reset         |    ✅   |
| SHA-256 caching        | Content-based cache implemented  |    ✅   |

### Retrieval Sanity Check

| Page | Dense Score | Reranker Score |
| ---: | ----------: | -------------: |
|    1 |      0.3284 |        -7.1850 |
|   12 |      0.2818 |        -8.5011 |
|   10 |      0.3399 |        -8.7323 |
|    9 |      0.2594 |        -9.9725 |

> Development validation only; these values are not benchmark accuracy claims.

---

## Engineering Decisions

**Two-stage retrieval**
FAISS provides high-recall candidate retrieval, followed by CrossEncoder
reranking for higher-precision context selection.

**SQL instead of RAG**
Structured transactional data remains in SQLite so joins, aggregation,
filtering, and numerical operations remain exact.

**Page-aware RAG**
Document chunks retain source-page metadata, enabling `[Page X]` citations.

**Content-addressed caching**
SHA-256 document hashing allows unchanged documents to reuse their existing
FAISS index.

**Source-first generation**
The LLM synthesizes retrieved evidence or database results instead of acting
as the underlying source of truth.

---

## Technology Stack

| Layer              | Technology            |
| ------------------ | --------------------- |
| Language           | Python 3.11           |
| Interface          | Streamlit             |
| LLM                | Groq GPT-OSS-20B      |
| Orchestration      | LangChain             |
| Database           | SQLite                |
| PDF Processing     | pdfplumber            |
| Embeddings         | Sentence Transformers |
| Vector Search      | FAISS                 |
| Reranking          | CrossEncoder          |
| Web Search         | DDGS                  |
| Speech Recognition | Whisper               |

---

## Repository Structure

```text
QueryPilot/
├── app.py
├── rag_engine.py
├── sql_agent.py
├── documents_FireSafety.pdf
├── README.md
└── .gitignore
```

| File                       | Responsibility                                |
| -------------------------- | --------------------------------------------- |
| `app.py`                   | UI, routing, agents, voice flow               |
| `rag_engine.py`            | PDF processing, retrieval, reranking, caching |
| `sql_agent.py`             | SQLite and SQL agent                          |
| `documents_FireSafety.pdf` | Default RAG document                          |

---

## Security

Local and sensitive artifacts are excluded from version control:

```text
.env
.venv/
*.db
__pycache__/
.rag_cache/
uploaded_document.pdf
.DS_Store
```

---

## Limitations

| Area          | Current State                         |
| ------------- | ------------------------------------- |
| Routing       | Rule-based intent detection           |
| Documents     | Single-document workflow              |
| Memory        | Session-scoped                        |
| Database      | Local SQLite                          |
| Web           | Dependent on live search availability |
| Evaluation    | Development validation only           |
| Observability | Limited                               |

---

## Design Contract

```text
QUESTION
   ↓
SOURCE SELECTION
   ↓
RETRIEVE / EXECUTE
   ↓
GROUND
   ↓
SYNTHESIZE
   ↓
RESPOND
```

> **Route intelligently. Retrieve deliberately. Answer from evidence.**

<div align="center">

**QueryPilot**

</div>
```
