<div align="center">

QueryPilot

Source-aware AI orchestration for structured data, private documents, and live web research.

QueryPilot is a multi-source conversational AI system that decides
where a question should be answered from before generating the answer.

Instead of sending every prompt to a single general-purpose LLM,
QueryPilot separates three fundamentally different information problems:

structured facts → relational SQL · grounded knowledge → document
RAG · current information → web search

</div>

System at a glance

Source

Route

Retrieval / Execution

Generation

SQLite sales database

SQL

LangChain SQL agent over relational schema

Groq openai/gpt-oss-20b

Uploaded / default PDF

Document

FAISS dense retrieval → CrossEncoder reranking

Groq openai/gpt-oss-20b

Live internet

Web

DuckDuckGo search via DDGS

Groq openai/gpt-oss-20b

Voice input

Input layer

Whisper speech-to-text

Routed through the same pipeline

The important design decision is that the LLM is not treated as the
source of truth. QueryPilot first determines the appropriate source,
retrieves or executes against that source, and only then asks the model
to synthesize the response.

Why this problem

A conversational interface becomes unreliable when fundamentally
different questions are handled by the same retrieval strategy.

Consider three requests:

"What is the total revenue for the products in the North region?"

This is a database question. The answer should come from actual rows in
a relational database, not from a language model's memory.

"According to the fire-safety document, what should be done during
an emergency?"

This is a document-grounded question. The answer should be constrained
by the uploaded PDF and traceable to the relevant page.

"What are the latest developments in AI?"

This is a time-sensitive question. A static model knowledge base is not
an adequate source; the system needs live search results.

QueryPilot is designed around this distinction.

The central problem is therefore not simply "how do I call an LLM?"

It is:

"Which source should be trusted for this question, how should that
source be accessed, and how can the final answer remain grounded in
it?"

What makes QueryPilot different

1. Routing happens before generation

The system does not begin by generating an answer and then attempting to
justify it.

A lightweight intent router examines the query and selects one of three
execution paths:

Document for PDF and fire-safety/document-grounded questions

SQL for sales, revenue, customer, product, transaction, and
database questions

Web for general/current questions that require external
information

This keeps source selection explicit and makes the behavior easier to
inspect and debug.

2. Document retrieval is a two-stage pipeline

The document path is deliberately more than "embed the PDF and take the
nearest chunks."

It uses:

PDF
 │
 ▼
Page-aware extraction
 │
 ▼
Paragraph-aware chunking
 │
 ▼
MiniLM embeddings
 │
 ▼
FAISS cosine-similarity retrieval
 │
 │  top 12 candidates
 ▼
CrossEncoder reranking
 │
 │  top 4 passages
 ▼
Grounded LLM synthesis
 │
 ▼
Answer + [Page X] citations

Dense retrieval provides breadth.

The CrossEncoder then evaluates the retrieved candidates against the
actual question and narrows them to the passages most useful for
generation.

3. Retrieval is page-aware

PDF text is not stored as anonymous strings.

Each chunk retains its originating page so the generation layer can
return citations such as:

[Page 4]
[Page 9]

That makes the document path auditable instead of presenting an answer
with no indication of where it came from.

4. The RAG index is cached by document content

QueryPilot hashes the source document using SHA-256 and uses that
identity for its local RAG cache.

Conceptually:

same document
     │
     ├── same SHA-256
     │
     └── reusable FAISS index

changed document
     │
     ├── different SHA-256
     │
     └── rebuild index

This avoids rebuilding embeddings every time the application starts when
the source document has not changed.

5. SQL remains SQL

The database route does not attempt to embed the database into a vector
store.

It exposes the relational structure directly to a LangChain SQL agent,
allowing natural-language questions to become database operations over:

regions
products
customers
salespersons
sales

This preserves the strengths of relational data: joins, aggregation,
filtering, grouping, and exact numerical answers.

6. Web search is separated from document RAG

A web question is not treated as if it were another uploaded document.

The web path performs a live DuckDuckGo search, collects the returned
results, and sends those results to the LLM for synthesis.

This gives QueryPilot three distinct knowledge modes rather than one
overloaded retrieval mechanism.

Architecture at a glance

                         ┌──────────────────────────┐
                         │          USER            │
                         │   text / voice input     │
                         └────────────┬─────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │     STREAMLIT UI         │
                         │  session + conversation  │
                         └────────────┬─────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │   INTELLIGENT ROUTER      │
                         │                           │
                         │  document / SQL / web    │
                         └───────┬──────┬──────┬────┘
                                 │      │      │
                 ┌───────────────┘      │      └────────────────┐
                 ▼                      ▼                       ▼
        ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
        │  DOCUMENT PATH  │    │    SQL PATH     │    │    WEB PATH     │
        └────────┬────────┘    └────────┬────────┘    └────────┬────────┘
                 │                      │                      │
                 ▼                      ▼                      ▼
        Page-aware PDF          SQLite relational       DDGS live search
        extraction              schema                  results
                 │                      │                      │
                 ▼                      ▼                      ▼
        Paragraph-aware         LangChain SQL          Groq synthesis
        chunking                agent
                 │                      │                      │
                 ▼                      │                      │
        MiniLM embeddings               │                      │
                 │                      │                      │
                 ▼                      │                      │
        FAISS top 12                    │                      │
                 │                      │                      │
                 ▼                      │                      │
        CrossEncoder rerank             │                      │
                 │                      │                      │
                 ▼                      │                      │
        top 4 passages                  │                      │
                 └──────────────┬───────┴──────────────────────┘
                                │
                                ▼
                    ┌─────────────────────────┐
                    │   GROQ GPT-OSS-20B      │
                    │ grounded synthesis      │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │    FINAL RESPONSE       │
                    │ answer + source context │
                    └─────────────────────────┘

Execution paths

Path

Input characteristics

Core operation

Output contract

Document

PDF, fire safety, manual, policy, uploaded-document questions

Retrieve and rerank relevant passages

Grounded answer with page references

SQL

Sales, revenue, customers, products, orders, database questions

Generate and execute SQL against SQLite

Database-derived answer

Web

Current/general knowledge questions

Search the web and synthesize results

Search-grounded answer

Voice

Spoken question

Whisper transcription

Normal text query entering the router

The router intentionally gives document-specific terms priority where
appropriate, then checks strong SQL signals and metric-oriented database
questions before falling back to web search.

The document pipeline

Retrieval design

The RAG subsystem in rag_engine.py is implemented as a reusable
RAGEngine rather than being embedded directly inside the Streamlit UI.

That separation matters: retrieval, indexing, caching, and source
construction can be tested independently of the interface.

Ingestion

The PDF is processed page by page using pdfplumber.

Each page becomes a source boundary:

PDF
 ├── Page 1
 ├── Page 2
 ├── Page 3
 └── ...

Text is then divided using paragraph-aware chunking rather than blindly
slicing the document into arbitrary strings.

The current chunking configuration uses:

Parameter

Value

Target chunk size

2400 characters

Maximum chunk size

3200 characters

Overlap

450 characters

Dense retrieval candidates

12

Final reranked passages

4

The overlap preserves context when an important statement crosses a
chunk boundary.

Dense retrieval

The embedding model is:

sentence-transformers/all-MiniLM-L6-v2

It produces 384-dimensional embeddings.

Vectors are normalized before insertion into:

FAISS IndexFlatIP

With normalized vectors, inner-product search corresponds to cosine
similarity.

The first retrieval stage intentionally favors recall:

query
  │
  ▼
384-dimensional embedding
  │
  ▼
FAISS
  │
  └── top 12 candidates

CrossEncoder reranking

Dense similarity alone is not the final ranking signal.

The twelve candidates are passed through:

cross-encoder/ms-marco-MiniLM-L6-v2

The reranker evaluates the relationship between the actual query and
each candidate passage.

The final context therefore becomes:

12 dense candidates
       ↓
CrossEncoder
       ↓
4 final passages
       ↓
LLM context

This two-stage design reduces the amount of irrelevant text passed into
generation while retaining a sufficiently broad first-stage search.

Grounded generation

The document agent receives only the selected document context.

Its generation contract is intentionally restrictive:

Answer from the retrieved document context.

Cite relevant pages using [Page X].

Do not invent document facts.

If the retrieved context is insufficient, say so instead of
fabricating an answer.

The resulting flow is:

Retrieved passages
       │
       ▼
Context builder
       │
       ▼
Grounding instructions
       │
       ▼
Groq GPT-OSS-20B
       │
       ▼
Answer + page citations

The SQL path

QueryPilot currently works with a local SQLite database:

sales.db

The schema is relational and intentionally small enough to inspect while
still demonstrating multi-table reasoning.

Schema

regions
   │
   ├──────────────┐
   │              │
   ▼              ▼
customers     salespersons
   │              │
   └───────┬──────┘
           │
           ▼
         sales
           │
           ▼
       products

Tables

Table

Role

regions

Region definitions

products

Product catalogue and prices

customers

Customer records and region relationships

salespersons

Salesperson records and region relationships

sales

Transaction-level sales records

The sales table connects the relevant entities through foreign keys.

This allows questions such as:

What is the total revenue for a product?
Which region generated the most sales?
How much did a salesperson sell?
What are the sales records for a customer?

to be answered from actual database state.

The web path

When a query does not belong to the document or SQL domains, QueryPilot
falls back to live web search.

User query
    │
    ▼
DDGS
    │
    ▼
Search results
    │
    ▼
Result extraction
    │
    ▼
Groq GPT-OSS-20B
    │
    ▼
Synthesized response

The important distinction is that the web path does not pretend that
search results are permanent knowledge. It retrieves current external
information at query time and uses the model primarily as a synthesis
layer.

Voice input

Voice is treated as an input modality, not as a separate agent.

Microphone
    │
    ▼
Whisper
    │
    ▼
Transcribed question
    │
    ▼
Same intelligent router
    │
    ├── SQL
    ├── Document
    └── Web

This means a spoken database question and a typed database question
ultimately use the same execution path.

That keeps the architecture simpler and prevents duplicated business
logic.

Model responsibilities

QueryPilot deliberately separates model responsibilities.

Component

Model / technology

Responsibility

Document embeddings

all-MiniLM-L6-v2

Convert document/query text into vectors

Document reranking

ms-marco-MiniLM-L6-v2

Re-rank retrieved passages

SQL generation / reasoning

Groq openai/gpt-oss-20b

Natural-language database interaction

Document synthesis

Groq openai/gpt-oss-20b

Grounded answer generation

Web synthesis

Groq openai/gpt-oss-20b

Search-result synthesis

Voice transcription

OpenAI Whisper

Speech → text

This is intentionally not a "one model does everything" design.

Engineering decisions

Why FAISS?

For a local project with a relatively small document corpus, FAISS
provides a simple and fast vector index without introducing the
operational overhead of a hosted vector database.

The current implementation uses:

IndexFlatIP

with normalized embeddings.

This keeps the retrieval behavior deterministic and easy to understand.

Why a CrossEncoder after FAISS?

Embedding similarity is useful for candidate generation, but semantic
relevance and vector proximity are not identical.

The architecture therefore uses:

high-recall retrieval
        +
query-passage reranking

instead of relying on a single similarity calculation.

Why cache the RAG index?

Embedding a document is unnecessary work when the document has not
changed.

QueryPilot computes a SHA-256 identity for the document and uses the
resulting cache to reuse the existing index.

This makes repeated application starts substantially more practical for
local development.

Why keep SQL separate from RAG?

A database contains structured relationships and exact numerical values.

A vector database is designed for semantic retrieval.

Using RAG for SQL data would introduce unnecessary retrieval uncertainty
into operations that SQL already handles precisely.

The architecture therefore respects the information structure:

structured question → SQL
unstructured document question → RAG
current external question → Web

Observed validation during development

The project has been tested component-by-component rather than relying
only on the Streamlit interface.

Validation

Result

MiniLM embedding smoke test

384-dimensional embedding generated successfully

RAG index loading

Cached FAISS index loaded successfully

Dense retrieval

Top candidate set returned successfully

CrossEncoder reranking

Four final passages produced from retrieved candidates

Page metadata

Retrieved chunks retained source-page information

Web search path

Direct DDGS search and synthesis functioning

SQL database

Existing SQLite schema discovered and used by the SQL agent

Voice path

Whisper transcription integrated into query processing

Document switching

Uploaded documents reset active conversation state

RAG cache

Document-content-based cache implemented

These are development validations, not benchmark claims.

No synthetic accuracy percentages are reported here because the project
does not currently contain a controlled evaluation suite capable of
supporting them.

What was learned while building

Native ML runtime stability matters

The first embedding model used during development caused native
segmentation faults in the local macOS/PyTorch environment.

The embedding layer was therefore simplified to:

sentence-transformers/all-MiniLM-L6-v2

and inference was stabilized on CPU with constrained PyTorch threading.

The lesson was practical:

A theoretically stronger model is not useful if the runtime cannot
execute it reliably.

For a local engineering system, model selection includes operational
stability, not only benchmark reputation.

Retrieval quality is a pipeline property

A RAG system cannot be judged by its embedding model alone.

The final result depends on:

PDF extraction
      ↓
chunk boundaries
      ↓
embedding quality
      ↓
candidate recall
      ↓
reranking
      ↓
context construction
      ↓
generation constraints

QueryPilot therefore keeps these stages explicit rather than hiding
everything behind a single high-level retrieval call.

Grounding needs an explicit failure mode

A document agent should not answer merely because the LLM can produce
plausible text.

If the retrieved context is insufficient, the correct behavior is to
acknowledge that limitation.

That principle is reflected directly in the document-agent instructions.

Limitations

QueryPilot is a serious engineering prototype, but it is not presented
as a production enterprise platform.

1. Routing is rule-based

The current router uses explicit keyword and metric signals.

This makes the behavior transparent and fast, but it also means
ambiguous questions can still be misclassified.

A future version could use a lightweight intent classifier or structured
LLM router with confidence thresholds.

2. Document retrieval is currently single-document oriented

The application supports a default PDF and an uploaded PDF workflow.

A larger deployment would benefit from:

document registry
      ↓
document-level metadata
      ↓
multi-document retrieval
      ↓
source-aware ranking

3. Conversation memory is session-scoped

Chat history is maintained inside the Streamlit session.

It is not currently a persistent long-term memory system.

4. Web results depend on external search availability

The web path depends on live search access and therefore cannot
guarantee identical results across different times or network
conditions.

5. Local RAG models have startup cost

The embedding and reranking models are loaded locally.

This keeps document retrieval independent of a hosted embedding API, but
introduces local model startup and memory requirements.

6. The SQL database is local

The current implementation uses SQLite and is appropriate for a local
demonstration and development workflow.

A multi-user deployment would require a server-grade database and
stronger access controls.

7. No production performance benchmark is claimed

Response time depends on:

LLM availability

network latency

query complexity

local embedding/reranking cost

document size

database execution

Accordingly, this README intentionally avoids invented latency or
accuracy figures.

Repository map

The repository is intentionally small.

QueryPilot/
│
├── app.py
│   └── Streamlit application, routing, UI, agents, voice flow
│
├── rag_engine.py
│   └── PDF extraction, chunking, embeddings, FAISS retrieval,
│       CrossEncoder reranking, caching, source metadata
│
├── sql_agent.py
│   └── SQLite connection and SQL-agent construction
│
├── documents_FireSafety.pdf
│   └── Default document used by the document/RAG route
│
├── sales.db
│   └── Local SQLite database
│
├── .env.example
│   └── Environment-variable template
│
├── requirements.txt
│   └── Python dependency lock list
│
├── .gitignore
│   └── Secrets, local databases, caches, virtual environments,
│       and temporary uploaded files
│
└── README.md
    └── System documentation

Technology stack

Layer

Technology

Why it is used

Application

Python 3.11

Core implementation

Interface

Streamlit

Fast interactive conversational UI

LLM

Groq

Low-latency hosted generation

Model

openai/gpt-oss-20b

Shared reasoning/synthesis layer

Orchestration

LangChain

SQL-agent construction and tool orchestration

Database

SQLite

Local relational data store

PDF extraction

pdfplumber

Page-aware PDF text extraction

Embeddings

Sentence Transformers

Local semantic representation

Vector search

FAISS

Dense retrieval

Reranking

CrossEncoder

Query-passage relevance scoring

Web search

DDGS

Live search retrieval

Speech

Whisper

Voice transcription

Configuration

python-dotenv

Environment-variable management

Installation

Prerequisites

Python 3.11 recommended

A Groq API key

macOS/Linux/Windows environment capable of running the Python
dependencies

Internet access for Groq and web-search functionality

The RAG embedding and reranking models are downloaded locally when first
initialized.

1. Clone the repository

git clone <your-repository-url>
cd QueryPilot

2. Create the virtual environment

python3 -m venv .venv
source .venv/bin/activate

On Windows:

.venv\Scripts\activate

3. Install dependencies

pip install -r requirements.txt

4. Configure the Groq API key

Create .env in the project root:

GROQ_API_KEY=your_groq_api_key

Do not commit .env.

5. Start QueryPilot

streamlit run app.py

The application will be available through the local Streamlit address
displayed in the terminal.

Using QueryPilot

Document questions

Upload a PDF through the sidebar or use the default fire-safety
document.

Example:

What are the main causes of fire according to the document?

The system:

query
 → document route
 → FAISS top 12
 → CrossEncoder top 4
 → grounded generation
 → page-cited answer

SQL questions

Example:

What is the total revenue?

or:

Which region generated the highest sales?

The request is routed to the SQL agent, which reasons over the SQLite
schema and executes the required query.

Web questions

Example:

What are the latest developments in AI?

The request is routed to live web search rather than the document or SQL
system.

Voice questions

Use the microphone control in the interface, speak the question, and
allow Whisper to transcribe it.

The transcription then follows exactly the same router used for typed
questions.

Project contract

QueryPilot can be summarized by four rules:

1. Choose the source before answering.
2. Retrieve or execute against the chosen source.
3. Give the LLM only the context it needs.
4. Do not manufacture evidence that the source does not contain.

That contract is the architectural center of the project.

Security and repository hygiene

Secrets and machine-local artifacts should never be part of the public
repository.

The intended .gitignore includes:

.venv/
__pycache__/
*.pyc
.env
.DS_Store
*.db
uploaded_document.pdf
.rag_cache/

This prevents:

API keys from being committed

local SQLite data from being published accidentally

temporary uploaded documents from entering version control

generated vector caches from bloating the repository

Python virtual environments from being tracked

The public repository should contain the implementation and reproducible
setup, not local secrets or personal data.

Future engineering directions

The current architecture leaves several clear extension points:

Confidence-based semantic intent routing

Multi-document RAG with document-level filtering

Hybrid lexical + dense retrieval

Retrieval evaluation dataset and automated RAG metrics

Persistent conversational memory

SQL query validation and read-only database enforcement

Streaming LLM responses

Structured web-source citations

Automated test suite for router and retrieval behavior

Production database backend

Authentication and per-user document isolation

API layer for non-Streamlit clients

Observability for routing, retrieval, and generation stages

These are deliberately listed as future work rather than implying
functionality that is not currently implemented.

Design summary

QueryPilot is not intended to be another wrapper around a chatbot API.

Its main engineering idea is source-aware orchestration.

                    ┌──────────────────────┐
                    │       Question       │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Source Selection    │
                    └──────────┬───────────┘
                               │
             ┌─────────────────┼─────────────────┐
             │                 │                 │
             ▼                 ▼                 ▼
          Document            SQL              Web
             │                 │                 │
             ▼                 ▼                 ▼
       Retrieve +         Execute against    Search live
        rerank              SQLite             sources
             │                 │                 │
             └─────────────────┼─────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Grounded synthesis │
                    │   Groq GPT-OSS-20B   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │    Final response    │
                    └──────────────────────┘

The model is therefore the reasoning and synthesis layer, while the
actual source remains responsible for the underlying facts.

That separation is what makes the system useful beyond a conventional
single-agent chatbot.

<div align="center">

QueryPilot

Route intelligently. Retrieve deliberately. Answer from evidence.

</div>