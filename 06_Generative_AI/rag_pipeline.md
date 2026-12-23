# RAG Pipeline (Modern LCEL)

**Retrieval-Augmented Generation (RAG)** grounds an LLM's response in retrieved external documents, reducing hallucinations, enabling citations, and keeping answers up to date without retraining the model.

> **Package & Version Compatibility (LangChain v1.0+)**
> - Core LCEL primitives: `langchain-core` (`ChatPromptTemplate`, `RunnablePassthrough`, `RunnableLambda`, `RunnableParallel`, `StrOutputParser`)
> - Text splitting: `langchain-text-splitters` (`RecursiveCharacterTextSplitter`)
> - Embeddings & chat model: `langchain-openai` (`OpenAIEmbeddings`, `ChatOpenAI`) or another provider package
> - Persistent vector store: `langchain-chroma` (`Chroma`)
> - **DEPRECATED / LEGACY:** Do **not** use `RetrievalQA`, `ConversationalRetrievalChain`, or `create_retrieval_chain` from legacy `langchain.chains` (moved to **`langchain-classic`** in LangChain v1.0+). Build transparent, customizable **LCEL** pipelines instead.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Indexing["Offline Indexing Pipeline"]
        A["Raw Sources (PDF/MD/Web)"] --> B["Document Loaders"]
        B --> C["Text Splitters (chunks)"]
        C --> D["Embeddings Model"]
        D --> E[("Vector Store (Chroma / FAISS / Qdrant)")]
    end

    subgraph Query["Online Query Pipeline (LCEL)"]
        Q["User Question"] --> R["Retriever (Similarity / MMR / Hybrid RRF)"]
        E --> R
        R --> F["Format Docs with [Source] Citations"]
        Q --> P["ChatPromptTemplate (Grounded Rules)"]
        F --> P
        P --> M["Chat Model (LLM)"]
        M --> O["StrOutputParser / Structured Output"]
        O --> ANS["Answer + Citations"]
    end
```

```text
[Offline]  Load -> Split -> Embed -> Index (idempotent upsert)
[Online]   Question -> Contextualize (if chat) -> Retrieve -> Format w/ Citations -> Prompt -> LLM -> Parse/Stream
```

---

## Important Syntax

| Syntax / Import | Purpose |
| :--- | :--- |
| `from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder` | Grounded RAG prompt templates (optionally with chat history) |
| `from langchain_core.output_parsers import StrOutputParser` | Convert `AIMessage` output into a plain `str` |
| `from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda` | Wire retrieved context, question, and sources through LCEL |
| `RunnableParallel({"docs": retriever, "question": RunnablePassthrough()})` | Fetch retrieved documents AND preserve raw question + source docs |
| `rag_chain.invoke(question)` | Run the complete RAG chain synchronously |
| `rag_chain.stream(question)` | Stream answer tokens incrementally for low TTFT |
| `await rag_chain.ainvoke(question)` | Run asynchronously in FastAPI or async workers |
| `llm.with_structured_output(CitedAnswer)` | Return typed answer + explicit source citation IDs (see [structured_outputs_and_tools.md](structured_outputs_and_tools.md)) |

---

## Commonly Used Methods & Functions

| Pipeline Stage | Modern API | Key Design Parameter |
| :--- | :--- | :--- |
| Load | `PyPDFLoader`, `TextLoader`, `WebBaseLoader` | Attach clean `source`, `title`, `updated_at` metadata |
| Split | `RecursiveCharacterTextSplitter` | `chunk_size=800..1200`, `chunk_overlap=100..200` |
| Embed | `OpenAIEmbeddings`, `HuggingFaceEmbeddings` | Use **one consistent model** for indexing & querying |
| Index | `Chroma(persist_directory=...)` / `Qdrant` / `FAISS` | Deterministic `ids=` for idempotent re-indexing |
| Retrieve | `store.as_retriever(...)` or hybrid BM25 + RRF | Tune `k=4..6` (or `k=20` before reranking) |
| Format | Custom `format_docs_with_citations(docs)` | Label every chunk (`[1] source=...`) so LLM cites accurately |
| Prompt | `ChatPromptTemplate.from_messages(...)` | Instruct LLM to answer **only** from context or say "I don't know" |
| Parse | `StrOutputParser()` or `.with_structured_output(...)` | Return both answer text and verified `sources` list |

---

## Syntax Examples with Expected Outputs

### 1. Minimal Modern LCEL RAG Chain (Replaces Deprecated `RetrievalQA`)

```python
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "NO RELEVANT CONTEXT FOUND."
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{idx}] Source: {source}\n{doc.page_content}")
    return "\n\n".join(blocks)


rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the user's question ONLY using the numbered context below. "
        "Cite sources inline using [1], [2], etc. "
        "If the context does not contain the answer, say you do not have enough information.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# Assuming `retriever` and `llm` are initialized:
# rag_chain = (
#     {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
#     | rag_prompt
#     | llm
#     | StrOutputParser()
# )
# answer = rag_chain.invoke("How does Chroma persist data?")
# print(answer)

# Test just the formatting step offline:
sample_docs = [
    Document(page_content="Chroma auto-persists when persist_directory is set.", metadata={"source": "vector_dbs.md"}),
    Document(page_content="Use deterministic IDs for idempotent upserts.", metadata={"source": "ingestion.md"}),
]
print(format_docs(sample_docs))
```

**Expected Output (`format_docs` deterministic; full LLM output illustrative):**
```text
[1] Source: vector_dbs.md
Chroma auto-persists when persist_directory is set.

[2] Source: ingestion.md
Use deterministic IDs for idempotent upserts.
```

Illustrative LLM answer:
```text
Chroma persists data automatically whenever you pass `persist_directory` during initialization [1].
To keep re-indexing safe without duplicates, pass deterministic IDs for idempotent upserts [2].
```

---

### 2. Returning Answer **AND** Retrieved Source Documents (Citations Preserved)

The minimal chain above discards the `Document` objects after formatting. Production UIs need both the generated answer and the raw source metadata to render clickable citation links.

```python
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough


def build_rag_with_sources_chain(retriever, llm):
    answer_chain = (
        {
            "context": itemgetter("docs") | RunnableLambda(format_docs),
            "question": itemgetter("question"),
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return (
        RunnableParallel({"docs": retriever, "question": RunnablePassthrough()})
        | RunnablePassthrough.assign(answer=answer_chain)
    )


# Usage:
# chain = build_rag_with_sources_chain(retriever, llm)
# result = chain.invoke("What replaces RetrievalQA in LangChain v1.0?")
# print("Answer:", result["answer"])
# print("Sources:", [d.metadata.get("source") for d in result["docs"]])
```

**Expected Output (illustrative — requires API key):**
```text
Answer: Use a composable LCEL RAG pipeline instead of the deprecated RetrievalQA chain [1].
Sources: ['rag_pipeline.md', 'langchain_basics.md']
```

---

### 3. Streaming RAG Responses (Low Time-to-First-Token)

Because every node in the LCEL chain supports `.stream()`, streaming tokens straight to a CLI or SSE endpoint takes one loop:

```python
def stream_rag_answer(rag_chain, question: str) -> str:
    chunks: list[str] = []
    for token in rag_chain.stream(question):
        print(token, end="", flush=True)
        chunks.append(token)
    print()  # trailing newline
    return "".join(chunks)


# Note: For `build_rag_with_sources_chain`, stream emits dicts:
# for event in chain_with_sources.stream("How does RRF work?"):
#     if "docs" in event:
#         render_sources(event["docs"])       # arrives immediately after retrieval!
#     if "answer" in event:
#         print(event["answer"], end="", flush=True)
```

**Expected Output (illustrative):**
```text
Reciprocal Rank Fusion (RRF) merges ranked lists using 1 / (k + rank) [1].
```

---

## Practical Real-World Examples

### Complete Runnable End-to-End Template (Load → Split → Embed → Index → Retrieve → Cite → Answer)

Replace `OfflineHashEmbeddings` and `DemoMockChatModel` with `OpenAIEmbeddings` and `ChatOpenAI` (lines marked below) to run against a real LLM immediately.

```python
import hashlib
import math
from typing import Any
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --- Drop-in offline fakes (swap with OpenAIEmbeddings / ChatOpenAI in prod) ---
class OfflineHashEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 32
        for w in text.lower().split():
            vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % 32] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


# 1. Load (sample raw documents)
raw_docs = [
    Document(
        page_content=(
            "Refund Policy: Customers may request a full refund within 30 days of purchase. "
            "Digital licenses that have been activated are eligible for store credit only. "
            "Enterprise invoices follow the terms listed in the signed Master Services Agreement."
        ),
        metadata={"source": "policies/refunds.md", "section": "billing"},
    ),
    Document(
        page_content=(
            "Support SLA: Standard plans receive email support within 24 business hours. "
            "Enterprise plans include 24/7 incident response with a 1-hour critical SLA."
        ),
        metadata={"source": "policies/sla.md", "section": "support"},
    ),
]

# 2. Split
splitter = RecursiveCharacterTextSplitter(chunk_size=180, chunk_overlap=30)
chunks = splitter.split_documents(raw_docs)
for i, chunk in enumerate(chunks):
    chunk.id = f"{chunk.metadata['source']}::chunk-{i}"

# 3. Embed & 4. Index
# Production swap:
#   from langchain_openai import OpenAIEmbeddings, ChatOpenAI
#   from langchain_chroma import Chroma
#   embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
#   vector_store = Chroma(collection_name="policies", embedding_function=embeddings, persist_directory="./chroma_db")
#   vector_store.add_documents(chunks, ids=[c.id for c in chunks])
#   llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OfflineHashEmbeddings()
vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.add_documents(chunks, ids=[c.id for c in chunks])

# 5. Retrieve
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# 6. Format with numbered citations
def format_with_citations(docs: list[Document]) -> str:
    if not docs:
        return "No matching documents found."
    return "\n\n".join(
        f"[{i}] ({doc.metadata.get('source', 'unknown')}) {doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )

# 7. Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a factual support assistant. Answer ONLY from the provided context. "
        "Cite sources inline as [1], [2]. If unsure, say 'I do not know based on the provided documents.'",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# 8. LLM (offline stub returning cited text; replace with ChatOpenAI)
def stub_llm(prompt_value: Any) -> AIMessage:
    context_text = prompt_value.messages[-1].content
    first_line = context_text.split("\n")[1]
    return AIMessage(content=f"Based on our policy: {first_line} [1]")

llm = RunnableLambda(stub_llm)

# 9. Parse & assemble LCEL RAG pipeline
from operator import itemgetter

rag_chain = (
    RunnableParallel({"docs": retriever, "question": RunnablePassthrough()})
    | RunnablePassthrough.assign(
        answer=(
            {"context": itemgetter("docs") | RunnableLambda(format_with_citations), "question": itemgetter("question")}
            | prompt
            | llm
            | StrOutputParser()
        )
    )
)

result = rag_chain.invoke("What is the refund window for purchases?")
print("ANSWER:", result["answer"])
print("SOURCES:", [d.metadata["source"] for d in result["docs"]])
```

**Expected Output (deterministic with stub LLM):**
```text
ANSWER: Based on our policy: [1] (policies/refunds.md) Refund Policy: Customers may request a full refund within 30 days of purchase. [1]
SOURCES: ['policies/refunds.md', 'policies/sla.md']
```

---

### Conversational RAG with History & Query Contextualization

Follow-up questions like *"What about enterprise plans?"* fail raw vector search because the pronoun/topic is missing! Always **rewrite follow-ups into standalone queries** before hitting the retriever.

```python
from operator import itemgetter
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough


# Step 1: Contextualize follow-up question into a standalone search query
contextualize_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the conversation history and the latest user question, rewrite the question "
        "into a standalone search query that can be understood without chat history. "
        "Do NOT answer the question. Return only the standalone query.",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

# Step 2: Grounded QA prompt including history
qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using ONLY the context below. Cite sources as [1], [2]. "
        "If the context is insufficient, state that clearly.\n\nContext:\n{context}",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])


def build_conversational_rag(retriever, llm):
    rewrite_chain = contextualize_prompt | llm | StrOutputParser()

    def get_search_query(inp: dict) -> str:
        # Skip an extra LLM call on the very first turn!
        if not inp.get("chat_history"):
            return inp["question"]
        return rewrite_chain.invoke(inp)

    return (
        RunnablePassthrough.assign(standalone_query=RunnableLambda(get_search_query))
        | RunnablePassthrough.assign(docs=itemgetter("standalone_query") | retriever)
        | RunnablePassthrough.assign(
            answer=(
                {
                    "context": itemgetter("docs") | RunnableLambda(format_with_citations),
                    "chat_history": itemgetter("chat_history"),
                    "question": itemgetter("question"),
                }
                | qa_prompt
                | llm
                | StrOutputParser()
            )
        )
    )


# Usage example:
# conv_rag = build_conversational_rag(retriever, llm)
# history: list[BaseMessage] = [
#     HumanMessage(content="What is the standard support SLA?"),
#     AIMessage(content="Standard plans get email support within 24 business hours [1]."),
# ]
# turn2 = conv_rag.invoke({"question": "What about enterprise?", "chat_history": history})
# print("Rewritten query:", turn2["standalone_query"])
# print("Answer:", turn2["answer"])
```

**Expected Output (illustrative — requires API key):**
```text
Rewritten query: What is the Enterprise plan support SLA?
Answer: Enterprise plans include 24/7 incident response with a 1-hour critical SLA [1].
```

---

### RAG Evaluation Checklist

Before deploying a RAG system, evaluate **retrieval** and **generation** separately on a curated golden dataset of 30–100 `(question, expected_answer, expected_sources)` triples.

| Metric | Layer | What It Measures | How to Fix Low Scores |
| :--- | :--- | :--- | :--- |
| **Context Recall** | Retrieval | Did the retriever fetch all chunks needed to answer? | Larger `k`, better chunking, hybrid BM25 + dense, multi-query expansion |
| **Context Precision** | Retrieval | Are the most relevant chunks ranked at the top (low noise)? | Add cross-encoder reranking, MMR, metadata filters, smaller chunks |
| **Faithfulness / Groundedness** | Generation | Are every claim and citation directly supported by retrieved context? | Stricter system prompt, `temperature=0`, quote verification, structured citations |
| **Answer Relevance** | Generation | Does the answer directly address what the user asked (no fluff/evasion)? | Refine prompt, handle follow-up contextualization, tune abstention rule |
| **Citation Accuracy** | End-to-end | Do inline `[1]`, `[2]` markers actually point to the chunk containing the claim? | Use structured output mapping claims → `source_id`, validate IDs in code |

```python
# Lightweight deterministic retrieval recall check (no LLM judge needed!)
def eval_retrieval_recall(
    retriever,
    eval_cases: list[dict],
) -> float:
    """Measure fraction of test cases where at least one expected source was retrieved."""
    hits = 0
    for case in eval_cases:
        retrieved_sources = {
            d.metadata.get("source") for d in retriever.invoke(case["question"])
        }
        expected = set(case["expected_sources"])
        if expected & retrieved_sources:
            hits += 1
    return hits / len(eval_cases) if eval_cases else 0.0
```

---

## Common Mistakes & Solutions

| Mistake | Why It Breaks / Hurts | Fix |
| :--- | :--- | :--- |
| ❌ Using `RetrievalQA.from_chain_type(...)` | Deprecated legacy chain moved to `langchain-classic` in LangChain v1.0+; hard to customize citations/streaming | ✅ Compose an LCEL chain (`RunnableParallel` + `ChatPromptTemplate` + `llm` + `StrOutputParser`) |
| ❌ Dropping raw `docs` before returning the response | Frontend cannot show clickable sources or verify citations | ✅ Use `RunnablePassthrough.assign(answer=...)` to return both `docs` and `answer` |
| ❌ Searching raw follow-up text like *"How much is that?"* | Embedding lacks antecedent; retriever returns unrelated docs | ✅ Contextualize follow-ups with chat history into a standalone query before retrieval |
| ❌ Always running the rewrite LLM call even on Turn 1 | Adds unnecessary latency and token cost | ✅ Short-circuit: `if not chat_history: return question` |
| ❌ High `temperature` (e.g., `0.8`) on factual RAG | Increases creative paraphrasing and ungrounded claims | ✅ Use `temperature=0` (or lowest supported) for factual grounded QA |
| ❌ Evaluating only final answers without checking retrieval | You can't tell whether the retriever missed the doc or the LLM hallucinated | ✅ Track Context Recall/Precision separately from Faithfulness/Answer Relevance |

---

## When to Use Each Method

| Scenario | Recommended RAG Pattern |
| :--- | :--- |
| Single-turn FAQ / doc search | Minimal LCEL chain with `format_with_citations` + `StrOutputParser` |
| Production app requiring clickable citations & audit trail | `RunnableParallel` + `RunnablePassthrough.assign(answer=...)` returning `{"docs", "answer"}` |
| Interactive web chat UI | `.stream()` with `build_rag_with_sources_chain` (docs arrive before tokens) |
| Multi-turn assistant with follow-ups | Conversational RAG with turn-1 bypass + query contextualization |
| Queries need dynamic tool calls, loops, or grading retrieved docs | **Agentic / self-correcting RAG** in [langgraph_basics.md](langgraph_basics.md) |
| Strict JSON answer + verified list of source IDs | Replace `StrOutputParser()` with `llm.with_structured_output(CitedAnswer)` |

---

## Practice Exercises

### Easy
1. **Citation Formatter:** Write `format_docs_numbered(docs)` that includes both `source` and `page` metadata (defaulting to `"n/a"` if missing) and returns `"NO CONTEXT"` for an empty list.

<details><summary>Solution</summary>

```python
from langchain_core.documents import Document


def format_docs_numbered(docs: list[Document]) -> str:
    if not docs:
        return "NO CONTEXT"
    lines = []
    for idx, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "n/a")
        lines.append(f"[{idx}] {src} (page {page}):\n{doc.page_content}")
    return "\n\n".join(lines)
```
</details>

### Easy
2. **Ground-Truth Recall Metric:** Run `eval_retrieval_recall()` on 3 test questions against an `InMemoryVectorStore` retriever and assert recall >= `0.66`.

<details><summary>Solution</summary>

```python
cases = [
    {"question": "refund window days", "expected_sources": ["policies/refunds.md"]},
    {"question": "enterprise SLA response", "expected_sources": ["policies/sla.md"]},
    {"question": "unknown rocket launch", "expected_sources": ["policies/space.md"]},
]
recall = eval_retrieval_recall(retriever, cases)
print(f"Recall@k: {recall:.2f}")
assert recall >= 0.66
```
</details>

### Medium
3. **Structured Citation Validator:** Define a Pydantic `CitedAnswer(answer: str, citation_ids: list[int])` model and write a validation helper that verifies every cited ID is within `1..len(docs)` and strips invalid hallucinated citations.

<details><summary>Solution</summary>

```python
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class CitedAnswer(BaseModel):
    answer: str
    citation_ids: list[int] = Field(default_factory=list)


def verify_citations(res: CitedAnswer, docs: list[Document]) -> dict:
    valid_ids = [cid for cid in res.citation_ids if 1 <= cid <= len(docs)]
    invalid_ids = [cid for cid in res.citation_ids if cid not in valid_ids]
    return {
        "answer": res.answer,
        "valid_sources": [docs[cid - 1].metadata.get("source") for cid in valid_ids],
        "dropped_invalid_ids": invalid_ids,
    }


sample = CitedAnswer(answer="30-day refund [1][9].", citation_ids=[1, 9])
print(verify_citations(sample, raw_docs[:1]))
# {'answer': '30-day refund [1][9].', 'valid_sources': ['policies/refunds.md'], 'dropped_invalid_ids': [9]}
```
</details>

### Medium
4. **Abstention Short-Circuit:** Modify the LCEL RAG chain so that when the retriever returns `[]` (e.g., below a score threshold), the LLM is **never called** and the chain immediately returns a safe fallback message.

<details><summary>Solution</summary>

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def build_safe_rag(retriever, llm, prompt):
    has_docs = RunnableBranch(
        (lambda x: len(x["docs"]) > 0, (
            {"context": lambda x: format_with_citations(x["docs"]), "question": lambda x: x["question"]}
            | prompt
            | llm
            | StrOutputParser()
        )),
        RunnableLambda(lambda _: "I don't have enough relevant documents to answer that."),
    )
    return (
        RunnableParallel({"docs": retriever, "question": RunnablePassthrough()})
        | RunnablePassthrough.assign(answer=has_docs)
    )
```
</details>

### Advanced
5. **History Window Trimming for Conversational RAG:** Write a helper `trim_history(messages: list[BaseMessage], max_turns: int = 4) -> list[BaseMessage]` that keeps only the most recent `max_turns` user/assistant pairs before passing `chat_history` into the contextualization and QA prompts so context limits are never exceeded.

<details><summary>Solution</summary>

```python
from langchain_core.messages import BaseMessage


def trim_history(messages: list[BaseMessage], max_turns: int = 4) -> list[BaseMessage]:
    if max_turns <= 0:
        return []
    max_messages = max_turns * 2
    return messages[-max_messages:]
```
</details>

### Advanced
6. **Citation-Checked MRR (Mean Reciprocal Rank):** Extend `eval_retrieval_recall` to compute MRR across a list of evaluation cases (giving `1/rank` for the first matching expected source, or `0` if absent).

<details><summary>Solution</summary>

```python
def eval_mrr(retriever, eval_cases: list[dict]) -> float:
    if not eval_cases:
        return 0.0
    total_rr = 0.0
    for case in eval_cases:
        expected = set(case["expected_sources"])
        docs = retriever.invoke(case["question"])
        rr = 0.0
        for rank, doc in enumerate(docs, start=1):
            if doc.metadata.get("source") in expected:
                rr = 1.0 / rank
                break
        total_rr += rr
    return total_rr / len(eval_cases)
```
</details>

---

## Quick Revision Summary

- Replace deprecated `RetrievalQA` (`langchain-classic`) with composable **LCEL RAG pipelines**.
- Offline pipeline: **Load → Split → Embed → Idempotently Index**. Online pipeline: **Contextualize → Retrieve → Format w/ citations → Prompt → LLM → Parse/Stream**.
- Use `RunnableParallel` + `RunnablePassthrough.assign()` to keep raw `docs` alongside the generated `answer`.
- Rewrite follow-up questions in multi-turn chat, skipping the rewrite call on Turn 1.
- Evaluate **retrieval** (Context Recall, Context Precision, MRR) separately from **generation** (Faithfulness, Answer Relevance, Citation Accuracy).

## Related Notes

- [document_loaders.md](document_loaders.md) — Loading source files into `Document` objects
- [text_splitters.md](text_splitters.md) — Splitting text with optimal chunk size and overlap
- [embeddings.md](embeddings.md) — Converting chunks and queries into dense vectors
- [vector_databases.md](vector_databases.md) — Storing and filtering chunks in Chroma, FAISS, or Qdrant
- [retrievers.md](retrievers.md) — Similarity, MMR, hybrid BM25 + RRF, and reranking
- [langgraph_basics.md](langgraph_basics.md) — Agentic and self-correcting RAG with LangGraph
- [structured_outputs_and_tools.md](structured_outputs_and_tools.md) — Structured cited answers with Pydantic v2
- [langchain_basics.md](langchain_basics.md) — LCEL runnables, prompts, and output parsing
- [llm_api_patterns.md](llm_api_patterns.md) — Streaming, timeouts, and error handling
- [rag_implementation_exercises.md](../09_Practice/rag_implementation_exercises.md) — Hands-on RAG practice
- [typing.md](../07_Python_Utilities/typing.md) — Type annotations for RAG data structures
