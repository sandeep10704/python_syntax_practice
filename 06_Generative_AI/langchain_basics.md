# LangChain Basics (v1.0+ Modular Architecture)

> **Topic Introduction**
>
> LangChain v1.0+ is organized into small, focused packages instead of a single monolith. Core abstractions live in `langchain-core`, provider integrations live in dedicated partner packages (`langchain-openai`, `langchain-anthropic`, etc.), modern agent helpers live in `langchain` (built on LangGraph), and legacy v0.x chains/agents are isolated in `langchain-classic`. Workflows are composed using **LCEL (LangChain Expression Language)** with the pipe operator `|`.
>
> **Package & Version Compatibility (Verified LangChain v1.0+)**
> - Python `>= 3.10`
> - `langchain >= 1.0`, `langchain-core >= 1.0`, `langchain-openai >= 1.0`
> - `langchain-community` (community loaders/tools), `langchain-text-splitters` (splitting)
> - `langchain-classic` (**legacy only** — houses deprecated v0.x chains such as `LLMChain`, `RetrievalQA`, `ConversationChain`, `AgentExecutor`)
> - Install: `pip install langchain langchain-core langchain-openai`

---

## Modular Package Map (v1.0+)

| Package | Role | Common Imports |
|---|---|---|
| `langchain-core` | Base abstractions, LCEL `Runnable`s, prompts, messages, parsers | `ChatPromptTemplate`, `StrOutputParser`, `HumanMessage`, `RunnableParallel`, `Document` |
| `langchain` | High-level orchestration, unified model init, modern agents | `init_chat_model`, `langchain.agents.create_agent` |
| `langchain-openai` | Official OpenAI integration | `ChatOpenAI`, `OpenAIEmbeddings` |
| `langchain-huggingface` | Official HuggingFace integration | `HuggingFaceEmbeddings`, `ChatHuggingFace` |
| `langchain-chroma` | Official Chroma vector store integration | `Chroma` |
| `langchain-text-splitters` | Standalone chunking/splitting utilities | `RecursiveCharacterTextSplitter`, `MarkdownHeaderTextSplitter` |
| `langchain-community` | Community/third-party integrations (loaders, tools, DBs) | `TextLoader`, `PyPDFLoader`, `WebBaseLoader` |
| **`langchain-classic`** | **Deprecated v0.x chains & agents (migration only)** | `LLMChain`, `ConversationChain`, `RetrievalQA`, `AgentExecutor` |

---

## Current vs Deprecated Table (v0.x → v1.0+)

| ❌ Deprecated v0.x Pattern | Where It Moved | ✅ Modern v1.0+ Replacement |
|---|---|---|
| `LLMChain(llm=..., prompt=...)` | `langchain_classic.chains` | `prompt \| model \| StrOutputParser()` (LCEL) |
| `ConversationChain` + `ConversationBufferMemory` | `langchain_classic.chains` | LangGraph state/checkpointer or `create_agent(..., checkpointer=...)` |
| `RetrievalQA.from_chain_type(...)` | `langchain_classic.chains` | LCEL RAG chain (`{"context": retriever, "question": RunnablePassthrough()} \| prompt \| model \| StrOutputParser()`) |
| `AgentExecutor` / `initialize_agent(...)` | `langchain_classic.agents` | `from langchain.agents import create_agent` |
| `langgraph.prebuilt.create_react_agent(...)` | Legacy prebuilt alias | `from langchain.agents import create_agent` |
| `from langchain.chat_models import ChatOpenAI` | Removed | `from langchain_openai import ChatOpenAI` or `init_chat_model("openai:gpt-4.1-mini")` |
| `from langchain.prompts import ChatPromptTemplate` | Removed | `from langchain_core.prompts import ChatPromptTemplate` |
| `from langchain.schema import HumanMessage, Document` | Removed | `from langchain_core.messages import HumanMessage` / `from langchain_core.documents import Document` |
| `from langchain.embeddings import OpenAIEmbeddings` | Removed | `from langchain_openai import OpenAIEmbeddings` |
| `from langchain.text_splitter import ...` | Removed | `from langchain_text_splitters import ...` |
| `chain.run(...)` / `chain({"x": 1})` | Deprecated | `chain.invoke({"x": 1})` |

---

## Important Syntax

| Task | Modern Syntax | Notes |
|---|---|---|
| Unified model init | `init_chat_model("openai:gpt-4.1-mini", temperature=0)` | Swap providers via string prefix (`anthropic:...`, `google_genai:...`) |
| Messages | `[SystemMessage("..."), HumanMessage("...")]` | Also accepts `("system", "...")`, `("human", "...")` tuples |
| Prompt template | `ChatPromptTemplate.from_messages([("system", "..."), ("human", "{q}")])` | Use `MessagesPlaceholder("history")` for chat history |
| Basic LCEL chain | `chain = prompt \| model \| StrOutputParser()` | Every component is a `Runnable` |
| Parallel fan-out | `RunnableParallel(summary=c1, keywords=c2)` | Dict literal `{"summary": c1, "keywords": c2}` auto-coerces |
| Pass input through | `RunnablePassthrough()` / `RunnablePassthrough.assign(k=fn)` | Preserves upstream dict keys while adding computed fields |
| Custom Python step | `RunnableLambda(my_func)` | Wraps a normal function as a `Runnable` |
| Execute chain | `.invoke(x)`, `.batch([x1, x2])`, `.stream(x)`, `await .ainvoke(x)` | Identical interface across all `Runnable`s |

---

## Commonly Used Methods & Functions

| Class / Method | Signature / Key Params | Purpose |
|---|---|---|
| `init_chat_model(model, ...)` | `model="openai:gpt-4.1-mini"`, `model_provider=...`, `temperature=0`, `max_tokens=...` | Provider-agnostic chat model factory |
| `ChatPromptTemplate.from_messages` | `messages=[(role, template), ...]` | Builds parameterized multi-role prompt |
| `StrOutputParser()` | No args | Extracts `str` from `AIMessage.content` |
| `JsonOutputParser()` | Optional `pydantic_object` | Parses JSON output into `dict` (prefer `.with_structured_output()` for strict schemas) |
| `runnable.invoke(input, config=None)` | `config={"max_concurrency": 4}` | Single synchronous execution |
| `runnable.batch(inputs, config=None)` | `config={"max_concurrency": 5}` | Concurrent batch execution |
| `runnable.stream(input)` | — | Yields incremental chunks (tokens for chat models) |
| `await runnable.ainvoke(input)` | — | Non-blocking async execution |
| `runnable.with_retry(...)` | `stop_after_attempt=3` | Adds automatic retry to any `Runnable` |
| `runnable.with_fallbacks([...])` | `[backup_model]` | Falls back to another `Runnable` on error |

---

## Syntax Examples with Expected Outputs

> *Note: LLM calls require provider keys (e.g., `OPENAI_API_KEY`). Outputs are **illustrative** unless marked runnable offline.*

### 1. Unified Model Initialization (`init_chat_model`) & Messages

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Provider inferred from prefix ("openai:", "anthropic:", "google_genai:")
model = init_chat_model("openai:gpt-4.1-mini", temperature=0)

messages = [
    SystemMessage(content="You are a concise Python tutor."),
    HumanMessage(content="What does zip() return in Python 3?"),
]

ai_msg: AIMessage = model.invoke(messages)
print("Content:", ai_msg.content)
print("Usage:", ai_msg.usage_metadata)
```

**Illustrative Output:**
```text
Content: In Python 3, `zip()` returns a lazy iterator of tuples pairing elements from each iterable.
Usage: {'input_tokens': 27, 'output_tokens': 20, 'total_tokens': 47}
```

### 2. Core LCEL Chain (`prompt | model | StrOutputParser`)

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the user text into {language}. Return only the translation."),
    ("human", "{text}"),
])
model = init_chat_model("openai:gpt-4.1-mini", temperature=0)
parser = StrOutputParser()

chain = prompt | model | parser

# Synchronous invoke
print("Invoke:", chain.invoke({"language": "French", "text": "Good morning"}))

# Batch multiple inputs concurrently
results = chain.batch(
    [
        {"language": "Spanish", "text": "Hello"},
        {"language": "German", "text": "Thank you"},
    ],
    config={"max_concurrency": 2},
)
print("Batch:", results)

# Stream tokens
for chunk in chain.stream({"language": "Italian", "text": "See you soon"}):
    print(chunk, end="", flush=True)
print()
```

**Illustrative Output:**
```text
Invoke: Bonjour
Batch: ['Hola', 'Danke']
A presto
```

### 3. `RunnableParallel`, `RunnablePassthrough`, & `RunnableLambda` (Offline Demo)

You can test LCEL composition logic completely offline with `RunnableLambda` before wiring in paid LLM calls.

```python
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

normalize = RunnableLambda(lambda s: s.strip().lower())
word_count = RunnableLambda(lambda s: len(s.split()))
has_python = RunnableLambda(lambda s: "python" in s)

pipeline = (
    RunnablePassthrough.assign(clean=lambda d: normalize.invoke(d["text"]))
    | RunnableParallel(
        original=lambda d: d["text"],
        clean=lambda d: d["clean"],
        words=lambda d: word_count.invoke(d["clean"]),
        mentions_python=lambda d: has_python.invoke(d["clean"]),
    )
)

print(pipeline.invoke({"text": "  Learn Python LCEL cleanly  "}))
```

**Output:**
```text
{'original': '  Learn Python LCEL cleanly  ', 'clean': 'learn python lcel cleanly', 'words': 4, 'mentions_python': True}
```

### 4. Async Execution (`.ainvoke`)

```python
import asyncio
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

chain = (
    ChatPromptTemplate.from_template("Give a 1-sentence tip about {topic}.")
    | init_chat_model("openai:gpt-4.1-mini", temperature=0.2)
    | StrOutputParser()
)

async def main() -> None:
    topics = ["git rebase", "pytest fixtures", "type hints"]
    tips = await asyncio.gather(*(chain.ainvoke({"topic": t}) for t in topics))
    for topic, tip in zip(topics, tips):
        print(f"{topic}: {tip}")

asyncio.run(main())
```

**Illustrative Output:**
```text
git rebase: Avoid rebasing shared public branches to prevent rewriting teammates' commit history.
pytest fixtures: Keep fixtures small and focused with the narrowest scope needed.
type hints: Run mypy or pyright in CI to catch type mismatches before runtime.
```

---

## Practical Real-World Examples

### 1. Parallel Analysis Chain with Retry & Fallback

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

primary = init_chat_model("openai:gpt-4.1-mini", temperature=0).with_retry(
    stop_after_attempt=3
)
fallback = init_chat_model("openai:gpt-4.1-nano", temperature=0)
resilient_model = primary.with_fallbacks([fallback])

parser = StrOutputParser()

summary_chain = (
    ChatPromptTemplate.from_template("Summarize in 1 sentence:\n\n{doc}")
    | resilient_model
    | parser
)
keywords_chain = (
    ChatPromptTemplate.from_template("List 3 comma-separated keywords:\n\n{doc}")
    | resilient_model
    | parser
)
sentiment_chain = (
    ChatPromptTemplate.from_template("Classify sentiment (positive/neutral/negative):\n\n{doc}")
    | resilient_model
    | parser
)

analyzer = RunnableParallel(
    summary=summary_chain,
    keywords=keywords_chain,
    sentiment=sentiment_chain,
)

# report = analyzer.invoke({"doc": "Our migration cut API latency by 45% with zero downtime."})
```

### 2. Modern RAG Prompt Chain Skeleton (Replacing `RetrievalQA`)

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs) -> str:
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in docs
    )

def build_rag_chain(retriever):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer ONLY using the provided context. If unsure, say you do not know.\n\n{context}",
        ),
        ("human", "{question}"),
    ])
    model = init_chat_model("openai:gpt-4.1-mini", temperature=0)

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | model
        | StrOutputParser()
    )

# Usage:
# rag = build_rag_chain(vector_store.as_retriever(search_kwargs={"k": 4}))
# answer = rag.invoke("What is our refund policy?")
```

### 3. Modern Agent Entry Point (`create_agent`)

> *Note: In LangChain v1.0+, `langchain.agents.create_agent` replaces legacy `AgentExecutor` and `create_react_agent`. See [LangGraph Basics](langgraph_basics.md) and [Structured Outputs & Tools](structured_outputs_and_tools.md) for full details.*

```python
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[multiply],
    system_prompt="Use tools when performing arithmetic.",
)

# result = agent.invoke({"messages": [{"role": "user", "content": "What is 19 * 23?"}]})
# print(result["messages"][-1].content)
```

---

## Common Mistakes & Solutions

| Mistake | ❌ Wrong | ✅ Right |
|---|---|---|
| Importing from removed monolith paths | `from langchain.prompts import ChatPromptTemplate` | `from langchain_core.prompts import ChatPromptTemplate` |
| Using `LLMChain` for new code | `LLMChain(llm=model, prompt=prompt).run(...)` | `(prompt \| model \| StrOutputParser()).invoke(...)` |
| Forgetting `StrOutputParser()` | Printing `chain.invoke(...)` expecting `str` (gets `AIMessage`) | Append `\| StrOutputParser()` or access `.content` |
| Using `AgentExecutor` in v1.0+ | `from langchain.agents import AgentExecutor` | `from langchain.agents import create_agent` |
| Putting unescaped JSON braces in prompts | `ChatPromptTemplate.from_template('Return {"ok": true}')` | Escape literal braces: `'Return {{"ok": true}}'` |
| Using `langchain-classic` for new features | Building greenfield apps with `RetrievalQA` | Use LCEL for chains and `create_agent` / LangGraph for agents |

---

## When to Use Each Method

| Need | Best Tool | Why |
|---|---|---|
| Single prompt → model → text | `prompt \| model \| StrOutputParser()` | Minimal, composable, streams natively |
| Run multiple independent prompts on one input | `RunnableParallel(...)` | Executes branches concurrently |
| Keep original input alongside derived fields | `RunnablePassthrough.assign(...)` | Avoids manual wrapper dicts |
| Switch LLM providers via config | `init_chat_model("provider:model")` | One line change, consistent interface |
| Run many inputs with bounded parallelism | `.batch(inputs, config={"max_concurrency": N})` | Built-in concurrency without boilerplate |
| Stateful loops, tool calling, memory | `langchain.agents.create_agent` or LangGraph | Modern replacement for `AgentExecutor` & `ConversationChain` |

---

## Practice Exercises

### Easy
1. **Prompt + Parser Chain**: Build an LCEL chain using `ChatPromptTemplate.from_messages`, `init_chat_model`, and `StrOutputParser` that explains any Python keyword in 2 sentences for a `{level}` audience.
<details><summary>Solution</summary>

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

chain = (
    ChatPromptTemplate.from_messages([
        ("system", "Explain Python concepts for a {level} learner in 2 sentences."),
        ("human", "Explain the keyword: {keyword}"),
    ])
    | init_chat_model("openai:gpt-4.1-mini", temperature=0)
    | StrOutputParser()
)
# chain.invoke({"level": "beginner", "keyword": "yield"})
```
</details>

2. **Literal Braces**: Fix a `ChatPromptTemplate` that asks the model to return `{"answer": "..."}` for a given `{question}` without raising a `KeyError`.
<details><summary>Solution</summary>

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    'Answer the question in JSON format like {{"answer": "..."}}.\nQuestion: {question}'
)
print(prompt.format(question="What is 2+2?"))
```
</details>

### Medium
3. **Offline LCEL Pipeline**: Without calling any LLM, compose a `Runnable` pipeline that accepts `{"text": str}`, strips punctuation, counts words, and returns `{"words": int, "preview": str}` (first 5 words).
<details><summary>Solution</summary>

```python
import string
from langchain_core.runnables import RunnableLambda, RunnableParallel

clean = RunnableLambda(
    lambda d: d["text"].translate(str.maketrans("", "", string.punctuation)).split()
)
pipe = clean | RunnableParallel(
    words=lambda tokens: len(tokens),
    preview=lambda tokens: " ".join(tokens[:5]),
)
print(pipe.invoke({"text": "Hello, world! LangChain v1.0 is clean and modular."}))
# {'words': 8, 'preview': 'Hello world LangChain v10 is'}
```
</details>

4. **Upgrade a Legacy Chain**: Convert this v0.x snippet to modern LCEL:
   ```python
   # Legacy:
   # chain = LLMChain(llm=OpenAI(), prompt=PromptTemplate.from_template("Define {term}"))
   # print(chain.run(term="embedding"))
   ```
<details><summary>Solution</summary>

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

chain = (
    ChatPromptTemplate.from_template("Define {term}")
    | init_chat_model("openai:gpt-4.1-mini", temperature=0)
    | StrOutputParser()
)
# print(chain.invoke({"term": "embedding"}))
```
</details>

### Advanced
5. **Streaming Parallel Formatter**: Write a helper that takes a `chain` and a list of inputs, runs `.batch(..., config={"max_concurrency": 3, "return_exceptions": True})`, and separates successful results from exceptions.
<details><summary>Solution</summary>

```python
from langchain_core.runnables import Runnable

def safe_batch(chain: Runnable, inputs: list[dict], max_concurrency: int = 3):
    raw = chain.batch(
        inputs,
        config={"max_concurrency": max_concurrency},
        return_exceptions=True,
    )
    ok, failed = [], []
    for inp, out in zip(inputs, raw):
        if isinstance(out, Exception):
            failed.append((inp, out))
        else:
            ok.append((inp, out))
    return ok, failed
```
</details>

6. **Configurable Multi-Provider Chain**: Use `init_chat_model(configurable_fields=("model", "model_provider"))` to build one chain that can switch between OpenAI and Anthropic at runtime via `config={"configurable": {...}}`.
<details><summary>Solution</summary>

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

model = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai",
    temperature=0,
    configurable_fields=("model", "model_provider"),
)
chain = ChatPromptTemplate.from_template("{prompt}") | model | StrOutputParser()

# Runtime swap without rebuilding the chain:
# chain.invoke({"prompt": "Hi"}, config={"configurable": {"model": "claude-sonnet-4-5", "model_provider": "anthropic"}})
```
</details>

---

## Quick Revision Summary

- **Modular imports**: `langchain-core` (abstractions/LCEL), `langchain` (`init_chat_model`, `create_agent`), partner packages (`langchain-openai`, `langchain-huggingface`, `langchain-chroma`), `langchain-classic` (deprecated v0.x only).
- **LCEL**: compose with `prompt | model | StrOutputParser()`, run with `.invoke()` / `.batch()` / `.stream()` / `.ainvoke()`.
- **Composition helpers**: `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, `.with_retry()`, `.with_fallbacks()`.
- **Modern replacements**: `LLMChain` → LCEL; `RetrievalQA` → LCEL RAG chain; `AgentExecutor` / `create_react_agent` → `create_agent`; `ConversationChain` → LangGraph checkpointer.

## Related Notes

- [Document Loaders](document_loaders.md)
- [Text Splitters](text_splitters.md)
- [Embeddings](embeddings.md)
- [LLM API Patterns](llm_api_patterns.md)
- [Vector Databases](vector_databases.md)
- [Retrievers](retrievers.md)
- [RAG Pipeline](rag_pipeline.md)
- [LangGraph Basics](langgraph_basics.md)
- [Structured Outputs & Tools](structured_outputs_and_tools.md)
- [RAG Implementation Exercises](../09_Practice/rag_implementation_exercises.md)
