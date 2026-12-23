# LangGraph Basics

**LangGraph** is a low-level orchestration framework for building **stateful, cyclical, multi-step AI workflows and agents** as directed graphs. Where LCEL excels at linear DAGs (prompt → LLM → parser), LangGraph adds **loops** (retries, self-correction, tool-calling cycles), **shared typed state with reducers**, **persistent checkpointing**, **streaming**, and **human-in-the-loop interrupts**.

> **Package & Version Compatibility (LangGraph v0.2+ / v1.0 & LangChain v1.0+)**
> - Install: `pip install langgraph langchain langchain-openai`
> - Core graph imports: `from langgraph.graph import StateGraph, START, END, MessagesState`
> - Message reducer: `from langgraph.graph.message import add_messages`
> - Prebuilt tool helpers: `from langgraph.prebuilt import ToolNode, tools_condition`
> - Checkpointer: `from langgraph.checkpoint.memory import MemorySaver`
> - Human-in-the-loop & dynamic routing: `from langgraph.types import interrupt, Command`
> - **High-level agent helper:** For standard tool-calling agents, **`from langchain.agents import create_agent`** (LangChain v1.0+) is built **directly on top of LangGraph** — use it when you don't need a custom graph topology.
> - **DEPRECATED APIs:**
>   - `builder.set_entry_point("node")` → prefer **`builder.add_edge(START, "node")`**
>   - `builder.set_finish_point("node")` → prefer **`builder.add_edge("node", END)`**
>   - `langgraph.prebuilt.create_react_agent` → deprecated in favor of **`from langchain.agents import create_agent`**
>   - `langchain.agents.AgentExecutor` → legacy (moved to `langchain-classic`)

---

## Important Syntax

| Syntax / Import | Purpose |
| :--- | :--- |
| `from langgraph.graph import StateGraph, START, END, MessagesState` | Core graph builder, entry/exit sentinel nodes, and built-in chat state |
| `from langgraph.graph.message import add_messages` | Reducer that appends new messages and updates existing ones by `id` |
| `from langgraph.prebuilt import ToolNode, tools_condition` | Prebuilt node executing `tool_calls` and router checking for tool calls |
| `from langgraph.checkpoint.memory import MemorySaver` | In-memory checkpointer for persistence, memory, and HITL interrupts |
| `from langgraph.types import interrupt, Command` | Pause graph execution (`interrupt`) and resume/update/route (`Command`) |
| `Annotated[list[AnyMessage], add_messages]` | Declares a state field updated via reducer instead of overwriting |
| `builder = StateGraph(MyState)` | Initialize graph parameterized by a `TypedDict` (or Pydantic) schema |
| `builder.add_node("name", fn)` | Register a node function taking `state` and returning partial state dict (or `Command`) |
| `builder.add_edge(START, "name")` | Connect entry point to first node (replaces legacy `set_entry_point`) |
| `builder.add_conditional_edges("src", router_fn, {"a": "node_a", "b": END})` | Route dynamically based on state |
| `graph = builder.compile(checkpointer=MemorySaver())` | Compile runnable graph with optional persistence |
| `graph.invoke(input_state, config={"configurable": {"thread_id": "t1"}})` | Run graph tied to a persistent thread |
| `graph.stream(input_state, config=cfg, stream_mode="updates")` | Stream per-node state diffs (`"updates"`) or full snapshots (`"values"`) |
| `graph.invoke(Command(resume=value), config=cfg)` | Resume a paused graph right after `interrupt()` |
| `graph.get_graph().draw_mermaid()` | Export Mermaid diagram source for documentation & debugging |

---

## Commonly Used Methods & Functions

| Feature / API | Signature / Usage | Behavior |
| :--- | :--- | :--- |
| `MessagesState` | `class AgentState(MessagesState): retries: int` | Pre-built `TypedDict` with `messages: Annotated[list[AnyMessage], add_messages]` |
| `operator.add` reducer | `logs: Annotated[list[str], operator.add]` | Appends list items returned by nodes instead of replacing |
| `ToolNode` | `ToolNode(tools)` | Runs all `tool_calls` on the last `AIMessage`, returns `ToolMessage`s |
| `tools_condition` | `builder.add_conditional_edges("llm", tools_condition)` | Routes to `"tools"` if last message has `tool_calls`, else `END` |
| `interrupt(payload)` | `answer = interrupt({"question": "Approve?"})` | Halts graph and surfaces payload in result under `"__interrupt__"`; requires checkpointer! |
| `Command` | `Command(update={...}, goto="next_node")` | Atomically update state AND route to next node (or resume with `Command(resume=...)`) |
| `stream_mode="updates"` | `graph.stream(..., stream_mode="updates")` | Yields `{node_name: partial_update}` after each step |
| `stream_mode="values"` | `graph.stream(..., stream_mode="values")` | Yields the complete state dict after each step |
| `get_state(config)` | `graph.get_state(config)` | Inspect current state snapshot, next nodes, and pending interrupts |

---

## Syntax Examples with Expected Outputs

### 1. Custom `TypedDict` State with Reducers & Conditional Edges

```python
import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph


class PipelineState(TypedDict):
    query: str
    attempts: int
    score: float
    logs: Annotated[list[str], operator.add]  # appends instead of overwriting!
    answer: str


def retrieve(state: PipelineState) -> dict:
    attempt = state["attempts"] + 1
    # Simulate better score on retry
    score = 0.45 if attempt == 1 else 0.88
    return {
        "attempts": attempt,
        "score": score,
        "logs": [f"retrieve(attempt={attempt}, score={score})"],
    }


def rewrite_query(state: PipelineState) -> dict:
    return {
        "query": state["query"] + " refined",
        "logs": [f"rewrite_query -> '{state['query']} refined'"],
    }


def generate(state: PipelineState) -> dict:
    return {
        "answer": f"Grounded answer for: {state['query']}",
        "logs": ["generate(done)"],
    }


def route_after_retrieve(state: PipelineState) -> Literal["generate", "rewrite_query"]:
    if state["score"] >= 0.7 or state["attempts"] >= 3:
        return "generate"
    return "rewrite_query"


builder = StateGraph(PipelineState)
builder.add_node("retrieve", retrieve)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_conditional_edges(
    "retrieve",
    route_after_retrieve,
    {"generate": "generate", "rewrite_query": "rewrite_query"},
)
builder.add_edge("rewrite_query", "retrieve")
builder.add_edge("generate", END)

graph = builder.compile()

final_state = graph.invoke({
    "query": "LangGraph reducers",
    "attempts": 0,
    "score": 0.0,
    "logs": [],
    "answer": "",
})

print("Answer:", final_state["answer"])
print("Logs:", final_state["logs"])
print("\nMermaid:\n" + graph.get_graph().draw_mermaid())
```

**Expected Output (deterministic — no API key needed!):**
```text
Answer: Grounded answer for: LangGraph reducers refined
Logs: ['retrieve(attempt=1, score=0.45)', "rewrite_query -> 'LangGraph reducers refined'", 'retrieve(attempt=2, score=0.88)', 'generate(done)']

Mermaid:
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	retrieve(retrieve)
	rewrite_query(rewrite_query)
	generate(generate)
	__end__([<p>__end__</p>]):::last
	__start__ --> retrieve;
	retrieve -.-> generate;
	retrieve -.-> rewrite_query;
	rewrite_query --> retrieve;
	generate --> __end__;
```

---

### 2. Streaming Events (`"updates"` vs `"values"`)

```python
initial = {"query": "stream demo", "attempts": 0, "score": 0.0, "logs": [], "answer": ""}

print("--- stream_mode='updates' ---")
for event in graph.stream(initial, stream_mode="updates"):
    print(event)

print("\n--- stream_mode='values' ---")
for snapshot in graph.stream(initial, stream_mode="values"):
    print(f"attempts={snapshot['attempts']}, score={snapshot['score']}, logs_len={len(snapshot['logs'])}")
```

**Expected Output:**
```text
--- stream_mode='updates' ---
{'retrieve': {'attempts': 1, 'score': 0.45, 'logs': ['retrieve(attempt=1, score=0.45)']}}
{'rewrite_query': {'query': 'stream demo refined', 'logs': ["rewrite_query -> 'stream demo refined'"]}}
{'retrieve': {'attempts': 2, 'score': 0.88, 'logs': ['retrieve(attempt=2, score=0.88)']}}
{'generate': {'answer': 'Grounded answer for: stream demo refined', 'logs': ['generate(done)']}}

--- stream_mode='values' ---
attempts=0, score=0.0, logs_len=0
attempts=1, score=0.45, logs_len=1
attempts=1, score=0.45, logs_len=2
attempts=2, score=0.88, logs_len=3
attempts=2, score=0.88, logs_len=4
```

---

### 3. Checkpointing with `MemorySaver` + Tool-Calling Loop (`MessagesState`, `ToolNode`, `tools_condition`)

> Note: Replace `model = ChatOpenAI(...)` with your API key configured. For simple ReAct-style agents without custom nodes, prefer `from langchain.agents import create_agent` (see [structured_outputs_and_tools.md](structured_outputs_and_tools.md)).

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


tools = [multiply]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)


def assistant(state: MessagesState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)  # -> "tools" or END
builder.add_edge("tools", "assistant")

memory = MemorySaver()
agent_graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "session-42"}}
# Turn 1
out1 = agent_graph.invoke({"messages": [("human", "What is 14 * 17?")]}, config=config)
print("Turn 1:", out1["messages"][-1].content)

# Turn 2 — remembers prior messages automatically via thread_id!
out2 = agent_graph.invoke({"messages": [("human", "Now multiply that by 2.")]}, config=config)
print("Turn 2:", out2["messages"][-1].content)
```

**Expected Output (illustrative — requires `OPENAI_API_KEY`):**
```text
Turn 1: 14 * 17 = 238.
Turn 2: 238 * 2 = 476.
```

---

### 4. Human-in-the-Loop with `interrupt()` and `Command(resume=..., update=..., goto=...)`

```python
from typing import Literal, TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class DraftState(TypedDict):
    topic: str
    draft: str
    status: str


def write_draft(state: DraftState) -> dict:
    return {"draft": f"Draft email about {state['topic']}.", "status": "pending_review"}


def human_review(state: DraftState) -> Command[Literal["send_email", "revise_draft"]]:
    # Graph pauses here and persists state to checkpointer!
    decision = interrupt({
        "prompt": "Approve or request revision?",
        "draft": state["draft"],
    })
    if decision.get("approved"):
        return Command(update={"status": "approved"}, goto="send_email")
    return Command(
        update={"draft": decision.get("edited_draft", state["draft"]), "status": "revised"},
        goto="revise_draft",
    )


def revise_draft(state: DraftState) -> dict:
    return {"draft": f"[Revised] {state['draft']}", "status": "pending_review"}


def send_email(state: DraftState) -> dict:
    return {"status": "sent"}


hitl_builder = StateGraph(DraftState)
hitl_builder.add_node("write_draft", write_draft)
hitl_builder.add_node("human_review", human_review)
hitl_builder.add_node("revise_draft", revise_draft)
hitl_builder.add_node("send_email", send_email)

hitl_builder.add_edge(START, "write_draft")
hitl_builder.add_edge("write_draft", "human_review")
hitl_builder.add_edge("revise_draft", "human_review")
hitl_builder.add_edge("send_email", END)

hitl_graph = hitl_builder.compile(checkpointer=MemorySaver())
cfg = {"configurable": {"thread_id": "approval-99"}}

# Step 1: Run until interrupt()
paused = hitl_graph.invoke({"topic": "Q4 Launch", "draft": "", "status": "new"}, config=cfg)
print("Paused interrupt payload:", paused["__interrupt__"][0].value)

# Step 2: Resume with revision feedback via Command(resume=...)
paused_again = hitl_graph.invoke(
    Command(resume={"approved": False, "edited_draft": "Polished Q4 Launch update."}),
    config=cfg,
)
print("Revised & paused again:", paused_again["draft"])

# Step 3: Approve and finish!
done = hitl_graph.invoke(Command(resume={"approved": True}), config=cfg)
print("Final status:", done["status"], "| Draft:", done["draft"])
```

**Expected Output (deterministic — no API key needed!):**
```text
Paused interrupt payload: {'prompt': 'Approve or request revision?', 'draft': 'Draft email about Q4 Launch.'}
Revised & paused again: [Revised] Polished Q4 Launch update.
Final status: sent | Draft: [Revised] Polished Q4 Launch update.
```

> **Important:** When a node containing `interrupt()` is resumed, LangGraph **re-executes that node from the top** and substitutes the `resume` value as the return value of `interrupt()`. Keep any side effects (DB writes, emails, billing API calls) **before** `interrupt()` idempotent or in a separate downstream node (like `send_email` above)!

---

## Practical Real-World Examples

### Self-Correcting / Agentic RAG Workflow

This graph retrieves documents, **grades** whether they are relevant to the question, **rewrites** the query (up to `max_rewrites`) if relevance is poor, and generates a grounded final answer.

```mermaid
flowchart TD
    S([START]) --> RET["retrieve"]
    RET --> GRADE["grade_documents"]
    GRADE -->|relevant| GEN["generate"]
    GRADE -->|"irrelevant & retries left"| RW["rewrite_query"]
    GRADE -->|"max retries reached"| FALLBACK["fallback_response"]
    RW --> RET
    GEN --> E([END])
    FALLBACK --> E
```

```python
from typing import Literal, TypedDict
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command


class SelfRAGState(TypedDict):
    question: str
    search_query: str
    documents: list[Document]
    rewrites: int
    max_rewrites: int
    answer: str


def build_self_correcting_rag(retriever, grader_fn, rewriter_fn, generator_fn):
    def retrieve_node(state: SelfRAGState) -> dict:
        docs = retriever.invoke(state["search_query"])
        return {"documents": docs}

    def grade_node(
        state: SelfRAGState,
    ) -> Command[Literal["generate", "rewrite_query", "fallback"]]:
        relevant = [d for d in state["documents"] if grader_fn(state["question"], d)]
        if relevant:
            return Command(update={"documents": relevant}, goto="generate")
        if state["rewrites"] < state["max_rewrites"]:
            return Command(goto="rewrite_query")
        return Command(goto="fallback")

    def rewrite_node(state: SelfRAGState) -> dict:
        better_query = rewriter_fn(state["question"], state["search_query"])
        return {
            "search_query": better_query,
            "rewrites": state["rewrites"] + 1,
        }

    def generate_node(state: SelfRAGState) -> dict:
        return {"answer": generator_fn(state["question"], state["documents"])}

    def fallback_node(state: SelfRAGState) -> dict:
        return {
            "answer": (
                "I searched multiple times but could not find reliable documents "
                "to answer your question."
            )
        }

    builder = StateGraph(SelfRAGState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("rewrite_query", rewrite_node)
    builder.add_node("generate", generate_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)

    return builder.compile()


# Runnable offline smoke test with deterministic stub functions
sample_docs = [
    Document(id="1", page_content="LangGraph supports stateful cyclic graphs and interrupts."),
]

class StubRetriever:
    def invoke(self, query: str) -> list[Document]:
        return sample_docs if "langgraph" in query.lower() else []

rag_graph = build_self_correcting_rag(
    retriever=StubRetriever(),
    grader_fn=lambda q, d: "interrupt" in d.page_content.lower(),
    rewriter_fn=lambda q, prev: prev + " LangGraph",
    generator_fn=lambda q, docs: f"Answer: {docs[0].page_content}",
)

result = rag_graph.invoke({
    "question": "How do interrupts work?",
    "search_query": "interrupts",
    "documents": [],
    "rewrites": 0,
    "max_rewrites": 2,
    "answer": "",
})
print(f"Rewrites={result['rewrites']} | {result['answer']}")
```

**Expected Output:**
```text
Rewrites=1 | Answer: LangGraph supports stateful cyclic graphs and interrupts.
```

> **Tip — When to use `langchain.agents.create_agent` instead:** If you simply want a model calling tools in a standard loop with optional memory/system prompt, `create_agent(model=..., tools=..., system_prompt=...)` builds the LangGraph loop for you in one line! Drop down to `StateGraph` when you need custom routing, parallel fan-out, grading loops, or tailored `interrupt()` workflows.

---

## Common Mistakes & Solutions

| Mistake | Why It Breaks / Hurts | Fix |
| :--- | :--- | :--- |
| ❌ Using `messages: list[AnyMessage]` without `add_messages` reducer | Every node return overwrites the entire conversation history | ✅ Use `MessagesState` or `Annotated[list[AnyMessage], add_messages]` |
| ❌ Calling `interrupt()` without compiling with a `checkpointer=` | Raises `ValueError` or loses state when trying to resume | ✅ Pass `checkpointer=MemorySaver()` (dev) or Postgres checkpointer (prod) and always pass `thread_id` |
| ❌ Forgetting `config={"configurable": {"thread_id": ...}}` when resuming | LangGraph cannot locate the paused execution checkpoint | ✅ Reuse the exact same `thread_id` on both initial invoke and `Command(resume=...)` |
| ❌ Putting non-idempotent side effects above `interrupt()` | Node re-runs from line 1 when resumed, executing the side effect twice! | ✅ Place side effects in a downstream node after approval |
| ❌ Creating an unbounded loop (`rewrite -> retrieve -> rewrite -> ...`) | Hits `GraphRecursionError` (default limit 25) and burns API credits | ✅ Always store a `retries` / `rewrites` counter in state with a strict max cap |
| ❌ Using deprecated `set_entry_point` / `create_react_agent` / `AgentExecutor` | Outdated LangChain v0.x / early LangGraph APIs | ✅ Use `add_edge(START, "node")` and `from langchain.agents import create_agent` |
| ❌ Using `MemorySaver()` in multi-worker production servers | State vanishes on restart and isn't shared across processes | ✅ Use persistent checkpointers (`PostgresSaver`, `SqliteSaver`) in production |

---

## When to Use Each Method

| Need | Recommended Tool / Pattern |
| :--- | :--- |
| Linear prompt → retriever → LLM pipeline | **LCEL** (simpler than a graph — see [rag_pipeline.md](rag_pipeline.md)) |
| Standard tool-calling agent with system prompt | `create_agent(model=..., tools=..., system_prompt=...)` from `langchain.agents` |
| Cyclic workflow (retries, grading, self-correcting RAG) | `StateGraph` + `add_conditional_edges` (or `Command`) |
| Conversation memory across turns | `MemorySaver` (dev) / `PostgresSaver` (prod) + unique `thread_id` |
| Human approval / editing before risky tool calls | `interrupt()` + `Command(resume=...)` |
| Updating state AND jumping to a chosen node atomically | `return Command(update={...}, goto="target_node")` |
| Live step-by-step UI progress log | `.stream(..., stream_mode="updates")` |

---

## Practice Exercises

### Easy
1. **Linear 3-Node Graph:** Create a `StateGraph` with `TypedDict` state `{"text": str, "steps": Annotated[list[str], operator.add]}` that runs `strip` → `uppercase` → `exclaim`, appending each node's name to `steps`.

<details><summary>Solution</summary>

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph


class TextState(TypedDict):
    text: str
    steps: Annotated[list[str], operator.add]


builder = StateGraph(TextState)
builder.add_node("strip", lambda s: {"text": s["text"].strip(), "steps": ["strip"]})
builder.add_node("upper", lambda s: {"text": s["text"].upper(), "steps": ["upper"]})
builder.add_node("exclaim", lambda s: {"text": s["text"] + "!", "steps": ["exclaim"]})

builder.add_edge(START, "strip")
builder.add_edge("strip", "upper")
builder.add_edge("upper", "exclaim")
builder.add_edge("exclaim", END)

g = builder.compile()
print(g.invoke({"text": "  hello langgraph  ", "steps": []}))
# {'text': 'HELLO LANGGRAPH!', 'steps': ['strip', 'upper', 'exclaim']}
```
</details>

### Easy
2. **Mermaid Export:** Call `.get_graph().draw_mermaid()` on any compiled graph and assert it contains `"__start__"` and `"__end__"`.

<details><summary>Solution</summary>

```python
mermaid_src = g.get_graph().draw_mermaid()
print(mermaid_src)
assert "__start__" in mermaid_src and "__end__" in mermaid_src
```
</details>

### Medium
3. **Custom Reducer (Keep Max Score):** Write a custom reducer function `keep_max(old: float, new: float) -> float` and use it via `Annotated[float, keep_max]` in a state graph that visits two scoring nodes (`0.9` then `0.4`). Confirm final `best_score` stays `0.9`.

<details><summary>Solution</summary>

```python
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph


def keep_max(old: float, new: float) -> float:
    return max(old, new)


class ScoreState(TypedDict):
    best_score: Annotated[float, keep_max]


b = StateGraph(ScoreState)
b.add_node("n1", lambda s: {"best_score": 0.9})
b.add_node("n2", lambda s: {"best_score": 0.4})
b.add_edge(START, "n1")
b.add_edge("n1", "n2")
b.add_edge("n2", END)

print(b.compile().invoke({"best_score": 0.0}))
# {'best_score': 0.9}
```
</details>

### Medium
4. **Thread Isolation with `MemorySaver`:** Using a graph compiled with `MemorySaver()`, run two separate `thread_id`s (`"alice"` and `"bob"`) with different initial counts and verify their histories never leak into one another using `get_state(config)`.

<details><summary>Solution</summary>

```python
import operator
from typing import Annotated, TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class CounterState(TypedDict):
    total: Annotated[int, operator.add]


cb = StateGraph(CounterState)
cb.add_node("inc", lambda s: {"total": 1})
cb.add_edge(START, "inc")
cb.add_edge("inc", END)

cg = cb.compile(checkpointer=MemorySaver())
alice_cfg = {"configurable": {"thread_id": "alice"}}
bob_cfg = {"configurable": {"thread_id": "bob"}}

cg.invoke({"total": 10}, config=alice_cfg)
cg.invoke({"total": 100}, config=bob_cfg)

print("Alice:", cg.get_state(alice_cfg).values)  # {'total': 11}
print("Bob:", cg.get_state(bob_cfg).values)      # {'total': 101}
```
</details>

### Advanced
5. **Command-Based Router Node:** Refactor a conditional edge into a single node returning `Command[Literal["fast_path", "deep_path"]]` that simultaneously tags `route_reason` in state and directs execution.

<details><summary>Solution</summary>

```python
from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command


class RouterState(TypedDict):
    query: str
    route_reason: str
    result: str


def classify(state: RouterState) -> Command[Literal["fast_path", "deep_path"]]:
    if len(state["query"].split()) <= 4:
        return Command(update={"route_reason": "short_query"}, goto="fast_path")
    return Command(update={"route_reason": "complex_query"}, goto="deep_path")


rb = StateGraph(RouterState)
rb.add_node("classify", classify)
rb.add_node("fast_path", lambda s: {"result": "cached answer"})
rb.add_node("deep_path", lambda s: {"result": "full RAG answer"})
rb.add_edge(START, "classify")
rb.add_edge("fast_path", END)
rb.add_edge("deep_path", END)

rg = rb.compile()
print(rg.invoke({"query": "reset password", "route_reason": "", "result": ""}))
```
</details>

### Advanced
6. **Interrupt Guard on High-Risk Tool Calls:** Build a minimal 2-node graph (`propose_action` → `confirm_and_execute`) that uses `interrupt()` whenever `amount > 100` and auto-executes when `amount <= 100`. Verify both paths work cleanly.

<details><summary>Solution</summary>

```python
from typing import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class PaymentState(TypedDict):
    amount: float
    status: str


def confirm_and_execute(state: PaymentState) -> dict:
    if state["amount"] > 100:
        approved = interrupt({"message": f"Approve payment of ${state['amount']}?"})
        if not approved:
            return {"status": "rejected"}
    return {"status": "executed"}


pb = StateGraph(PaymentState)
pb.add_node("pay", confirm_and_execute)
pb.add_edge(START, "pay")
pb.add_edge("pay", END)

pg = pb.compile(checkpointer=MemorySaver())
print("Small:", pg.invoke({"amount": 50, "status": "new"}, config={"configurable": {"thread_id": "p1"}}))

p2_cfg = {"configurable": {"thread_id": "p2"}}
paused = pg.invoke({"amount": 250, "status": "new"}, config=p2_cfg)
print("Paused:", paused["__interrupt__"][0].value)
print("Resumed:", pg.invoke(Command(resume=True), config=p2_cfg))
```
</details>

---

## Quick Revision Summary

- Use `StateGraph`, `START`, `END`, `MessagesState`, and `add_messages` (via `Annotated`) to model cyclic stateful workflows.
- Always use `add_edge(START, ...)` instead of legacy `set_entry_point(...)`.
- Compile with `MemorySaver()` (or persistent DB saver) + `thread_id` to enable memory and human-in-the-loop `interrupt()`.
- Resume interrupted graphs with `Command(resume=...)`; update state + route dynamically with `Command(update=..., goto=...)`.
- For standard tool-calling agents without custom graph logic, use **`from langchain.agents import create_agent`** (built on LangGraph, replacing legacy `AgentExecutor` and `create_react_agent`).
- Visualize graphs anytime with `.get_graph().draw_mermaid()` and stream node diffs via `.stream(..., stream_mode="updates")`.

## Related Notes

- [structured_outputs_and_tools.md](structured_outputs_and_tools.md) — `@tool`, `bind_tools`, `create_agent`, and structured outputs
- [rag_pipeline.md](rag_pipeline.md) — Linear LCEL RAG pipeline (use before graduating to agentic RAG)
- [retrievers.md](retrievers.md) — Retrievers plugged into self-correcting RAG nodes
- [vector_databases.md](vector_databases.md) — Vector stores backing RAG nodes
- [langchain_basics.md](langchain_basics.md) — Messages, runnables, and prompt basics
- [llm_api_patterns.md](llm_api_patterns.md) — API error handling, retries, and streaming
- [embeddings.md](embeddings.md) — Embeddings used inside RAG graph nodes
- [document_loaders.md](document_loaders.md) — Loading knowledge sources
- [text_splitters.md](text_splitters.md) — Chunking documents for retrieval
- [rag_implementation_exercises.md](../09_Practice/rag_implementation_exercises.md) — Applied RAG exercises
- [typing.md](../07_Python_Utilities/typing.md) — `TypedDict`, `Annotated`, and `Literal` deep dive
