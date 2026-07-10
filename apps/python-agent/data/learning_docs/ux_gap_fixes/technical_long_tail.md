# Technical long-tail learning notes for UX evaluation

## Kubernetes livenessProbe and readinessProbe

Kubernetes `livenessProbe` checks whether a container is still alive. If the liveness probe keeps failing, kubelet can restart the container. `readinessProbe` checks whether a container is ready to receive traffic. If the readiness probe fails, the Pod is removed from Service endpoints until it becomes ready again.

Use liveness for "should this container be restarted?" and readiness for "should this Pod receive requests now?". Both are Kubernetes probes, but they solve different runtime health problems.

## Go receive from a closed channel

In Go, receiving from a closed channel succeeds immediately. If buffered values remain, receives return those values first. After the buffer is drained, a receive returns the zero value of the channel element type.

Use the comma-ok form to detect closure:

```go
v, ok := <-ch
if !ok {
    // ch is closed and no more values remain
}
```

The `ok` value is false when the channel is closed and drained.

## Go context cancellation in goroutines

Go goroutines usually listen for context cancellation by selecting on `ctx.Done()`. The `Done` channel is closed when the context is cancelled or times out.

```go
select {
case <-ctx.Done():
    return ctx.Err()
case item := <-work:
    _ = item
}
```

This pattern lets a goroutine stop work when the caller cancels the context.

## Python argparse required arguments

In Python `argparse`, optional-style arguments can be made mandatory with `required=True`:

```python
parser.add_argument("--config", required=True)
```

Positional arguments are required by default:

```python
parser.add_argument("input_file")
```

Use `required=True` for named options that must be supplied, and use positional arguments for values that are naturally mandatory.

## FastAPI dependency injection

FastAPI declares dependencies with `Depends`. A dependency can be a function or callable, and a path operation can request it as a parameter.

```python
from fastapi import Depends, FastAPI

app = FastAPI()

def get_db():
    return "db"

@app.get("/items")
def read_items(db = Depends(get_db)):
    return {"db": db}
```

`Depends(get_db)` tells FastAPI to resolve the dependency and pass the result to the path operation.

## Milvus index choice

Milvus vector search performance depends heavily on the chosen index type. An index affects query latency, recall, memory use, disk use, and build cost. For example, in-memory indexes can favor speed, while disk-oriented indexes can reduce memory pressure at the cost of different latency and tuning tradeoffs.

Choose the Milvus index type based on vector count, dimension, recall target, latency budget, memory limit, and whether disk search is required.

## MCP tools and resources

In MCP, `tools` are callable actions exposed by a server. A client invokes a tool with arguments and receives a result. `resources` are readable pieces of context or data exposed by a server, such as files, documents, or application state.

Use tools when the model needs to perform an action. Use resources when the model needs to read context. Tools are for invocation; resources are for context retrieval.

## RRF in RAG hybrid retrieval

RRF means Reciprocal Rank Fusion. In RAG, RRF is often used to fuse ranked results from vector search and BM25 keyword search. It uses each document's rank instead of raw scores, so it avoids comparing incompatible score scales from different retrieval systems.

RRF helps combine semantic vector retrieval and lexical BM25 retrieval into a more stable ranking:

```text
rrf_score(doc) = sum(1 / (k + rank_i(doc)))
```

This can improve recall stability when either vector search or BM25 alone misses relevant evidence.

## RAG Context Precision

`Context Precision` evaluates whether the retrieved context contains relevant evidence near the top of the ranked context list. In RAG evaluation, high Context Precision means the retrieved chunks used for answering are mostly relevant to the question.

It is a retrieval quality metric: it focuses on the precision and ordering of retrieved evidence, not only whether the final answer sounds fluent.

## Docker sandbox --network none

A Docker execution sandbox can use `--network none` to remove network access from the container. This prevents external network calls, reduces data exfiltration risk, blocks unexpected downloads, and limits network-based attacks.

For agent code execution, `--network none` is a safety boundary: the command can run inside the container, but it cannot reach the internet or private network services.

## Agent memory TTL and importance

In an Agent memory system, `TTL` controls the lifecycle of a memory item by expiring old or temporary memories. `importance` scores help decide which memories should be retained, recalled, consolidated, or protected from cleanup.

Together, TTL and importance prevent memory from growing forever while preserving facts that are valuable for long-term personalization or task continuity.

## Agent DAG Runtime compared with serial ReAct

A serial ReAct loop executes thought, action, and observation step by step. An Agent DAG Runtime models tasks as nodes and dependencies in a directed acyclic graph. Independent nodes can be scheduled in parallel, while dependent nodes wait for their prerequisites.

DAG Runtime can improve throughput, support parallel retrieval or tool calls, make failures easier to isolate, and make recovery or retry more explicit than a single serial chain.
