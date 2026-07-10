# Milvus index, MCP tools resources, and RAG evaluation

## Milvus index choice affects performance and recall

Milvus vector search performance depends heavily on the chosen index type. An index affects query latency, recall, memory use, disk use, and build cost.

Choose the Milvus index type based on vector count, dimension, recall target, latency budget, memory limit, and whether disk search is required.

## MCP tools versus resources

In MCP, `tools` are callable actions exposed by a server. A client invokes a tool with arguments and receives a result. `resources` are readable pieces of context or data exposed by a server, such as files, documents, or application state.

Use tools when the model needs to perform an action. Use resources when the model needs to read context. Tools are for invocation; resources are for context retrieval.

## RAG Context Precision

`Context Precision` evaluates whether the retrieved context contains relevant evidence near the top of the ranked context list. In RAG evaluation, high Context Precision means the retrieved chunks used for answering are mostly relevant to the question.

It is a retrieval quality metric: it focuses on the precision and ordering of retrieved evidence, not only whether the final answer sounds fluent.
