# Sandbox security, memory lifecycle, and DAG runtime

## Docker sandbox --network none blocks network access

A Docker execution sandbox can use `--network none` to remove network access from the container. This prevents external network calls, reduces data exfiltration risk, blocks unexpected downloads, and limits network-based attacks.

For agent code execution, `--network none` is a safety boundary: the command can run inside the container, but it cannot reach the internet or private network services.

## Agent memory TTL and importance

In an Agent memory system, `TTL` controls the lifecycle of a memory item by expiring old or temporary memories. `importance` scores help decide which memories should be retained, recalled, consolidated, or protected from cleanup.

Together, TTL and importance prevent memory from growing forever while preserving facts that are valuable for long-term personalization or task continuity.

## Agent DAG Runtime compared with serial ReAct

A serial ReAct loop executes thought, action, and observation step by step. An Agent DAG Runtime models tasks as nodes and dependencies in a directed acyclic graph. Independent nodes can be scheduled in parallel, while dependent nodes wait for their prerequisites.

DAG Runtime can improve throughput, support parallel retrieval or tool calls, make failures easier to isolate, and make recovery or retry more explicit than a single serial chain.
