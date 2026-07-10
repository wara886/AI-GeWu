# Neo4j Cypher relationship queries

Source reference: Neo4j Cypher Manual, MATCH clause and relationship pattern syntax.

Use `MATCH` with a relationship pattern when you want to query edges between nodes. A relationship pattern is written inside square brackets between two node patterns.

```cypher
MATCH (a)-[r]->(b)
RETURN a, r, b
LIMIT 10
```

This query means: find a start node `a`, follow an outgoing relationship `r`, find the end node `b`, then return the two nodes and the relationship.

To query a specific relationship type, put the type after a colon inside the relationship pattern.

```cypher
MATCH (p:Person)-[r:KNOWS]->(friend:Person)
RETURN p.name, type(r), friend.name
LIMIT 10
```

Use an undirected relationship pattern when direction does not matter.

```cypher
MATCH (a)-[r]-(b)
RETURN a, r, b
LIMIT 10
```

Common variants:

- `MATCH (a)-[r]->(b)` queries outgoing relationships.
- `MATCH (a)<-[r]-(b)` queries incoming relationships.
- `MATCH (a)-[r:TYPE]->(b)` restricts the relationship type.
- `type(r)` returns the relationship type name.
- `properties(r)` returns relationship properties.
