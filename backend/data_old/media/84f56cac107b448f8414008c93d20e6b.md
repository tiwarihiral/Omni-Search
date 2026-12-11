# Database indexing
An index is an auxiliary data structure that lets the database find rows without scanning the whole table.
Most relational systems use B-tree indexes, which keep keys sorted and give logarithmic lookups and efficient range scans.
Hash indexes answer equality predicates in constant time but cannot serve range queries or ORDER BY.
A composite index on (customer_id, created_at) helps queries that filter on customer_id and sort by created_at,
because of the leftmost-prefix rule. Covering indexes include every column a query needs, so the engine can answer
from the index alone (an index-only scan). Indexes speed up reads but slow down writes, since every INSERT and
UPDATE must maintain them, and they consume disk space. Use EXPLAIN ANALYZE to check that the planner actually uses
an index; low-selectivity columns such as boolean flags rarely benefit.
