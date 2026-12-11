# Making slow SQL queries fast
When a report takes minutes, start with the execution plan. Sequential scans over millions of rows usually mean a
missing index on the filtered column. Rewrite correlated subqueries as joins, avoid SELECT *, and keep statistics fresh
with ANALYZE so the planner estimates cardinality correctly. Partitioning large tables by date lets the planner prune
partitions. Caching hot results in Redis and batching writes also reduce latency.
