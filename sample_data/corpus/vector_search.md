# Vector search and approximate nearest neighbours
Semantic search encodes documents and queries as dense vectors and returns the nearest neighbours by cosine similarity.
Exact search is linear in collection size, so large systems use approximate nearest neighbour (ANN) indexes.
HNSW builds a hierarchical navigable small-world graph and searches it greedily; IVF clusters vectors and probes only a
few clusters; product quantization compresses vectors to save memory. pgvector adds HNSW and IVFFlat indexes to
PostgreSQL. Recall can be traded against latency with parameters such as ef_search.
