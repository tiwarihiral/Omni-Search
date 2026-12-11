# Attention and transformers
The transformer architecture replaced recurrence with self-attention: every token computes a weighted average of all
other tokens, with weights from the softmax of scaled dot products between queries and keys. Multi-head attention lets
the model attend to different relationships at once. Positional encodings inject order information. Pretrained
encoders such as BERT produce contextual embeddings used for semantic search and classification.
