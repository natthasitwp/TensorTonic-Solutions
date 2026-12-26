from itertools import compress
import numpy as np

def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    results = []

    for embedding, mask, chunk in zip(
        token_embeddings, attention_masks, chunks, strict=True
    ):
        masked_embedding = list(compress(embedding, mask))

        if masked_embedding:
            averaged_embedding = np.mean(masked_embedding, axis=0)
        else:
            averaged_embedding = np.zeros(len(embedding[0]))

        norm = np.linalg.norm(averaged_embedding)
        if norm > 0:
            averaged_embedding = averaged_embedding / norm

        results.append({**chunk, "embedding": averaged_embedding})

    return results