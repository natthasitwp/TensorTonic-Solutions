import math
from itertools import compress
import numpy as np

def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    result = [chunk.copy() for chunk in chunks]
    for embedding, mask, chunk in zip(token_embeddings, attention_masks, result):
        masked_embedding = list(compress(embedding, mask))
        
        if masked_embedding:
            averaged_embedding = np.mean(masked_embedding, axis=0)
        else:
            averaged_embedding = np.zeros(len(embedding[0]))
            
        norm = np.linalg.norm(averaged_embedding)
        
        normailized_embedding = averaged_embedding / norm
        chunk["embedding"] = (
            averaged_embedding / norm if norm > 0 else np.zeros_like(averaged_embedding)
        )
    return result
    