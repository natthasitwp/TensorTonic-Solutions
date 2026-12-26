import math
import numpy as np

def cosine_similarity(q, c):
    if np.linalg.norm(q) * np.linalg.norm(c) == 0:
        return 0
    similarity = np.dot(q, c) / (np.linalg.norm(q) * np.linalg.norm(c))
    return similarity
    

def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    result = [chunk.copy() for chunk in chunks]
    for chunk in result:
        chunk["score"] = cosine_similarity(query_embedding, chunk["embedding"])
    return sorted(result, key = lambda c : c["score"] ,reverse = True)[:k]