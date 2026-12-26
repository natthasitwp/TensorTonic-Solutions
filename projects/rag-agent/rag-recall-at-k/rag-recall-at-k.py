def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """
    Returns the fraction of unique expected ids found in the first k results.
    """
    return len(set(retrieved_ids[:k]) & set(expected_ids)) / len(set(expected_ids))