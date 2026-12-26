def build_context(retrieved_chunks, max_words):
    """
    Returns: labeled context containing the longest ranked prefix that fits
    """
    blocks = []
    used_word = 0
    for chunk in retrieved_chunks:
        words = chunk["text"].split()
        if used_word + (len(words)) > max_words:
            break
        
        blocks.append(f"[{chunk['id']}]\n{chunk['text']}")
        used_word += len(words)
    return "\n\n".join(blocks)