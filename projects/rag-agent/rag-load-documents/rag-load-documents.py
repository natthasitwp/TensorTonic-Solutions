def chunk_document(text, chunk_size, overlap):
    """
    Returns: normalized overlapping text chunks
    """
    tokens = text.split()
    chunks = [] 
    for i in range(0,len(tokens) - overlap,chunk_size-overlap):
        chunks.append(" ".join(tokens[i:i+chunk_size]))
    return chunks