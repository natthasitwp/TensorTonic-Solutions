import re

ABSTENTION_ANSWER = "I don't know based on the provided context."
CITATION_PATTERN = r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]"


def validate_citations(answer, retrieved_ids):
    ids = re.findall(CITATION_PATTERN, answer)
    citations = list(dict.fromkeys(re.findall(CITATION_PATTERN, answer)))
    
    if not citations or not set(citations) <= set(retrieved_ids):
        return {"answer": ABSTENTION_ANSWER, "citations": []}

    return {"answer": answer.strip(), "citations": citations}