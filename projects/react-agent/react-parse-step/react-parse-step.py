def parse_react_step(text: str) -> dict:
    """
    Returns thought, action, action_input, and final_answer in a dictionary.
    """
    lines = text.splitlines()
    result = {
        "thought": None,
        "action": None,
        "action_input": None,
        "final_answer": None,
    }
    for line in lines:
        word = line.split(":",1)
        label = word[0].strip().replace(" ", "_").lower()
        if label in result.keys() and result[label] is None:
            text = word[1].strip()
            result[label] = text
        
    return result 