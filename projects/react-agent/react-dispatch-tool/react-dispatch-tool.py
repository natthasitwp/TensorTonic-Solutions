def invoke_tool_call(action: str, action_input: str, tools: dict) -> str:
    """
    Returns the tool observation or unknown-tool message as a string.
    """
    if not action in tools.keys():
        return f"Unknown tool: {action}"
    result = tools[action](action_input)
    return f"{result}"