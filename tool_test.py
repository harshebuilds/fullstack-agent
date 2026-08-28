from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

@tool
def write_file(filepath: str, content: str) -> str:
    """Write content to a file at the given filepath. Creates the file if it doesn't exist, overwrites if it does."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully wrote {len(content)} characters to {filepath}"

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434", temperature=0)
llm_with_tools = llm.bind_tools([write_file])

messages = [
    SystemMessage(content="You are an agent that MUST use the provided tools to take actions. Never just describe what you would do - actually call the tool."),
    HumanMessage(content="Create a file called hello.py and write a code to add two integers in it."),
]

response = llm_with_tools.invoke(messages)
print("Content:", repr(response.content))
print("Tool calls:", response.tool_calls)

# THIS is the missing piece - actually execute what the model requested
if response.tool_calls:
    for call in response.tool_calls:
        print(f"\nExecuting: {call['name']} with args {call['args']}")
        if call["name"] == "write_file":
            result = write_file.invoke(call["args"])
            print("Result:", result)