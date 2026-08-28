from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

@tool
def write_file(filepath: str, content: str) -> str:
    """Write content to a file. Creates or overwrites."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {filepath}"

@tool
def read_file(filepath: str) -> str:
    """Read a file's content."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: {filepath} not found"

@tool
def list_files(directory: str = ".") -> str:
    """List files in a directory."""
    import os
    return "\n".join(os.listdir(directory))

TOOLS = [write_file, read_file, list_files]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    steps_taken: int

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434", temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)

def agent_node(state: AgentState) -> AgentState:
    print(f"\n=== Agent thinking (step {state['steps_taken'] + 1}) ===")
    response = llm_with_tools.invoke(state["messages"])
    if response.content:
        print("Model says:", response.content)
    return {"messages": [response], "steps_taken": state["steps_taken"] + 1}

def tool_node(state: AgentState) -> AgentState:
    last_message = state["messages"][-1]
    results = []
    for call in last_message.tool_calls:
        print(f"--> Executing tool: {call['name']}({call['args']})")
        tool_fn = TOOLS_BY_NAME[call["name"]]
        result = tool_fn.invoke(call["args"])
        print(f"--> Result: {result}")
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}

def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if state["steps_taken"] >= 8:
        return "stop"
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"
    return "stop"

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {"use_tool": "tools", "stop": END}
)
graph.add_edge("tools", "agent")

app = graph.compile()

result = app.invoke({
    "messages": [
        SystemMessage(content="You are a coding agent with file tools. Complete the user's request fully, then give a short final summary in plain text with no tool call."),
        HumanMessage(content="Create a file called notes.txt with a short 2-line poem about robots. Then read it back to confirm it's correct.")
    ],
    "steps_taken": 0
})

print("\n=== DONE ===")
print(result["messages"][-1].content)