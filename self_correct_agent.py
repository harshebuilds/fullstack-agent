import subprocess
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
def run_python_file(filepath: str) -> str:
    """Execute a Python file and return its console output, including any errors. ALWAYS use this after writing Python code to verify it works."""
    try:
        result = subprocess.run(
            ["python", filepath],
            capture_output=True,
            text=True,
            timeout=10
        )
        output = f"STDOUT:\n{result.stdout}"
        if result.stderr:
            output += f"\nSTDERR (errors):\n{result.stderr}"
        output += f"\nExit code: {result.returncode}"
        return output
    except subprocess.TimeoutExpired:
        return "ERROR: Script took too long to run (over 10 seconds) - possible infinite loop."

TOOLS = [write_file, read_file, run_python_file]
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
    if state["steps_taken"] >= 10:  # bumped up since fix-loop needs more room
        return "stop"
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"
    return "stop"

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"use_tool": "tools", "stop": END})
graph.add_edge("tools", "agent")

app = graph.compile()

# Deliberately ask for something with a decent chance of a bug on first try
result = app.invoke({
    "messages": [
        SystemMessage(content=(
            "You are a coding agent with file and execution tools. "
            "When writing Python code, you MUST run it using run_python_file to verify it works. "
            "If there's an error, read the error carefully, fix the code with write_file, and run it again. "
            "Keep fixing until it runs successfully with no errors. "
            "Only give a final plain text summary (no tool call) once the code runs clean."
        )),
        HumanMessage(content=(
            "Create a file called calc.py that defines a function divide(a, b) that divides a by b, "
            "and at the bottom of the file, call it with divide(10, 5) and print the result. "
            "Then run it and make sure it works correctly - handle any errors gracefully instead of crashing."
        ))
    ],
    "steps_taken": 0
})

print("\n=== DONE ===")
print(result["messages"][-1].content)