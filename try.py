import os
from typing import Annotated, TypedDict
import operator
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

@tool
def create_dir(dirpath: str) -> str:
    """Create a directory. If it already exists, do nothing."""
    os.makedirs(dirpath, exist_ok=True)
    return f"Created directory: {dirpath}"

TOOLS = [create_dir]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434", temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)

def agent_node(state: AgentState)->str:
    print(f"Thinking")
    response = llm_with_tools.invoke(state["messages"])
    if response.content:
        print("Model says:", response.content)
    return {"messages": [response]}

def tool_node(state: AgentState)->AgentState:
    last_message = state["messages"][-1]
    results = []
    for call in last_message.tool_calls:
        tool_fn = TOOLS_BY_NAME[call["name"]]
        result = tool_fn.invoke(call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}

def should_continue(state: AgentState)->str:
    last_message = state["messages"][-1]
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

result = app.invoke({
     "messages":[
          SystemMessage(content=(
                "You are a coding agent with directory tool."
                "To create a folder, use the create_dir tool."
                 "Only give a final plain text summary (no tool call) once the code runs clean."
        )),
        HumanMessage(content=(
                "Create a directory called 'test_dir' in the current working directory. And then create a subdirectory called 'sub_dir' inside 'test_dir'."
        ))
     ]
})

print("Done")