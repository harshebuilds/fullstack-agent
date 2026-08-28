from typing import TypedDict, Annotated
import operator
import re
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage

from sandbox_tools import write_file, read_file, list_files, run_shell_command

def strip_think_tags(text: str) -> str:
    """Remove any <think>...</think> reasoning blocks a thinking model might leak into content."""
    if not text:
        return text
    # Remove complete think blocks
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Remove any stray/incomplete tags left behind
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()

TOOLS = [write_file, read_file, list_files, run_shell_command]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    steps_taken: int

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434", temperature=0)
llm_plain = llm                       # no tools bound - physically can't call a tool
llm_with_tools = llm.bind_tools(TOOLS)  # tools bound - for the execution loop

MAX_STEPS = 40

def plan_node(state: AgentState) -> AgentState:
    print("\n=== PLANNING ===")
    response = llm_plain.invoke(state["messages"])
    cleaned_response = response.model_copy(update={"content": strip_think_tags(response.content)})
    print(cleaned_response.content)
    return {"messages": [cleaned_response]}

def agent_node(state: AgentState) -> AgentState:
    print(f"\n=== Agent thinking (step {state['steps_taken'] + 1}/{MAX_STEPS}) ===")
    response = llm_with_tools.invoke(state["messages"])
    cleaned_response = response.model_copy(update={"content": strip_think_tags(response.content)})
    if cleaned_response.content:
        print("Model says:", cleaned_response.content[:500])
    return {"messages": [cleaned_response], "steps_taken": state["steps_taken"] + 1}

def tool_node(state: AgentState) -> AgentState:
    last_message = state["messages"][-1]
    results = []
    for call in last_message.tool_calls:
        print(f"--> Tool: {call['name']}({call['args']})")
        tool_fn = TOOLS_BY_NAME[call["name"]]
        result = tool_fn.invoke(call["args"])
        print(f"--> Result: {str(result)[:300]}")
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if state["steps_taken"] >= MAX_STEPS:
        print("\n!!! Hit max steps safety limit !!!")
        return "stop"
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"
    return "stop"

graph = StateGraph(AgentState)
graph.add_node("plan", plan_node)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

graph.set_entry_point("plan")           # ALWAYS start with planning
graph.add_edge("plan", "agent")          # after plan, move into execution loop
graph.add_conditional_edges("agent", should_continue, {"use_tool": "tools", "stop": END})
graph.add_edge("tools", "agent")

app = graph.compile()

SYSTEM_PROMPT = """You are an autonomous fullstack coding agent working inside a sandboxed project folder.

You work in two phases:
PHASE 1 - PLANNING: You will be asked to think first. Respond with ONLY a short numbered plan (plain text). Do not write any code yet.
PHASE 2 - EXECUTION: After planning, you will execute your plan step by step using tools (write_file, read_file, list_files, run_shell_command).
- After writing any code, RUN it to verify it works before moving on.
- If something errors, read the error, fix it, and re-run until it works.
- Announce which step you're doing as you go.
- Only give a final plain text summary (no tool call) once everything is built AND verified working."""

initial_task = HumanMessage(content=(
    "Build a simple Python script called greet.py that has a function greet(name) "
    "which returns a personalized greeting string. Then write a small test file test_greet.py "
    "using Python's built-in unittest that checks greet('World') returns 'Hello, World!'. "
    "Run the tests and confirm they pass."
))

result = app.invoke({
    "messages": [
        SystemMessage(content=SYSTEM_PROMPT),
        initial_task,
        HumanMessage(content="First, give me your numbered plan for this task. Do not use any tools yet, just the plan as plain text.")
    ],
    "steps_taken": 0
})

print("\n=== FINAL SUMMARY ===")
print(result["messages"][-1].content)