from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

class AgentState(TypedDict):
    task: str
    thought: str
    step_count: int

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434", temperature=0.3)

def think_node(state: AgentState) -> AgentState:
    print(f"\n--- Thinking (step {state['step_count'] + 1}) ---")
    response = llm.invoke(
        f"Task: {state['task']}\n"
        f"Previous thought: {state['thought']}\n"
        f"Add ONE new short idea building on the previous thought."
    )
    print(response.content)
    return {
        "thought": state["thought"] + "\n" + response.content,
        "step_count": state["step_count"] + 1,
    }

# This is the "decider" - looks at state, returns a STRING naming which edge to take
def should_continue(state: AgentState) -> str:
    if state["step_count"] >= 3:
        return "stop"
    return "continue"

graph = StateGraph(AgentState)
graph.add_node("think", think_node)
graph.set_entry_point("think")

# conditional edge: after "think", call should_continue, 
# then route based on what string it returns
graph.add_conditional_edges(
    "think",
    should_continue,
    {
        "continue": "think",  # loop back to itself
        "stop": END,
    }
)

app = graph.compile()

result = app.invoke({"task": "Build a todo list app", "thought": "", "step_count": 0})
print("\n--- Final State ---")
print(result["thought"])