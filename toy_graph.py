from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

# 1. Define the "notebook" shape - what data flows through the graph
class AgentState(TypedDict):
    task: str          # what user asked for
    thought: str        # the LLM's response
    step_count: int      # how many times we've looped

# 2. Set up the LLM
llm = ChatOllama(
    model="qwen3:8b",
    base_url="http://localhost:11434",
    temperature=0.2,
)

# 3. Define a node - just a normal python function
def think_node(state: AgentState) -> AgentState:
    print(f"\n--- Thinking (step {state['step_count'] + 1}) ---")
    response = llm.invoke(f"Task: {state['task']}\nGive a one sentence plan.")
    return {
        "thought": response.content,
        "step_count": state["step_count"] + 1,
    }

# 4. Build the graph
graph = StateGraph(AgentState)
graph.add_node("think", think_node)
graph.set_entry_point("think")
graph.add_edge("think", END)   # after think, just stop (for now)

app = graph.compile()

# 5. Run it
result = app.invoke({"task": "Build a todo list app", "thought": "", "step_count": 0})
print("\n--- Final State ---")
print(result)