from langgraph.graph import END, START, StateGraph
from forge.agents.architect import ArchitectAgent
from forge.agents.pm import ProjectManagerAgent
from forge.graph.state import ForgeState
from forge.llm.gateway import ModelGateway


def build_planning_graph(gateway: ModelGateway):
    pm_agent = ProjectManagerAgent(gateway=gateway)
    architect_agent = ArchitectAgent(gateway=gateway)

    def pm_node(state: ForgeState) -> dict:
        plan = pm_agent.run(state["objective"])
        return {
            "project_plan": plan,
            "current_step": "architect",
        }

    def architect_node(state: ForgeState) -> dict:
        if state["project_plan"] is None:
            raise ValueError("Cannot run ArchitectAgent without a ProjectPlan in state.")
        architecture = architect_agent.run(
            objective=state["objective"],
            plan=state["project_plan"],
        )
        return {
            "architecture": architecture,
            "current_step": "complete",
        }

    workflow = StateGraph(ForgeState)
    workflow.add_node("pm", pm_node)
    workflow.add_node("architect", architect_node)

    workflow.add_edge(START, "pm")
    workflow.add_edge("pm", "architect")
    workflow.add_edge("architect", END)

    return workflow.compile()
