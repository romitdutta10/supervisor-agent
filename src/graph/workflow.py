from langgraph.graph import START, StateGraph
from langgraph.graph import MessagesState, END
from IPython.display import Image, display
from src.agents.multi_agents import booking_node, information_node
from src.agents.supervisor_agent import supervisor_node
from src.states.agent_state import AgentState
from dotenv import load_dotenv

load_dotenv()

class Workflow:

    def __init__(self):
        pass

    def fetch_graph(self):
        builder = StateGraph(AgentState)
        builder.add_edge(START, "supervisor")
        builder.add_node("supervisor", supervisor_node)
        builder.add_node("information_node", information_node)
        builder.add_node("booking_node", booking_node)
        
        # Workers route back to supervisor
        builder.add_edge("information_node", "supervisor")
        builder.add_edge("booking_node", "supervisor")
        
        # Supervisor uses Command to route - it handles routing internally
        # The supervisor can return Command(goto="information_node"), Command(goto="booking_node"), or Command(goto="__end__")
        
        graph = builder.compile()

        # Show the workflow
        display(Image(graph.get_graph().draw_mermaid_png()))

        graph.get_graph().draw_mermaid_png(output_file_path="supervisor.png")

        return graph