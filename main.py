
from langchain_core.messages import HumanMessage, SystemMessage,AIMessage
from dotenv import load_dotenv

from src.graph.workflow import Workflow


load_dotenv()

def main():
    print("Hello from supervisor-agent!")
    workflow = Workflow()
    graph = workflow.fetch_graph()
    inputs = [
        HumanMessage(
            content='can you check and make a booking if any cosmetic dentist available on 8 August 2024 at 10:30 AM?')
    ]

    config = {"configurable": {"thread_id": "1", "recursion_limit": 10}}

    state = {'messages': inputs, 'id_number': '10232303'}
    result = graph.invoke(input=state, config=config)
    print("Final Output:")
    print(result)
    print("\n" + "="*80)
    print("CONVERSATION HISTORY:")
    print("="*80)
    for i, msg in enumerate(result['messages'], 1):
        sender = msg.name if msg.name else "User"
        print(f"\n[{i}] {sender.upper()}:")
        print(f"{msg.content}")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
