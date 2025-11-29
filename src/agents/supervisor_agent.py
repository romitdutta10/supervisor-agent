from langchain_openai import ChatOpenAI
from typing_extensions import Annotated
from typing import Literal, TypedDict
from langgraph.types import Command
import logging

from src.states.agent_state import AgentState
from langchain_core.messages import HumanMessage, SystemMessage,AIMessage

from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("supervisor_agent")

load_dotenv()

llm = ChatOpenAI(temperature=0, model_name="gpt-4o")


members_dict = {'information_node':'specialized agent to provide information related to availbility of doctors or any FAQs related to hospital.','booking_node':'specialized agent to only to book, cancel or reschedule appointment'}
options = list(members_dict.keys()) + ["FINISH"]
worker_info = '\n\n'.join([f'WORKER: {member} \nDESCRIPTION: {description}' for member, description in members_dict.items()]) + '\n\nWORKER: FINISH \nDESCRIPTION: If User Query is answered and route to Finished'

system_prompt = (
    "You are a supervisor tasked with managing a conversation between following workers. "
    "### SPECIALIZED ASSISTANT:\n"
    f"{worker_info}\n\n"
    "Your primary role is to help the user make an appointment with the doctor and provide updates on FAQs and doctor's availability. "
    "If a customer requests to know the availability of a doctor or to book, reschedule, or cancel an appointment, "
    "delegate the task to the appropriate specialized workers. Given the following user request,"
    " respond with the worker to act next. Each worker will perform a task and respond with their results and status.\n\n"
    "IMPORTANT ROUTING RULES:\n"
    "1. If the user's original request has been answered (availability shown OR appointment already made/canceled/rescheduled), route to FINISH.\n"
    "2. If the user asks to book but no availability matches their time, route to FINISH (inform them and finish).\n"
    "3. Only route to booking_node if the user explicitly requests to book with a specific time.\n"
    "4. Once workers have responded, evaluate if the conversation is complete before routing again.\n"
    "5. Do NOT keep routing to the same worker repeatedly - this causes infinite loops.\n"
    "When the query has been addressed or the user has all the information they need, respond with FINISH."
     )

class Router(TypedDict):
    """Worker to route to next. If no workers needed, route to FINISH. and provide reasoning for the routing"""

    next: Annotated[Literal[*options], ..., "worker to route to next, route to FINISH"]
    reasoning: Annotated[str, ..., "Support proper reasoning for routing to the worker"]

def supervisor_node(state: AgentState) -> Command[Literal[*list(members_dict.keys()), "__end__"]]:
    logger.info(f"=== SUPERVISOR DECISION CYCLE ===")
    logger.info(f"Total messages in state: {len(state['messages'])}")
    
    messages = [
        {"role": "system", "content": system_prompt},
    ]
    
    # Convert state messages to role-based format (keep last 10 messages for context)
    for msg in state["messages"][-10:]:
        if msg.name is None:
            messages.append({"role": "user", "content": msg.content})
        else:
            messages.append({"role": "assistant", "content": msg.content})
    
    # Check for repeated worker calls
    worker_sequence = [msg.name for msg in state["messages"][-6:] if msg.name is not None]
    logger.info(f"Recent worker sequence (last 6 msgs): {worker_sequence}")
    
    repeated_calls = len(worker_sequence) > 0 and all(w == worker_sequence[0] for w in worker_sequence[-3:]) and len(worker_sequence) >= 3
    
    if repeated_calls:
        # If same worker called 3+ times in a row, force FINISH
        logger.warning(f"LOOP DETECTED: Worker '{worker_sequence[0]}' called 3+ times in a row. Forcing FINISH.")
        goto = "__end__"
        return Command(goto=goto, update={"next": goto, 'cur_reasoning': f"Forced finish: {worker_sequence[0]} called multiple times without progress"})
    
    # Add context message about previous responses
    last_assistant_message = None
    last_worker_name = None
    for msg in reversed(state["messages"]):
        if msg.name is not None:  # Assistant messages have names
            last_assistant_message = msg.content
            last_worker_name = msg.name
            break
    
    if last_assistant_message:
        logger.info(f"Last worker response from '{last_worker_name}': {last_assistant_message[:150]}...")
        messages.append({
            "role": "user", 
            "content": f"Based on this response, should we continue with another worker or finish? Previous response: {last_assistant_message[:200]}..."
        })
    
    logger.info(f"Calling LLM with {len(messages)} messages for routing decision...")
    response = llm.with_structured_output(Router).invoke(messages)
    goto = response["next"]
    reasoning = response["reasoning"]
    
    logger.info(f"LLM Decision: goto='{goto}', reasoning='{reasoning}'")
    
    if goto == "FINISH":
        logger.info("Router decided FINISH - converting to __end__")
        goto = "__end__"
    
    logger.info(f"Final route: {goto}")
    return Command(goto=goto, update={"next": goto, 'cur_reasoning': reasoning})