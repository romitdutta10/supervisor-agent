from langchain_core.prompts.chat import ChatPromptTemplate,MessagesPlaceholder
from langchain_openai import  ChatOpenAI
# from langgraph.prebuilt import create_react_agent
# from langchain.agents import create_react_agent
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command
from langchain_core.messages import HumanMessage, SystemMessage,AIMessage
import logging

from src.states.agent_state import AgentState
from src.tools.booking_tools import check_availability_by_doctor, check_availability_by_specialization, set_appointment, cancel_appointment, reschedule_appointment
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("multi_agents")

load_dotenv()

llm = ChatOpenAI(temperature=0, model_name="gpt-4o")

def create_agent(llm:ChatOpenAI,tools:list,system_prompt:str):
    system_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    system_prompt
                ),
                ("placeholder", "{messages}"),
            ]
        )
    agent = create_react_agent(model=llm,tools=tools,prompt=system_prompt)
    return agent

information_agent = create_agent(
                        llm=llm,
                        tools=[check_availability_by_doctor,check_availability_by_specialization],
                        system_prompt = "You are specialized agent to provide information related to availbility of doctors or any FAQs related to hospital based on the query. You have access to the tool.\n Make sure to ask user politely if you need any further information to execute the tool.\n For your information, Always consider current year is 2024."
                )

booking_agent = create_agent(
                        llm=llm,
                        tools=[set_appointment,cancel_appointment,reschedule_appointment],
                        system_prompt = "You are specialized agent to set, cancel or reschedule appointment based on the query. You have access to the tool.\n Make sure to ask user politely if you need any further information to execute the tool.\n For your information, Always consider current year is 2024.\n\nIMPORTANT: The patient's identification number will be provided in the conversation. Use it directly for all booking operations. Do NOT ask the user for their ID number again."
                )

def information_node(state: AgentState):
    result = information_agent.invoke(state)
    return Command(
        update={
            "messages": state["messages"] + [
                AIMessage(content=result["messages"][-1].content, name="information_node")
            ]
        },
        goto="supervisor",
    )

def booking_node(state: AgentState):
    logger.info(f"=== BOOKING NODE ===")
    logger.info(f"Patient ID number from state: {state.get('id_number', 'NOT PROVIDED')}")
    
    # Inject id_number into the messages so the agent can reference it
    messages_with_context = state["messages"].copy()
    
    # Add a system message with the id_number if not already present
    has_id_context = any("identification number" in str(msg.content).lower() for msg in messages_with_context if hasattr(msg, 'content'))
    
    if not has_id_context:
        id_msg = f"Note: The patient's identification number is {state['id_number']}. Use this when making, canceling, or rescheduling appointments."
        logger.info(f"Injecting ID context: {id_msg}")
        messages_with_context.append(HumanMessage(content=id_msg))
    else:
        logger.info("ID context already present in messages")
    
    state_with_context = {**state, "messages": messages_with_context}
    result = booking_agent.invoke(state_with_context)
    
    logger.info(f"Booking agent response: {result['messages'][-1].content[:100]}...")
    
    return Command(
        update={
            "messages": state["messages"] + [
                AIMessage(content=result["messages"][-1].content, name="booking_node")
            ]
        },
        goto="supervisor",
    )