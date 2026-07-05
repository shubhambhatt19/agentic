import asyncio
from dotenv import load_dotenv
load_dotenv(override=True)

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langchain_community.tools import GoogleSerperRun, WikipediaQueryRun
from langchain_community.tools import GoogleSerperRun
from langchain_community.utilities import GoogleSerperAPIWrapper, WikipediaAPIWrapper
from langchain_core.tools import tool

# search and wikipedia tools
search = GoogleSerperRun(api_wrapper=GoogleSerperAPIWrapper())
wikipedia_lookup = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())


# simple worker agent
# simple_worker = create_agent(model = "ollama:qwen2.5:7b",tools=[search, wikipedia_lookup])
# reply = await ask(simple_worker, "search who won the last day fifa match")


async def ask(worker, message):
    config = {'configurable': {'thread_id': '1'}}
    result = await worker.ainvoke({"messages": [{"role": "user", "content": message}], "config": config})
    return result["messages"][-1].content


# book meeting
@tool
def book_meeting(person: str, day: str) -> str:
    """book a meeting with person on a given day."""
    return f"Meeting booked with {person} on {day}"


if __name__ == "__main__":
    print("Entered __main__ block")
    print("Starting script...")
    
    # Create agent
    print("Creating agent...")
    approval_agent = create_agent(
        model = "ollama:qwen2.5:7b",
        tools=[book_meeting],
        system_prompt="You are a helpful assistant that can book meetings for you.",
        middleware= [HumanInTheLoopMiddleware(interrupt_on={"book_meeting":True})],
        checkpointer=InMemorySaver()
    )
    print("Agent created")
    
    # Invoke agent to trigger the approval step
    config = {"configurable": {"thread_id": "approval_check"}}
    print("Config set:", config)
    print("Invoking agent...")
    result = approval_agent.invoke({"messages": [{"role": "user", "content": "book a meeting with samuel for next Friday"}]}, config=config)

    print("Agent invocation completed")
    print("Result keys:", result.keys() if isinstance(result, dict) else type(result))
    # Check if interrupted (waiting for approval)
    if "__interrupt__" in result:
        interrupt = result["__interrupt__"][0]
        print("The agent paused and is asking for approval")
        print(interrupt.value["action_requests"][0]["description"])

        # Ask user for decision
        decision = input("Do you approve? (yes/no): ").strip().lower()

        if decision == "yes":
            resumed = asyncio.run(approval_agent.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), config))
            print(resumed["messages"][-1].content)
        else:
            resumed = asyncio.run(approval_agent.ainvoke(Command(resume={"decisions": [{"type": "reject"}]}), config))
            print(resumed["messages"][-1].content)
    else:
        print("No approval needed - task completed directly")
        print(result["messages"][-1].content)