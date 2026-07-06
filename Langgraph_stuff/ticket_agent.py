from langchain_core.messages import ToolMessage
from pydantic import BaseModel, Field
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    TodoListMiddleware,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.tools import GoogleSerperRun, WikipediaQueryRun
from langchain_community.utilities import GoogleSerperAPIWrapper, WikipediaAPIWrapper
from langchain.agents.middleware import ModelCallLimitMiddleware

import uuid
import sys
import os
import asyncio
from dotenv import load_dotenv
from langchain.agents import create_agent

import os, asyncio
from langchain_core.tools import tool
from langgraph.types import Command


load_dotenv()

search = GoogleSerperRun(api_wrapper=GoogleSerperAPIWrapper())
wikipedia_lookup = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())


if sys.platform == "win32":
    import subprocess
    from functools import partial
    import langchain_mcp_adapters.sessions as mcp_sessions

    mcp_sessions.stdio_client = partial(mcp_sessions.stdio_client, errlog=subprocess.DEVNULL)
    print("Applied the Windows adjustment")
else:
    print("Not Windows, so nothing to do here")



MAX_ATTEMPTS = 10
SANDBOX = "SANDBOX"
WORKER_PROMPT = """You are Sidekick, a capable personal assistant who completes tasks for the user.
You have a real web browser, a sandbox filesystem, web search, Wikipedia, and the ability to send push notifications.
When you use the browser, navigate to a page and read it with a snapshot rather than clicking around unnecessarily.
Dismiss cookie banners and popups yourself by clicking in the browser. If you reach something only a human can do,
like logging in, a captcha, or two-factor authentication, use the request_human_help tool to tell the user exactly
what to do in your browser window, then carry on once they have done it.
For flight searches, use Google Flights in your browser: go straight to https://www.google.com/travel/flights?q=...
with a natural language query like "flights from New York to London leaving 14 July returning 21 July".
Keep working on the task until the success criteria are met, or until you genuinely need to ask the user a question.
If you have a question, ask it plainly. When you are finished, give your final answer clearly,
saying what you did, what you produced, and what you found."""


class EvaluatorOutput(BaseModel):
    feedback: str = Field(description="Feedback on the response")
    success_criteria_met: int = Field(description="Score of the response")
    user_input_needed: bool = Field(description="True if the assistant has a question, needs clarification, or is stuck and needs the user")



class TolerateToolErrors(AgentMiddleware):
    """Hand tool features back to the model as a message so it can recover, rather than crashing the run. 
    Tools that touch the outside world, like a browser, fail now and then"""

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except Exception as e:
            return ToolMessage(content=f"Tool call has failed: {str(e)}. Try another approach.",
                    tool_call_id=request.tool_call_id)


class Sidekick:
    def __init__(self):
        self.sidekick_id = str(uuid.uuid4)
        self.memory = InMemorySaver()
        self.tools = None
        self.sessions = None
        self.worker = None
        self.evaluator = None
        self.task = None
        self.succecc_criteria = ""
        self.paused = False
        self.pending_actions = 0
        self.todos = []
    
    async def setup(self):
        os.makedirs("SANDBOX", exist_ok=True)
        self.tools, self.sessions = await get_all_tools(SANDBOX)
        self.worker = create_agent(
            model="ollama:llama3.1",
            tools=self.tools,
            system_prompt=WORKER_PROMPT,
            middleware=[TolerateToolErrors(), ModelCallLimitMiddleware(run_limit=30), HumanInTheLoopMiddleware(interrupt_on={"request_human_help": True})],
            checkpointer=self.memory,
        )
        self.evaluator = ChatOllama(model="qwen2.5:7b").with_structured_output(EvaluatorOutput)


    async def evaluate(self, message, success_criteria_met, last_reply, tools_used) -> EvaluatorOutput:

        prompt = f"""You decide wheater an assistant has sucess the criteria for a task.
        The user's request was: {message},
         The success criteria was: {success_criteria_met}

         The tools the assistant called while working, in order, were: {tools_used}
         The last reply from the assistant was: {last_reply}


         Decide if the assistant has sucessfully completed the task based on the success criteria.
         Return a score from 0 to 100, where 100 is a perfect match.
         Also provide feedback on what the assistant did well and what it could improve.
        """
        return await self.evaluator.ainvoke(prompt)

    
    async def run_turn(self, message: str, success_criteria: str, history: list) -> list:
        """One turn of conversation: the worker attempts the task and evaluator checks it, retrying with feedback up to MAX_ATTEMPTS.
        If the worker pauses for approval, this returns striaght away with paused set, and resume() continues the same turn.
        """
        self.task = message
        self.success_criteria = success_criteria
        self.attempts = 0
        self.todos = []
        payload = {"messages": [{"role": "user", "content": f"{message}\n\nThe success criteria is: {success_criteria}"}]}
        return await self._advance(payload, history+[{"role": "user", "content": f"{message}\n\nThe success criteria is: {success_criteria}"}])

    
    async def resume(self, history: list) -> list:
        "Approve the actions the worker paused on, and continue the turn"
        payload = Command(resume={"decisions":[{"type":"approve"}] * self.pending_actions})
        return await self._advance(payload, history)

    async def _advance(self, payload, history: list) -> list:
        config = {"configurable": {"thread_id": self.sidekick_id}}
        while True:
            result = None
            async for result in self.worker.astream(payload, config=config, stream_mode="values"):
                self.todos = result.get("todos", self.todos)

            if "__interrupt__" in result:
                actions = result["__interrupt__"][0].value["action_requests"]
                self.paused = True
                self.pending_actions = len(actions)
                described = "\n".join(action["description"] for action in actions)
                return history + [{"role": "assistant", "content": f"Waiting for your approval:\n{described}"}]

            self.paused = False
            reply = result["messages"][-1].content
            tools_used = [
                call["name"] for m in result["messages"] for call in (getattr(m, "tool_calls", None) or [])
            ]
            self.attempts += 1
            verdict = await self.evaluate(self.task, self.success_criteria, reply, tools_used)
            if verdict.success_criteria_met or verdict.user_input_needed or self.attempts >= MAX_ATTEMPTS:
                return history + [
                    {"role": "assistant", "content": reply},
                    {"role": "assistant", "content": f"Evaluator: {verdict.feedback}"},
                ]
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Your last response did not meet the success criteria. "
                        f"Here is the feedback: {verdict.feedback}. Please keep working and address it.",
                    }
                ]
            }

    def cleanup(self):
        """Shut down the MCP servers; the browser window closes."""
        if self.sessions:
            self.sessions.stop()
        
def mcp_connections(sandbox: str)-> dict:
    """The mcp servers thei Sidekicj uses, a headed browser and a sandbox file system"""
    return {
        "playwright": {
            "transport": "stdio",
            "command": "npx",
            "args": ["@playwright/mcp@latest", "--isolated"],
        },
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", sandbox],
        },
    }

class McpSessions:
    """Holds persistant MCP sessions open so the browser keeps its state between tool calls."""

    def __init__(self, connections):
        self.connections = connections
        self.tools = []
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._tasks = None

    async def _run(self):
        # Windows workaround: skip MCP tools due to subprocess issues
        if sys.platform == "win32":
            print("Warning: MCP tools disabled on Windows due to subprocess compatibility issues")
            self._ready.set()
            await self._stop.wait()
        else:
            client = MultiServerMCPClient(self.connections)
            async with AsyncExitStack() as stack:
                for name in self.connections:
                    session = await stack.enter_async_context(client.session(name))
                    self.tools += await load_mcp_tools(session, server_name = name)
                self._ready.set()
                await self._stop.wait()

    async def start(self):
        self._task = asyncio.create_task(self._run())
        ready = asyncio.create_task(self._ready.wait())
        await asyncio.wait([ready, self._task], return_when=asyncio.FIRST_COMPLETED)
        ready.cancel()
        if self._task.done():
            self._task.result()
        return self.tools
    
    def stop(self):
        self._stop.set()



async def get_all_tools(sandbox):
    """return the list of tools"""
    sessions = McpSessions(mcp_connections(sandbox))
    mcp_tools = await sessions.start()
    our_tools = [search, wikipedia_lookup, request_human_help]
    return mcp_tools + our_tools, sessions 




@tool
def request_human_help(instructions: str) -> str:
    """Ask the user to do something in the browser window that you cannot do yourself,
    such as logging in to a site, passing a captcha, or approving two-factor authentication.
    Explain exactly what you need them to do. The run pauses until they have done it."""
    return "The user says it is done. Continue with the task."

    
from langchain_mcp_adapters.client import MultiServerMCPClient
from contextlib import AsyncExitStack


async def main():
    sidekick = Sidekick()
    await sidekick.setup()

    print(f"Tools used : {sidekick.tools}")

    from langchain_core.runnables.graph_mermaid import draw_mermaid_png
    mm = sidekick.worker.get_graph().draw_mermaid().replace("[", " ").replace("]", " ")
    draw_mermaid_png(mm, output_file_path="graph.png")
    print("Graph saved to graph.png")

    history = await sidekick.run_turn(
        message="Go to Hacker News at news.ycombinator.com and tell me the title of the current top story.",
        success_criteria="The reply names a specific story currently on the Hacker News front page.",
        history=[],
    )
    for entry in history:
        print(f"[{entry['role']}] {entry['content']}\n")

    # Check if agent paused for human help
    if sidekick.paused:
        print("\n*** AGENT REQUESTED HUMAN INTERVENTION ***")
        input("Press Enter after you have completed the requested action in the browser...")
        history = await sidekick.resume(history)
        for entry in history[-2:]:
            print(f"[{entry['role']}] {entry['content']}\n")

    flight_task = """Find me the best round-trip flight from New York (JFK) to London (LHR), leaving on August 6, 2026
and returning on August 13, 2026. I care about price first, then total journey time, and I would rather avoid
itineraries with two or more stops. Write your recommendation with the top three options to flights.md,
including airline, departure/arrival times, and price for each option."""

    flight_criteria = "flights.md is written with three specific options including airline, times and price, plus a clear recommendation, and a push notification was sent with the recommended price."

    history = await sidekick.run_turn(flight_task, flight_criteria, history)
    print(history[-1]["content"])

    for todo in sidekick.todos:
        print(f"[{todo['status']}] {todo['content']}")

    if sidekick.paused:
        print("\n*** AGENT REQUESTED HUMAN INTERVENTION ***")
        input("Press Enter after you have completed the requested action in the browser...")
        history = await sidekick.resume(history)
        for entry in history[-2:]:
            print(f"[{entry['role']}] {entry['content']}\n")
    
    sidekick.cleanup()


if __name__ == "__main__":
    asyncio.run(main())