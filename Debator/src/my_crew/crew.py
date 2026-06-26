from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent


@CrewBase
class Debate():
    """Debate crew"""

    agents = 'config/agents.yaml'
    tasks = 'config/tasks.yaml'

    @agent
    def debator(self) -> Agent:
        return Agent(config=self.agents_config['debator'],verbose=True)

    @agent
    def judge(self) -> Agent:
        return Agent(config=self.agents_config['judge'],verbose=True)

    @task
    def propose(self) -> Task:
        return Task(config=self.tasks_config['propose'])

    @task
    def oppose(self) -> Task:
        return Task(config=self.tasks_config['oppose'])

    @task
    def decide(self) -> Task:
        return Task(config=self.tasks_config['decide'])

    @crew
    def crew(self) -> Crew:
        """Creates the MyCrew crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
