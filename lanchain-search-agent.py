from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()
from langchain.agents import create_agent

# from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by an agent."""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used to generate the answer",
    )


llm = ChatOllama(model="gemma4:cloud")

tools = [TavilySearch()]
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)


def main():
    result = agent.invoke({"messages": [HumanMessage(content="what is CJP India?")]})
    print(result)


if __name__ == "__main__":
    main()
