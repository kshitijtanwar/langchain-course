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
from langchain_google_genai import ChatGoogleGenerativeAI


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


# llm = ChatOllama(model="gemma4:cloud")
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

tools = [TavilySearch()]
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)


def main():
    result = agent.invoke({"messages": [HumanMessage(content="what is Cockroach Janta Party? Explain me what happened and what it lead to in recent days.")]})
    print(result)


if __name__ == "__main__":
    main()
