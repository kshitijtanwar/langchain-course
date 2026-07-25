from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()
from langchain.agents import create_agent
# from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch


llm = ChatOllama(model="qwen3.5:0.8b", temperature=0)

tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="which Country won the FIFA final for 2026?")]}
    )
    print(result)


if __name__ == "__main__":
    main()
