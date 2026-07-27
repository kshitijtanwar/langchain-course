from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain.agents import create_agent
from pydantic import BaseModel, Field
from langsmith import traceable

load_dotenv()


MAX_ITERATIONS = 10
model = "gemini-3.5-flash"


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the query")
    


@tool
def get_product_price(product: str) -> float:
    """Get the price of the product from the catalog and return it as a float."""
    print(f">>Executing get_product_price with product: {product}")
    products = {
        "laptop": 999.99,
        "smartphone": 699.99,
        "headphones": 199.99,
        "monitor": 299.99,
    }
    return products.get(product, 0.0)


@tool
def apply_discount(tier: str, price: float) -> float:
    """Apply a discount based on the tier and return the discounted price.
    Available tiers: gold (20% off), silver (10% off), bronze (5% off).
    """
    print(f">>Executing apply_discount with tier: {tier}, price: {price}")
    discount_rates = {
        "gold": 0.20,
        "silver": 0.10,
        "bronze": 0.05,
    }
    discount_rate = discount_rates.get(tier, 0.0)
    discounted_price = price * (1 - discount_rate)
    return discounted_price


@traceable
def run_agent(query: str) -> str:
    """Run the agent with the given query and return the result for discount for a particular product with a specific tier."""
    # print(f"Running agent with query: {query}")
    # pass
    llm = ChatGoogleGenerativeAI(model=model, temperature=0)
    tools = [get_product_price, apply_discount]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

    agent_response = agent.invoke(
        {
            "messages": [
                SystemMessage(
                    content="You are a helpful assistant that provides product prices and applies discounts based on membership tiers."
                ),
                HumanMessage(content=query),
            ]
        }
    )
    return agent_response


def main():
    print("Starting the agent...\n")
    response = run_agent("What is the price of a headphone for a bronze member?")
    print(response['structured_response'].answer)


if __name__ == "__main__":
    main()
