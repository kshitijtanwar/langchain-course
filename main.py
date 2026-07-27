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


@traceable(name="LangChain Agent Loop")
def run_agent(query: str) -> str:
    """Run the agent with the given query and return the result for discount for a particular product with a specific tier."""
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}
    llm = ChatGoogleGenerativeAI(model=model, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {query}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=query),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        # If no tool calls, this is the final answer
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call — force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)

        print(f"  [Tool Result] {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


def main():
    print("Starting the agent...\n")
    run_agent("What is the price of a headphone for a bronze member?")


if __name__ == "__main__":
    main()
