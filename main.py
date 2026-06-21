import json
import os
from dotenv import load_dotenv

from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# -----------------------------
# LOAD ORDERS
# -----------------------------

with open("orders.json", "r") as f:
    orders = json.load(f)

# -----------------------------
# TOOLS
# -----------------------------

def lookup_order(order_id: str):
    """Get order details."""

    if order_id not in orders:
        return {"error": "Order not found"}

    return orders[order_id]


def calculate(expression: str):
    """Evaluate arithmetic expression."""

    try:
        return {"result": eval(expression)}
    except Exception:
        return {"error": "Invalid expression"}

# -----------------------------
# TOOL DECLARATIONS
# -----------------------------

lookup_decl = {
    "name": "lookup_order",
    "description": "Get order details by order id",
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string"
            }
        },
        "required": ["order_id"]
    }
}

calc_decl = {
    "name": "calculate",
    "description": "Calculate arithmetic expression",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string"
            }
        },
        "required": ["expression"]
    }
}

tools = types.Tool(
    function_declarations=[
        lookup_decl,
        calc_decl
    ]
)

# -----------------------------
# TOOL EXECUTOR
# -----------------------------

def execute_tool(name, args):

    print("\nTOOL CALL")
    print("Name:", name)
    print("Args:", args)

    if name == "lookup_order":
        result = lookup_order(**args)

    elif name == "calculate":
        result = calculate(**args)

    else:
        result = {"error": "Unknown tool"}

    print("Result:", result)

    return result

# -----------------------------
# AGENT LOOP
# -----------------------------

def ask_agent(question):

    print("\n" + "=" * 60)
    print("QUESTION:")
    print(question)
    print("=" * 60)

    messages = [question]

    while True:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(
                tools=[tools]
            )
        )

        parts = response.candidates[0].content.parts

        tool_called = False

        for part in parts:

            if hasattr(part, "function_call") and part.function_call:

                tool_called = True

                fn_name = part.function_call.name
                fn_args = dict(part.function_call.args)

                tool_result = execute_tool(
                    fn_name,
                    fn_args
                )

                messages.append(
                    response.candidates[0].content
                )

                messages.append(
                    types.Content(
                        role="tool",
                        parts=[
                            types.Part.from_function_response(
                                name=fn_name,
                                response=tool_result
                            )
                        ]
                    )
                )

                break

        if not tool_called:

            print("\nFINAL ANSWER")
            print(response.text)

            return response.text

# -----------------------------
# TEST 1
# SHOULD USE BOTH TOOLS
# -----------------------------

ask_agent(
    """
    For order A1001:

    First use lookup_order to get the price.

    Then use calculate to find the total cost
    if I buy 3 of them.

    Finally answer the question.
    """
)

# -----------------------------
# TEST 2
# SHOULD USE NO TOOL
# -----------------------------

ask_agent(
    "What can you help me with?"
)

# -----------------------------
# OPTIONAL STRETCH
# -----------------------------

ask_agent(
    """
    Tell me about order A9999.
    """
)