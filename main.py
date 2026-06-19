"""
Lab | Give the Model Hands
Tool use / function calling with native Gemini function calling.

Two tools:
  - lookup_order(order_id): reads orders.json (private data the model can't know)
  - calculate(expression): exact arithmetic (the model is unreliable at this)
"""

import os
import json
import time
import google.generativeai as genai

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

with open("orders.json", "r") as f:
    ORDERS = json.load(f)


# ---------------------------------------------------------------------------
# Step 1: the real functions your code will actually run
# ---------------------------------------------------------------------------

def lookup_order(order_id: str) -> dict:
    """Look up an order by ID in the local order database."""
    order = ORDERS.get(order_id)
    if order is None:
        # Don't crash. Return a clear, model-readable error instead.
        return {"error": f"Order '{order_id}' not found."}
    return order


def calculate(expression: str) -> dict:
    """Safely evaluate a simple arithmetic expression."""
    # Only allow digits, operators, parentheses, and whitespace —
    # this is the validation step: never blindly eval() model input.
    allowed_chars = set("0123456789.+-*/() ")
    if not set(expression) <= allowed_chars:
        return {"error": f"Expression '{expression}' contains disallowed characters."}
    try:
        result = eval(expression)  # safe here only because we whitelisted the charset above
        return {"result": result}
    except Exception as e:
        return {"error": f"Could not evaluate '{expression}': {e}"}


# ---------------------------------------------------------------------------
# Step 2: describe the tools to the model with a schema
# ---------------------------------------------------------------------------

lookup_order_schema = genai.protos.FunctionDeclaration(
    name="lookup_order",
    description="Look up an order by its order ID. Returns the item name, "
                "price, purchase date, and warranty length in months. "
                "Use this whenever the user asks about a specific order.",
    parameters=genai.protos.Schema(
        type=genai.protos.Type.OBJECT,
        properties={
            "order_id": genai.protos.Schema(
                type=genai.protos.Type.STRING,
                description="The order ID, e.g. 'A1001'.",
            ),
        },
        required=["order_id"],
    ),
)

calculate_schema = genai.protos.FunctionDeclaration(
    name="calculate",
    description="Evaluate a simple arithmetic expression (e.g. '1200 * 3') "
                "and return the exact numeric result. Use this for any "
                "math instead of computing it yourself.",
    parameters=genai.protos.Schema(
        type=genai.protos.Type.OBJECT,
        properties={
            "expression": genai.protos.Schema(
                type=genai.protos.Type.STRING,
                description="A simple arithmetic expression, e.g. '1200 * 3'.",
            ),
        },
        required=["expression"],
    ),
)

tools = genai.protos.Tool(function_declarations=[lookup_order_schema, calculate_schema])

AVAILABLE_FUNCTIONS = {
    "lookup_order": lookup_order,
    "calculate": calculate,
}

model = genai.GenerativeModel(model_name="models/gemini-3.5-flash", tools=[tools])


# ---------------------------------------------------------------------------
# Step 3: the tool-use loop
# ---------------------------------------------------------------------------

def run_conversation(user_message: str):
    print(f"\n{'=' * 70}")
    print(f"USER: {user_message}")
    print(f"{'=' * 70}")

    chat = model.start_chat()
    response = chat.send_message(user_message)

    # Loop until the model stops requesting tool calls
    while True:
        function_calls = [
            part.function_call
            for part in response.candidates[0].content.parts
            if part.function_call
        ]

        if not function_calls:
            # No tool call -> model is done, print final answer
            final_text = response.candidates[0].content.parts[0].text
            print(f"\nMODEL (final answer): {final_text}")
            return final_text

        # The model requested one or more tool calls — handle each one
        function_responses = []
        for call in function_calls:
            name = call.name
            args = dict(call.args)
            print(f"\n  TOOL CALL -> {name}({args})")

            # --- validation step ---
            if name not in AVAILABLE_FUNCTIONS:
                result = {"error": f"Unknown tool '{name}'"}
            else:
                # Your code runs the real function here. The model never does.
                result = AVAILABLE_FUNCTIONS[name](**args)

            print(f"  TOOL RESULT <- {result}")

            function_responses.append(
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=name,
                        response={"result": result},
                    )
                )
            )

        # Send all tool results back to the model, continue the loop
        time.sleep(3)
        response = chat.send_message(
            genai.protos.Content(parts=function_responses)
        )


# ---------------------------------------------------------------------------
# Step 4: run the required scenarios
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Scenario 1: needs BOTH tools, chained
    run_conversation(
        "For order A1001, what would the total be if I bought three of them?"
    )

    time.sleep(20)  # avoid hitting per-minute rate limits between scenarios

    # Scenario 2: needs NO tool
    run_conversation(
        "What can you help me with?"
    )

    time.sleep(20)

    # Scenario 3 (stretch): bad argument — order doesn't exist
    run_conversation(
        "What's the warranty on order A9999?"
    )