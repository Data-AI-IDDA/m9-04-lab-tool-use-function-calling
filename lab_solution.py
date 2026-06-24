import json
import os
from google import genai
from google.genai import types

# Load order database

with open("orders.json") as f:
    ORDERS = json.load(f)


# Tool implementations (these run on YOUR machine, not the model's)

def lookup_order(order_id: str) -> dict:
    """Fetch a single order from the local database."""
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"Order '{order_id}' not found in the database."}
    return {"order_id": order_id, **order}


def calculate(expression: str) -> dict:
    """Safely evaluate a simple arithmetic expression and return the result."""
    # Only allow digits, basic operators, spaces, and decimal points
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return {"error": f"Expression contains disallowed characters: {expression!r}"}
    try:
        result = eval(expression, {"__builtins__": {}})  # sandboxed eval
        return {"result": result}
    except Exception as e:
        return {"error": f"Could not evaluate expression: {e}"}


# Tool schemas (what the model sees) 

TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="lookup_order",
                description=(
                    "Look up an order by its ID and return the item name, price, "
                    "purchase date, and warranty length in months."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "order_id": types.Schema(
                            type=types.Type.STRING,
                            description="The order ID, e.g. 'A1001'.",
                        )
                    },
                    required=["order_id"],
                ),
            ),
            types.FunctionDeclaration(
                name="calculate",
                description=(
                    "Evaluate a simple arithmetic expression and return the numeric result. "
                    "Use this whenever exact math is needed — do not do arithmetic in your head."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "expression": types.Schema(
                            type=types.Type.STRING,
                            description="A valid Python arithmetic expression, e.g. '1200 * 3'.",
                        )
                    },
                    required=["expression"],
                ),
            ),
        ]
    )
]

# Map tool name → actual function so the loop can dispatch calls
TOOL_DISPATCH = {
    "lookup_order": lookup_order,
    "calculate": calculate,
}


# Tool-use loop 

def run_with_tools(client: genai.Client, question: str) -> str:
    """
    Send a question to the model and keep running the tool-use loop until
    the model produces a final text answer (no more tool calls).
    """
    print(f"Question: {question}")
   
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]

    while True:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(tools=TOOLS),
        )

        candidate = response.candidates[0]
        parts = candidate.content.parts

        # Collect any tool calls the model wants to make
        tool_calls = [p for p in parts if p.function_call is not None]
        text_parts = [p for p in parts if p.text]

        # No tool calls → model is done, return its answer
        if not tool_calls:
            answer = " ".join(p.text for p in text_parts).strip()
            print(f"\nFinal answer: {answer}")
            return answer

        # There are tool calls — run them all, then feed results back
        # First, add the model's message (which contains the calls) to history
        contents.append(candidate.content)

        # Build a list of tool result parts for one function_response turn
        result_parts = []
        for part in tool_calls:
            call = part.function_call
            fn   = TOOL_DISPATCH.get(call.name)

            # Validate: make sure we actually have this tool
            if fn is None:
                tool_result = {"error": f"Unknown tool: {call.name}"}
            else:
                args = dict(call.args)
                print(f"\n  → Tool call : {call.name}({args})")
                tool_result = fn(**args)
                print(f"     Tool result: {tool_result}")

            result_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=call.name,
                        response=tool_result,
                    )
                )
            )

        # Add all tool results as a single "tool" turn and loop again
        contents.append(types.Content(role="user", parts=result_parts))


# Main

def main():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Set your Gemini API key: export GOOGLE_API_KEY='your-key-here'"
        )

    client = genai.Client(api_key=api_key)

    # Question 1: needs both tools (lookup → calculate)
    run_with_tools(
        client,
        "For order A1001, what would the total cost be if I bought three of them?"
    )

    # Question 2: no tools needed
    run_with_tools(
        client,
        "What can you help me with?"
    )

    # Stretch: bad order ID — model should handle it gracefully 
    run_with_tools(
        client,
        "Can you look up order A9999 for me?"
    )


if __name__ == "__main__":
    main()
