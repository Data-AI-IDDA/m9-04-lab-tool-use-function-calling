"""
Lab | Give the Model Hands
==========================

Two tools handed to Gemini with NATIVE function calling, driven by a manual
model -> tool -> model loop so every tool call is visible:

  * lookup_order(order_id) -> item, price, purchase date, warranty length
  * calculate(expression)  -> evaluates simple arithmetic (the model is bad at
                              exact math, so it must use the tool)

The model only ever *asks* for a tool; OUR code validates the arguments and runs
the real function, then feeds the result back. We ask a question that needs both
tools in sequence, and one that needs no tool at all.

Run:  export GOOGLE_API_KEY=...   &&   python tool_use.py
"""

import json
import os
import re
from pathlib import Path

from google import genai
from google.genai import types

ORDERS_PATH = Path(__file__).with_name("orders.json")
MODEL = "gemini-2.5-flash"
STEP_LIMIT = 6  # safety bound on the tool loop


# --------------------------------------------------------------------------- #
# Real tool implementations — OUR code, with argument validation.
# --------------------------------------------------------------------------- #
def lookup_order(order_id):
    """Return the order record, or a clear 'not found' result."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {"error": "order_id must be a non-empty string"}
    orders = json.loads(ORDERS_PATH.read_text())
    order = orders.get(order_id.strip().upper())
    if order is None:
        return {"error": f"order {order_id!r} not found"}
    return order


_ALLOWED_MATH = re.compile(r"^[0-9+\-*/(). %]+$")


def calculate(expression):
    """Evaluate a simple arithmetic expression after validating it."""
    if not isinstance(expression, str) or not _ALLOWED_MATH.match(expression):
        return {"error": f"invalid or unsafe expression: {expression!r}"}
    try:
        # Safe: input is restricted to digits/operators by the regex above.
        return {"result": eval(expression, {"__builtins__": {}}, {})}
    except Exception as exc:  # noqa: BLE001 - report any math error back to model
        return {"error": f"could not evaluate: {exc}"}


TOOL_IMPLS = {"lookup_order": lookup_order, "calculate": calculate}


# --------------------------------------------------------------------------- #
# Tool schemas the model can act on.
# --------------------------------------------------------------------------- #
TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="lookup_order",
            description="Look up an order by id. Returns item, price, purchase "
            "date and warranty length in months.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(
                        type=types.Type.STRING,
                        description="The order id, e.g. 'A1001'.",
                    )
                },
                required=["order_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="calculate",
            description="Evaluate a simple arithmetic expression and return the "
            "number. Use this for any exact math.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expression": types.Schema(
                        type=types.Type.STRING,
                        description="Arithmetic only, e.g. '1200 * 3'.",
                    )
                },
                required=["expression"],
            ),
        ),
    ]
)

CONFIG = types.GenerateContentConfig(
    tools=[TOOLS],
    # Disable the SDK's auto-runner so WE drive the loop and can see each call.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


# --------------------------------------------------------------------------- #
# The tool-use loop.
# --------------------------------------------------------------------------- #
def run(client, question):
    print("=" * 78)
    print(f"USER: {question}")
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]

    for step in range(1, STEP_LIMIT + 1):
        resp = client.models.generate_content(
            model=MODEL, contents=contents, config=CONFIG
        )
        candidate = resp.candidates[0].content
        contents.append(candidate)  # keep the model's turn in the history

        calls = [p.function_call for p in candidate.parts if p.function_call]
        if not calls:
            print(f"MODEL (final, step {step}): {resp.text}")
            return resp.text

        # Run each requested tool ourselves and feed results back.
        for fc in calls:
            args = dict(fc.args)
            print(f"  -> model requests {fc.name}({args})")
            result = TOOL_IMPLS[fc.name](**args)
            print(f"     our code returns: {result}")
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=fc.name, response={"result": result}
                        )
                    ],
                )
            )

    print("Step limit reached — couldn't finish in time.")
    return None


def main():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GOOGLE_API_KEY to run this lab.")
    client = genai.Client(api_key=api_key)

    # Needs BOTH tools in sequence: lookup_order -> calculate.
    run(client, "For order A1001, what would the total be if I bought three of them?")

    # Needs NO tool — the model should just answer directly.
    run(client, "What can you help me with?")

    # Optional stretch: a bad argument (non-existent order) handled gracefully.
    run(client, "What is the warranty on order A9999?")


if __name__ == "__main__":
    main()
