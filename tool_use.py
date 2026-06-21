import ast
import json
import operator
import os
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types


MODEL_NAME = "gemini-2.5-flash"
ORDERS_FILE = Path(__file__).with_name("orders.json")
MAX_TOOL_ROUNDS = 8


# ---------------------------------------------------------------------------
# Real tool implementations
# ---------------------------------------------------------------------------

def lookup_order(order_id: str) -> dict[str, Any]:
    """Look up an order in orders.json."""

    if not isinstance(order_id, str):
        raise ValueError("order_id must be a string.")

    normalized_order_id = order_id.strip().upper()

    if not normalized_order_id:
        raise ValueError("order_id cannot be empty.")

    if not ORDERS_FILE.exists():
        raise FileNotFoundError("orders.json was not found.")

    with ORDERS_FILE.open("r", encoding="utf-8") as file:
        orders = json.load(file)

    order = orders.get(normalized_order_id)

    if order is None:
        return {
            "error": f"Order {normalized_order_id} was not found."
        }

    return {
        "order_id": normalized_order_id,
        "item": order["item"],
        "price": order["price"],
        "purchased": order["purchased"],
        "warranty_months": order["warranty_months"],
    }


ALLOWED_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

ALLOWED_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def evaluate_node(node: ast.AST) -> int | float:
    """Safely evaluate an arithmetic AST node."""

    if isinstance(node, ast.Expression):
        return evaluate_node(node.body)

    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise ValueError("Only numbers are allowed.")
        return node.value

    if isinstance(node, ast.BinOp):
        operator_function = ALLOWED_BINARY_OPERATORS.get(type(node.op))

        if operator_function is None:
            raise ValueError("Unsupported arithmetic operator.")

        left = evaluate_node(node.left)
        right = evaluate_node(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is too large.")

        return operator_function(left, right)

    if isinstance(node, ast.UnaryOp):
        operator_function = ALLOWED_UNARY_OPERATORS.get(type(node.op))

        if operator_function is None:
            raise ValueError("Unsupported unary operator.")

        return operator_function(evaluate_node(node.operand))

    raise ValueError("Only simple arithmetic expressions are allowed.")


def calculate(expression: str) -> int | float:
    """Safely calculate a simple arithmetic expression."""

    if not isinstance(expression, str):
        raise ValueError("expression must be a string.")

    expression = expression.strip()

    if not expression:
        raise ValueError("expression cannot be empty.")

    if len(expression) > 100:
        raise ValueError("expression is too long.")

    parsed_expression = ast.parse(expression, mode="eval")
    return evaluate_node(parsed_expression)


# ---------------------------------------------------------------------------
# Tool schemas shown to Gemini
# ---------------------------------------------------------------------------

LOOKUP_ORDER_SCHEMA = {
    "name": "lookup_order",
    "description": (
        "Looks up an order using its order ID and returns the item, price, "
        "purchase date, and warranty length. Use this whenever the user asks "
        "for information or calculations involving an order."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The order ID, for example A1001.",
            }
        },
        "required": ["order_id"],
    },
}


CALCULATE_SCHEMA = {
    "name": "calculate",
    "description": (
        "Evaluates a simple arithmetic expression accurately. "
        "Always use this tool when arithmetic is required."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": (
                    "A simple arithmetic expression, for example '1200 * 3'."
                ),
            }
        },
        "required": ["expression"],
    },
}


TOOLS = types.Tool(
    function_declarations=[
        LOOKUP_ORDER_SCHEMA,
        CALCULATE_SCHEMA,
    ]
)


CONFIG = types.GenerateContentConfig(
    tools=[TOOLS],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(
        disable=True
    ),
    system_instruction=(
        "You are an order assistant. "
        "Use lookup_order whenever order information is required. "
        "Use calculate for every arithmetic operation, including simple math. "
        "Never invent order details. "
        "If a tool returns an error, explain it clearly to the user."
    ),
)


# ---------------------------------------------------------------------------
# Argument validation and tool execution
# ---------------------------------------------------------------------------

def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate and execute a requested tool."""

    try:
        if tool_name == "lookup_order":
            order_id = arguments.get("order_id")

            if order_id is None:
                raise ValueError("Missing required argument: order_id.")

            unexpected_arguments = set(arguments) - {"order_id"}

            if unexpected_arguments:
                raise ValueError(
                    f"Unexpected arguments: {sorted(unexpected_arguments)}"
                )

            return lookup_order(order_id)

        if tool_name == "calculate":
            expression = arguments.get("expression")

            if expression is None:
                raise ValueError("Missing required argument: expression.")

            unexpected_arguments = set(arguments) - {"expression"}

            if unexpected_arguments:
                raise ValueError(
                    f"Unexpected arguments: {sorted(unexpected_arguments)}"
                )

            result = calculate(expression)

            return {
                "expression": expression,
                "result": result,
            }

        return {
            "error": f"Unknown tool requested: {tool_name}"
        }

    except (ValueError, TypeError, SyntaxError, ZeroDivisionError) as error:
        return {
            "error": str(error)
        }

    except Exception as error:
        return {
            "error": f"Tool execution failed: {error}"
        }


# ---------------------------------------------------------------------------
# Manual model -> tool -> model loop
# ---------------------------------------------------------------------------

def run_question(client: genai.Client, question: str) -> None:
    """Send a question and continue until Gemini gives a final answer."""

    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=CONFIG,
        )

        function_calls = response.function_calls or []

        # No function call means Gemini has produced its final answer.
        if not function_calls:
            print(f"\nFINAL ANSWER: {response.text}")
            return

        # Keep the complete model response in the conversation history.
        contents.append(response.candidates[0].content)

        function_response_parts = []

        for function_call in function_calls:
            arguments = dict(function_call.args or {})

            print(f"\nTOOL CALL: {function_call.name}")
            print(
                "ARGUMENTS:",
                json.dumps(arguments, indent=2, ensure_ascii=False),
            )

            tool_result = execute_tool(
                function_call.name,
                arguments,
            )

            print(
                "TOOL RESULT:",
                json.dumps(tool_result, indent=2, ensure_ascii=False),
            )

            response_arguments = {
                "name": function_call.name,
                "response": tool_result,
            }

            # Gemini 3 models provide an ID. Gemini 2.5 may not.
            if getattr(function_call, "id", None):
                response_arguments["id"] = function_call.id

            function_response_parts.append(
                types.Part.from_function_response(**response_arguments)
            )

        # Return the real tool results to Gemini.
        contents.append(
            types.Content(
                role="user",
                parts=function_response_parts,
            )
        )

    print(
        "\nERROR: Maximum number of tool-call rounds was reached "
        "before a final answer was produced."
    )


def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Set it before running the program."
        )

    client = genai.Client()

    # This question must trigger lookup_order and then calculate.
    run_question(
        client,
        "For order A1001, what would the total be if I bought three of them?",
    )

    # This question should be answered directly without a tool.
    run_question(
        client,
        "What can you help me with?",
    )


if __name__ == "__main__":
    main()
