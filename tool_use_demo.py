#!/usr/bin/env python3
"""
Lab: Give the Model Hands
Demonstrates Gemini function calling with two tools: lookup_order and calculate
"""

import json
import os
import sys
from typing import Any

import google.genai as genai


def load_orders() -> dict:
    """Load orders from orders.json"""
    with open("orders.json", "r") as f:
        return json.load(f)


def lookup_order(order_id: str) -> dict[str, Any]:
    """
    Tool 1: Look up an order by ID.
    Returns order details or error message.
    """
    orders = load_orders()
    if order_id in orders:
        order = orders[order_id]
        return {
            "status": "success",
            "order_id": order_id,
            "item": order["item"],
            "price": order["price"],
            "purchased": order["purchased"],
            "warranty_months": order["warranty_months"],
        }
    else:
        return {
            "status": "error",
            "message": f"Order {order_id} not found in database",
        }


def calculate(expression: str) -> dict[str, Any]:
    """
    Tool 2: Safely evaluate a mathematical expression.
    Returns the result or error message.
    """
    try:
        # Simple safety check: only allow numbers and basic operators
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return {
                "status": "error",
                "message": f"Invalid characters in expression: {expression}",
            }

        result = eval(expression)
        return {
            "status": "success",
            "expression": expression,
            "result": result,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to evaluate '{expression}': {str(e)}",
        }


def process_tool_call(tool_name: str, tool_input: dict) -> dict[str, Any]:
    """Execute a tool based on the model's request"""
    print(f"\n[Tool Call] {tool_name}")
    print(f"   Arguments: {tool_input}")

    if tool_name == "lookup_order":
        result = lookup_order(tool_input.get("order_id", ""))
    elif tool_name == "calculate":
        result = calculate(tool_input.get("expression", ""))
    else:
        result = {"status": "error", "message": f"Unknown tool: {tool_name}"}

    print(f"   Result: {result}")
    return result


def run_tool_use_loop(client: genai.Client, user_query: str) -> None:
    """
    Run the tool-use loop: send query, process tool calls, get final answer
    """
    print(f"\n{'='*70}")
    print(f"User Query: {user_query}")
    print("=" * 70)

    # Define the tools schema for the model
    tools = [
        genai.types.Tool(
            function_declarations=[
                genai.types.FunctionDeclaration(
                    name="lookup_order",
                    description="Look up order details from the order database by order ID",
                    parameters=genai.types.Schema(
                        type="object",
                        properties={
                            "order_id": genai.types.Schema(
                                type="string",
                                description="The order ID (e.g., A1001, A1002)",
                            )
                        },
                        required=["order_id"],
                    ),
                ),
                genai.types.FunctionDeclaration(
                    name="calculate",
                    description="Evaluate a mathematical expression and return the result",
                    parameters=genai.types.Schema(
                        type="object",
                        properties={
                            "expression": genai.types.Schema(
                                type="string",
                                description="A mathematical expression (e.g., '1200 * 3', '250 + 80')",
                            )
                        },
                        required=["expression"],
                    ),
                ),
            ]
        )
    ]

    # Initialize conversation
    messages = [
        genai.types.Content(
            role="user",
            parts=[genai.types.Part(text=user_query)],
        )
    ]

    # Tool-use loop
    loop_count = 0
    max_loops = 10  # Safety limit
    
    while loop_count < max_loops:
        loop_count += 1
        print(f"\n--- Loop {loop_count} ---")

        # Call the model with tools
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=messages,
            config=genai.types.GenerateContentConfig(
                tools=tools,
                automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(
                    disable=False
                ),
            ),
        )

        print(f"Model response (stop_reason: {response.stop_reason}):")

        # Check if model wants to call a tool
        if response.stop_reason == "STOP":
            # Model is done, no tool call
            print("[STOP] Model finished without tool calls")
            if response.text:
                print(f"\n[Final Answer]\n{response.text}")
            break

        elif response.stop_reason == "FUNCTION_CALLS":
            # Model requested tool calls
            tool_results = []

            for part in response.content:
                if hasattr(part, "function_calls"):
                    for function_call in part.function_calls:
                        tool_name = function_call.name
                        tool_input = {key: val for key, val in function_call.args.items()}

                        # Execute the tool
                        tool_result = process_tool_call(tool_name, tool_input)

                        # Prepare tool result for model
                        tool_results.append(
                            genai.types.Content(
                                role="function",
                                parts=[
                                    genai.types.Part(
                                        function_response=genai.types.FunctionResponse(
                                            name=tool_name,
                                            response={
                                                "result": tool_result
                                            },
                                        )
                                    )
                                ],
                            )
                        )

            # Add model's response and tool results to conversation
            messages.append(genai.types.Content(role="model", parts=response.content))
            messages.extend(tool_results)

        else:
            print(f"[UNEXPECTED] stop reason: {response.stop_reason}")
            if response.text:
                print(f"Model response: {response.text}")
            break

    if loop_count >= max_loops:
        print(f"\n[WARNING] Reached maximum loop iterations ({max_loops})")


def main():
    """Main entry point"""
    # Initialize Gemini client
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY environment variable not set")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    print("\n[Gemini Function Calling Demo]")
    print("=" * 70)

    # Test 1: Question requiring both tools
    print("\n\n### TEST 1: Question requiring both tools ###")
    run_tool_use_loop(
        client,
        "For order A1001, what would the total be if I bought three of them?",
    )

    # Test 2: Question requiring no tools
    print("\n\n### TEST 2: Question requiring no tools ###")
    run_tool_use_loop(
        client,
        "What can you help me with?",
    )

    # Test 3: Stretch - Non-existent order (optional)
    print("\n\n### TEST 3: Non-existent order (error handling) ###")
    run_tool_use_loop(
        client,
        "What are the details for order A9999?",
    )

    # Test 4: Another two-tool scenario
    print("\n\n### TEST 4: Another two-tool scenario ###")
    run_tool_use_loop(
        client,
        "What's the combined price of orders A1002 and A1004?",
    )

    print("\n\n[SUCCESS] All tests completed!")


if __name__ == "__main__":
    main()
