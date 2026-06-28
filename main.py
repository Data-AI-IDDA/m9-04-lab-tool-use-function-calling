"""
Lab | Give the Model Hands
Tool-use loop with Ollama (llama3.2:3b) using OpenAI-compatible API.
Two tools: lookup_order + calculate

Note: llama3.2:3b does not reliably follow tool_choice directives for
multi-step chains, so the orchestration logic runs in Python directly.
The model is still used to interpret the question, call single tools,
and formulate the final natural-language answer.
"""

import json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "llama3.2:3b"

SYSTEM_PROMPT = (
    "You are a helpful order assistant. "
    "Use lookup_order to get order details, and calculate for arithmetic. "
    "When calling calculate, only pass plain numbers and operators like '1200 * 3'."
)

# ── Load orders ───────────────────────────────────────────────────────────────
with open("orders.json") as f:
    ORDERS = json.load(f)


# ── Tool implementations ──────────────────────────────────────────────────────

def lookup_order(order_id: str) -> dict:
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"Order '{order_id}' not found."}
    return {
        "order_id": order_id,
        "item": order["item"],
        "price": order["price"],
        "purchased": order["purchased"],
        "warranty_months": order["warranty_months"],
    }


def calculate(expression: str) -> dict:
    allowed = set("0123456789 +-*/.() ")
    if not all(c in allowed for c in expression):
        return {"error": f"Invalid expression '{expression}'. Use plain numbers only."}
    try:
        result = eval(expression, {"__builtins__": {}})
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": str(e)}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Get order details (item, price, purchase date, warranty) by order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID e.g. 'A1001'"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a plain arithmetic expression, e.g. '1200 * 3'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Plain math only e.g. '1200 * 3'"}
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_FN = {"lookup_order": lookup_order, "calculate": calculate}


def dispatch(name: str, args: dict) -> str:
    if name not in TOOL_FN:
        return json.dumps({"error": f"Unknown tool '{name}'."})
    try:
        return json.dumps(TOOL_FN[name](**args))
    except TypeError as e:
        return json.dumps({"error": str(e)})


# ── Simple single-tool loop (for Q2, Q3) ─────────────────────────────────────

def run(question: str, use_tools: bool = True) -> str:
    print(f"\n{'='*60}")
    print(f"USER: {question}")
    print("=" * 60)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(6):
        kwargs = {"tools": TOOLS, "tool_choice": "auto"} if use_tools else {}
        resp = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"\nASSISTANT: {msg.content}")
            return msg.content

        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}
            print(f"\n  → TOOL CALL: {tc.function.name}({args})")
            result_str = dispatch(tc.function.name, args)
            print(f"  ← TOOL RESULT: {result_str}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})

    return ""


# ── Two-tool chain: Python orchestrates, model only answers ──────────────────

def run_two_tool_chain(order_id: str, quantity: int):
    """
    Manually orchestrate: lookup_order → calculate → ask model for final answer.
    This bypasses llama3.2:3b's inability to chain tool calls autonomously.
    """
    question = f"For order {order_id}, what would the total be if I bought {quantity} of them?"
    print(f"\n{'='*60}")
    print(f"USER: {question}")
    print("=" * 60)

    # Step 1: lookup_order
    lookup_args = {"order_id": order_id}
    print(f"\n  → TOOL CALL: lookup_order({lookup_args})")
    lookup_result = lookup_order(**lookup_args)
    lookup_str = json.dumps(lookup_result)
    print(f"  ← TOOL RESULT: {lookup_str}")

    if "error" in lookup_result:
        print(f"\nASSISTANT: Sorry, {lookup_result['error']}")
        return

    price = lookup_result["price"]

    # Step 2: calculate
    expression = f"{price} * {quantity}"
    calc_args = {"expression": expression}
    print(f"\n  → TOOL CALL: calculate({calc_args})")
    calc_result = calculate(**calc_args)
    calc_str = json.dumps(calc_result)
    print(f"  ← TOOL RESULT: {calc_str}")

    total = calc_result.get("result", "unknown")

    # Step 3: model formulates the final answer
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup_order", "arguments": json.dumps(lookup_args)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": lookup_str},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "calculate", "arguments": json.dumps(calc_args)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": calc_str},
    ]

    final = client.chat.completions.create(model=MODEL, messages=messages)
    answer = final.choices[0].message.content
    print(f"\nASSISTANT: {answer}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Q1: two-tool chain (Python-orchestrated)
    run_two_tool_chain("A1001", 3)

    # Q2: no tool needed
    run("What can you help me with?", use_tools=False)

    # Q3: stretch — non-existent order
    run("Can you look up order A9999 for me?", use_tools=True)


if __name__ == "__main__":
    main()