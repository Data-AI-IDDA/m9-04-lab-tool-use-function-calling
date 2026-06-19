import json
import ollama

# =====================================================
# LOAD ORDERS
# =====================================================

with open("orders.json", "r") as f:
    ORDERS = json.load(f)

# =====================================================
# TOOL FUNCTIONS
# =====================================================

def lookup_order(order_id: str):
    order = ORDERS.get(order_id)

    if not order:
        return {"error": f"Order {order_id} not found"}

    return {
        "order_id": order_id,
        "item": order["item"],
        "price": order["price"],
        "purchased": order["purchased"],
        "warranty_months": order["warranty_months"]
    }


def calculate(expression: str):
    allowed = "0123456789+-*/(). "

    if not all(c in allowed for c in expression):
        return {"error": "Invalid expression"}

    try:
        return {"result": eval(expression)}
    except Exception as e:
        return {"error": str(e)}

# =====================================================
# TOOL DEFINITIONS
# =====================================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Get order details by order ID. MUST be used first before any calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID like A1001"
                    }
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "ONLY accepts numeric expressions like 1200 * 3. Do NOT use variables or words.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression with numbers only"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

# =====================================================
# STRICT SYSTEM PROMPT
# =====================================================

SYSTEM_PROMPT = """
You are a strict tool-using assistant.

CRITICAL RULES:
1. If an order_id appears, you MUST call lookup_order first.
2. NEVER guess prices.
3. ONLY use numbers returned by tools.
4. If lookup_order returns an error, STOP immediately and respond:
   "Order not found"
5. NEVER continue calling tools after an error.
6. NEVER output tool JSON or tool calls in final answer.
7. After tool results, always produce FINAL ANSWER only.
"""

# =====================================================
# TOOL RUNNER
# =====================================================

def run_tool(name, args):
    print(f"\nTOOL CALL -> {name}")
    print("ARGS:", args)

    if name == "lookup_order":
        return lookup_order(args.get("order_id"))

    if name == "calculate":
        return calculate(args.get("expression"))

    return {"error": "Unknown tool"}

# =====================================================
# AGENT LOOP
# =====================================================

def ask(question):
    print("\n" + "=" * 60)
    print("QUESTION:", question)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    while True:
        response = ollama.chat(
            model="llama3.2:latest",
            messages=messages,
            tools=tools
        )

        message = response["message"]

        # -----------------------------
        # FINAL ANSWER (NO TOOL CALL)
        # -----------------------------
        if not message.get("tool_calls"):
            print("\nFINAL ANSWER:")
            print(message["content"])
            return

        # Save assistant tool request
        messages.append(message)

        # -----------------------------
        # EXECUTE TOOL CALLS
        # -----------------------------
        for tool_call in message["tool_calls"]:
            name = tool_call["function"]["name"]
            args = tool_call["function"]["arguments"]

            result = run_tool(name, args)

            print("TOOL RESULT:", result)

            messages.append({
                "role": "tool",
                "content": json.dumps(result)
            })

# =====================================================
# TEST CASES (LAB REQUIREMENT)
# =====================================================

ask("For order A1001, what would the total be if I bought three of them?")
ask("What can you help me with?")
ask("For order A9999, what would the total be if I bought three of them?") 