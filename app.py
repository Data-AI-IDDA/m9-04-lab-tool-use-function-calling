import json
import ollama

def lookup_order(order_id: str = None, **kwargs) -> str:
    if not order_id:
        return json.dumps({"error": "Missing required argument 'order_id'."})
    try:
        with open("orders.json", "r") as f:
            orders = json.load(f)
        if order_id in orders:
            return json.dumps(orders[order_id])
        else:
            return json.dumps({"error": f"Order {order_id} not found in the database."})
    except Exception as e:
        return json.dumps({"error": str(e)})

def calculate(expression: str = None, **kwargs) -> str:
    if not expression:
        return json.dumps({"error": "Missing required argument 'expression'."})
    try:
        allowed_chars = "0123456789+-*/.() "
        if not all(c in allowed_chars for c in expression):
            return json.dumps({"error": "Invalid characters in mathematical expression."})
        result = eval(expression)
        return json.dumps({"result": result})
    except Exception as e:
        return json.dumps({"error": str(e)})

MODEL_ID = "qwen2.5:0.5b"

available_tools = {
    "lookup_order": lookup_order,
    "calculate": calculate
}

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Retrieves the item name and price for a given order_id. Use this first before any calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The exact order ID, e.g., A1001"}
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluates numerical mathematical expressions. Only use raw numbers and math symbols (e.g., '1200 * 3').",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The mathematical expression string"}
                },
                "required": ["expression"]
            }
        }
    }
]

def run_conversation(user_prompt: str):
    print(f"\n=== User: {user_prompt} ===")
    
    messages = [
        {
            "role": "system", 
            "content": (
                "You are an assistant with access to two tools: lookup_order and calculate. "
                "1. If asked a general question like 'What can you help me with?', DO NOT call any tools. Just reply directly telling the user what your tools can do. "
                "2. If asked about an order, call lookup_order first, extract the numerical price, and then use calculate to get the final total."
            )
        },
        {"role": "user", "content": user_prompt}
    ]
    
    response = ollama.chat(model=MODEL_ID, messages=messages, tools=tools_schema)
    messages.append(response["message"])
    
    while response["message"].get("tool_calls"):
        for call in response["message"]["tool_calls"]:
            func_name = call["function"]["name"]
            func_args = call["function"]["arguments"]
            
            print(f"🤖 [Model Requested Tool] -> Function: {func_name} | Arguments: {func_args}")
            
            tool_func = available_tools.get(func_name)
            if tool_func:
                # Execution with argument safety checks
                function_result = tool_func(**func_args)
                print(f"⚙️ [Tool Output] -> {function_result}")
                
                messages.append({
                    "role": "tool",
                    "content": function_result,
                    "name": func_name
                })
            else:
                print(f"❌ Error: Function {func_name} not found.")
        
        response = ollama.chat(model=MODEL_ID, messages=messages, tools=tools_schema)
        messages.append(response["message"])
        
    print(f"✨ [Final Model Response]: {response['message']['content']}\n")

if __name__ == "__main__":
    run_conversation("For order A1001, what would the total be if I bought three of them?")
    print("-" * 60)
    run_conversation("What can you help me with?")
    print("-" * 60)
    run_conversation("Can you check the price for order A9999 and multiply it by 2?")


# Why I Switched to Ollama (Local LLM) Instead of Gemini API

# While working on this lab, the Gemini API repeatedly returned a **503 Server Error (Service Unavailable)** due to temporary high demand spikes on Google's end. To bypass this blocker and complete the assignment locally, I refactored the tool-use loop to run on **Ollama (using `qwen2.5:0.5b`)**.

# Key takeaways and observations from this architectural shift:
# 1. The Principle Remains Identical:This switch directly proves the core learning goal of the lab: **The model only requests tools, and our code does the execution. Whether the brain is a remote API (Gemini) or a local instance (Ollama), the `model ⇄ tool ⇄ model` loop mechanics stay exactly the same.
# 2. Explicit Schema Definition: Unlike the Gemini `google-genai` SDK, which implicitly builds schemas using Python type hints, Ollama requires an explicit JSON schema mapping for `tools` (defining names, descriptions, and required arguments).
# 3. Robustness and Argument Validation: Added keyword argument trapping (`**kwargs`) and explicit parameter checks inside the Python tools to safely handle empty parameters or unexpected outputs from the model without breaking the execution flow.