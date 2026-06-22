import os
import json
import ast
import operator
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

def lookup_order(order_id: str) -> dict:
    """Lookup details of an order by its ID.
    
    Args:
        order_id: The unique identifier of the order (e.g. 'A1001').
        
    Returns:
        A dictionary containing the order's item, price, purchased date, and warranty_months,
        or an error details if the order is not found.
    """
    try:
        with open("orders.json", "r") as f:
            orders = json.load(f)
    except FileNotFoundError:
        return {"error": "Database file orders.json not found."}
        
    if not isinstance(order_id, str):
        return {"error": "Invalid order_id format. Must be a string."}
        
    if order_id in orders:
        return orders[order_id]
    else:
        return {"error": f"Order {order_id} not found."}

def calculate(expression: str) -> dict:
    """Evaluate a simple mathematical expression.
    
    Args:
        expression: A simple arithmetic expression to calculate (e.g. '1200 * 3' or '250 + 80').
        
    Returns:
        A dictionary containing the result of the calculation or an error description.
    """
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }
    
    def eval_node(node):
        if isinstance(node, ast.Num):  # Python < 3.8
            return node.n
        elif isinstance(node, ast.Constant):  # Python >= 3.8
            return node.value
        elif isinstance(node, ast.BinOp):
            left = eval_node(node.left)
            right = eval_node(node.right)
            op = type(node.op)
            if op in allowed_operators:
                return allowed_operators[op](left, right)
            raise ValueError(f"Unsupported operator: {op}")
        elif isinstance(node, ast.UnaryOp):
            operand = eval_node(node.operand)
            op = type(node.op)
            if op in allowed_operators:
                return allowed_operators[op](operand)
            raise ValueError(f"Unsupported operator: {op}")
        else:
            raise ValueError(f"Unsupported expression component: {type(node)}")
            
    if not isinstance(expression, str):
        return {"error": "Invalid expression format. Must be a string."}
        
    try:
        cleaned_expr = expression.strip()
        tree = ast.parse(cleaned_expr, mode='eval')
        result = eval_node(tree.body)
        return {"result": float(result) if isinstance(result, (int, float)) else result}
    except Exception as e:
        return {"error": f"Error evaluating expression '{expression}': {str(e)}"}

def run_tool_use_loop(prompt: str, client: genai.Client, model_name: str, tools: list, log_file) -> str:
    def log(message: str):
        print(message)
        log_file.write(message + "\n")
        
    log(f"\n=========================================")
    log(f"Prompt: {prompt}")
    log(f"=========================================")
    
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    turn = 0
    
    while True:
        turn += 1
        log(f"\n--- Turn {turn} ---")
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )
        
        if response.function_calls:
            log("Model requested function call(s):")
            # Save model response containing function call to contents
            model_content = response.candidates[0].content
            contents.append(model_content)
            
            tool_response_parts = []
            for call in response.function_calls:
                log(f"  Function Name: {call.name}")
                log(f"  Arguments:     {call.args}")
                log(f"  Call ID:       {call.id}")
                
                # Execute tool
                if call.name == "lookup_order":
                    result = lookup_order(**call.args)
                elif call.name == "calculate":
                    result = calculate(**call.args)
                else:
                    result = {"error": f"Unknown function {call.name}"}
                    
                log(f"  Result:        {result}")
                part = types.Part(
                    function_response=types.FunctionResponse(
                        name=call.name,
                        response=result,
                        id=call.id
                    )
                )
                tool_response_parts.append(part)
                
            # Add tool responses
            contents.append(types.Content(role="tool", parts=tool_response_parts))
        else:
            log("Model final response (text only):")
            log(response.text)
            break
            
    return response.text

def main():
    client = genai.Client()
    model_name = "gemini-3.5-flash"
    tools = [lookup_order, calculate]
    
    with open("transcript.txt", "w", encoding="utf-8") as log_file:
        # Question 1: Requires both tools
        prompt_both = "For order A1001, what would the total be if I bought three of them?"
        run_tool_use_loop(prompt_both, client, model_name, tools, log_file)
        
        # Question 2: Requires no tools
        prompt_none = "What can you help me with?"
        run_tool_use_loop(prompt_none, client, model_name, tools, log_file)
        
        # Question 3: Optional stretch - non-existent order
        prompt_stretch = "Can you look up the details for order A9999?"
        run_tool_use_loop(prompt_stretch, client, model_name, tools, log_file)

if __name__ == "__main__":
    main()
