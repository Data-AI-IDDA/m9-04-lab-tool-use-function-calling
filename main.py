import json
import os
from google import genai
from google.genai import types

def lookup_order(order_id: str) -> dict:
    with open("orders.json", "r") as f:
        orders = json.load(f)
    if order_id in orders:
        return orders[order_id]
    return {"error": "order not found"}

def calculate(expression: str) -> float:
    try:
        return float(eval(expression, {"__builtins__": None}, {}))
    except Exception as e:
        return {"error": str(e)}

def main():
    client = genai.Client()
    
    def ask(question):
        print(f"Question: {question}")
        chat = client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                tools=[lookup_order, calculate],
                temperature=0.0
            )
        )
        response = chat.send_message(question)
        
        while response.function_calls:
            for function_call in response.function_calls:
                print(f"Tool call: {function_call.name}({function_call.args})")
                if function_call.name == "lookup_order":
                    result = lookup_order(**function_call.args)
                elif function_call.name == "calculate":
                    result = calculate(**function_call.args)
                else:
                    result = {"error": "unknown function"}
                
                print(f"Tool result: {result}")
                response = chat.send_message(
                    types.Part.from_function_response(
                        name=function_call.name,
                        response={"result": result}
                    )
                )
        print(f"Final Answer: {response.text}\n")

    ask("For order A1001, what would the total be if I bought three of them?")
    ask("What can you help me with?")
    ask("Tell me about order A9999.")

if __name__ == "__main__":
    main()
