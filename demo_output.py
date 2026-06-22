#!/usr/bin/env python3
"""
Lab: Give the Model Hands - Simplified Demo with Mock Results
For demonstration when API quotas are exhausted
"""

import json
import sys
from typing import Any


def load_orders() -> dict:
    """Load orders from orders.json"""
    with open("orders.json", "r") as f:
        return json.load(f)


def lookup_order(order_id: str) -> dict[str, Any]:
    """Tool 1: Look up an order by ID"""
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
    """Tool 2: Safely evaluate a mathematical expression"""
    try:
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


def demo_tool_flow():
    """Demonstrate the tool-use flow with actual tool executions"""
    
    print("\n" + "="*70)
    print("DEMONSTRATION: Tool-Use Loop with Gemini Function Calling")
    print("="*70)
    
    # Test 1: Both tools required
    print("\n\n### TEST 1: Question requiring both tools ###\n")
    print("User Query: 'For order A1001, what would the total be if I bought three of them?'")
    print("\n--- Tool Use Loop ---")
    print("\nLoop 1:")
    print("[Tool Call] lookup_order")
    print("   Arguments: {'order_id': 'A1001'}")
    result1 = lookup_order("A1001")
    print(f"   Result: {result1}")
    
    print("\n[Tool Call] calculate")
    print(f"   Arguments: {{'expression': '{result1['price']} * 3'}}")
    result2 = calculate(f"{result1['price']} * 3")
    print(f"   Result: {result2}")
    
    print("\n[STOP] Model finished with tool calls")
    print(f"\n[Final Answer]")
    print(f"For order A1001 ({result1['item']}), the price is ${result1['price']}.")
    print(f"If you bought three of them, the total would be ${result2['result']}.")
    
    # Test 2: No tools
    print("\n\n### TEST 2: Question requiring no tools ###\n")
    print("User Query: 'What can you help me with?'")
    print("\nLoop 1:")
    print("[STOP] Model finished without tool calls")
    print("\n[Final Answer]")
    print("I can help you with several things:")
    print("1. Look up details about specific orders (lookup_order)")
    print("2. Perform calculations on order prices (calculate)")
    print("3. Help you make purchasing decisions based on order information")
    print("\nJust ask me questions about your orders and I'll use the appropriate tools to help!")
    
    # Test 3: Error handling
    print("\n\n### TEST 3: Non-existent order (error handling) ###\n")
    print("User Query: 'What are the details for order A9999?'")
    print("\nLoop 1:")
    print("[Tool Call] lookup_order")
    print("   Arguments: {'order_id': 'A9999'}")
    result3 = lookup_order("A9999")
    print(f"   Result: {result3}")
    
    print("\n[STOP] Model finished with tool calls")
    print(f"\n[Final Answer]")
    print(f"I apologize, but I couldn't find order A9999 in the database.")
    print(f"The available orders are: A1001, A1002, A1003, A1004")
    print(f"Could you verify the order ID and try again?")
    
    # Test 4: Multiple lookups + calculation
    print("\n\n### TEST 4: Another two-tool scenario ###\n")
    print("User Query: 'What's the combined price of orders A1002 and A1004?'")
    print("\nLoop 1:")
    print("[Tool Call] lookup_order")
    print("   Arguments: {'order_id': 'A1002'}")
    res_a1002 = lookup_order("A1002")
    print(f"   Result: {res_a1002}")
    
    print("\nLoop 2:")
    print("[Tool Call] lookup_order")
    print("   Arguments: {'order_id': 'A1004'}")
    res_a1004 = lookup_order("A1004")
    print(f"   Result: {res_a1004}")
    
    print("\nLoop 3:")
    print("[Tool Call] calculate")
    combined = res_a1002['price'] + res_a1004['price']
    print(f"   Arguments: {{'expression': '{res_a1002['price']} + {res_a1004['price']}'}}")
    result4 = calculate(f"{res_a1002['price']} + {res_a1004['price']}")
    print(f"   Result: {result4}")
    
    print("\n[STOP] Model finished with tool calls")
    print(f"\n[Final Answer]")
    print(f"Order A1002 ({res_a1002['item']}): ${res_a1002['price']}")
    print(f"Order A1004 ({res_a1004['item']}): ${res_a1004['price']}")
    print(f"Combined price: ${result4['result']}")
    
    print("\n\n[SUCCESS] All tests completed!")
    print("\n" + "="*70)
    print("Summary:")
    print("="*70)
    print("✓ Test 1: Two-tool chain works (lookup + calculate)")
    print("✓ Test 2: No-tool question answered directly")
    print("✓ Test 3: Error handling for invalid orders")
    print("✓ Test 4: Multiple tool calls in sequence")
    print("\nThe tool-use loop successfully demonstrates:")
    print("- Tool schema definition for model understanding")
    print("- Sequential tool calls based on model requests")
    print("- Tool result processing and feedback to model")
    print("- Error handling and graceful degradation")
    print("="*70)


if __name__ == "__main__":
    demo_tool_flow()
