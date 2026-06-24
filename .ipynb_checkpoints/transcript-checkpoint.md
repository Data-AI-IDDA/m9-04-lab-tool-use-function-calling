C:\Users\1124student\Documents\labs\m9-04-lab-tool-use-function-calling>python lab_solution.py
Question: For order A1001, what would the total cost be if I bought three of them?

  → Tool call : lookup_order({'order_id': 'A1001'})
     Tool result: {'order_id': 'A1001', 'item': 'laptop', 'price': 1200, 'purchased': '2026-05-20', 'warranty_months': 12}

  → Tool call : calculate({'expression': '1200 * 3'})
     Tool result: {'result': 3600}

Final answer: The total cost for three of the laptops from order A1001 would be 3600.
Question: What can you help me with?

Final answer: I can help you look up past orders and calculate arithmetic expressions.
Question: Can you look up order A9999 for me?

  → Tool call : lookup_order({'order_id': 'A9999'})
     Tool result: {'error': "Order 'A9999' not found in the database."}

Final answer: I am sorry, but I could not find order A9999 in the database. Please double check the order ID and try again.
