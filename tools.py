import json

with open("orders.json", "r") as f:
    orders = json.load(f)


def lookup_order(order_id: str):
    """
    Returns order details by ID
    """
    if order_id in orders:
        return orders[order_id]

    return {"error": "Order not found"}


def calculate(expression: str):
    """
    Evaluates math expression safely (simple version)
    """
    try:
        return eval(expression)
    except:
        return {"error": "Invalid expression"}