import json
import requests
import re
from tools import lookup_order, calculate

MODEL = "llama3.1"
URL = "http://localhost:11434/api/generate"


# -----------------------------
# TOOL EXECUTOR
# -----------------------------
def run_tool(name, args):
    if name == "lookup_order":
        return lookup_order(**args)

    if name == "calculate":
        return calculate(**args)

    return {"error": "unknown tool"}


# -----------------------------
# OLLAMA CALL
# -----------------------------
def call_ollama(prompt):
    res = requests.post(
        URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    data = res.json()

    # safety fallback 
    if "response" in data:
        return data["response"]

    if "message" in data:
        return data["message"]

    if "error" in data:
        return f"ERROR: {data['error']}"

    return str(data)


# -----------------------------
# SAFE JSON PARSER
# -----------------------------
def extract_json(text):
    try:
        return json.loads(text)
    except:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            return None

    return None


# -----------------------------
# AGENT LOOP
# -----------------------------
def agent(question):

    prompt = f"""
You are a tool-using assistant.

AVAILABLE TOOLS:

lookup_order(order_id)
calculate(expression)

STRICT RULES:

1. You can ONLY return ONE JSON object.
2. Never return two JSON objects.
3. Never invent your own format.
4. Never return keys like total/result/message.
5. For order lookup use ONLY:

{{"tool":"lookup_order","args":{{"order_id":"A1001"}}}}

6. For math use ONLY:

{{"tool":"calculate","args":{{"expression":"1200*3"}}}}

7. Final answer format ONLY:

{{"final":"The total is 3600"}}

8. NEVER calculate yourself.
9. ALWAYS use calculate tool for math.

QUESTION:
{question}
"""

    while True:
        output = call_ollama(prompt)

        print("\n==============================")
        print("MODEL OUTPUT:")
        print(output)

        data = extract_json(output)

        if data is None:
            print("❌ JSON parse failed. Retrying...")
            prompt += "\nREMEMBER: ONLY VALID JSON OUTPUT."
            continue

        # FINAL
        if "final" in data:
            print("\n✅ FINAL ANSWER:")
            print(data["final"])
            break

        # TOOL CALL
        tool = data.get("tool")
        args = data.get("args", {})

        print(f"\n🔧 TOOL: {tool}")
        print(f"ARGS: {args}")

        result = run_tool(tool, args)

        print(f"📦 RESULT: {result}")

        # send tool result back
        prompt = f"""
Question: {question}

Tool used: {tool}
Tool result: {result}

Continue.
Remember:
- NEVER do math yourself
- ALWAYS use calculate tool for math

Return ONLY JSON.
""" 
    while True:
        output = call_ollama(prompt)

        print("\n==============================")
        print("MODEL OUTPUT:")
        print(output)

        data = extract_json(output)

        if data is None:
            print("JSON parse failed. Retrying...")
            prompt += "\nREMEMBER: ONLY VALID JSON OUTPUT."
            continue

        # ---------------- FINAL ----------------
        if "final" in data:
            print("\n FINAL ANSWER:")
            print(data["final"])
            break

        # ---------------- TOOL CALL ----------------
        tool = data.get("tool")
        args = data.get("args", {})

        print(f"\n TOOL: {tool}")
        print(f"ARGS: {args}")

        result = run_tool(tool, args)

        print(f" RESULT: {result}")

        # feed back to model
        prompt = f"""
Original question:
{question}

Previous tool:
{tool}

Tool result:
{result}

STRICT RULES:
- Return ONLY ONE JSON object
- If you need another tool, use:
{{"tool":"tool_name","args":{{...}}}}

- If finished, use:
{{"final":"answer"}}

- NEVER invent fields like total/result/message
- NEVER do math yourself
- ALWAYS use calculate for math
"""


# -----------------------------
# TEST CASES (LAB REQUIREMENT)
# -----------------------------

agent("For order A1001, what would be the total if I bought three of them?")
agent("What can you help you with?")