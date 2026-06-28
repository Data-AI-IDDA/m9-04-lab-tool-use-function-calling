"""Give the Model Hands - native Gemini function calling lab.

This script demonstrates a *manual* tool-use loop with the Gemini API:

    model  ->  tool request  ->  Python validation/execution  ->  tool result  ->  model

The model only ever *requests* a tool. This Python code validates the arguments,
runs the real function, and hands the structured result back to the model. The
SDK's automatic Python-callable execution is explicitly disabled: we pass plain
``FunctionDeclaration`` schemas and process ``response.function_calls`` by hand.

Usage:
    python tool_calling.py                 # live run of the two required scenarios
    python tool_calling.py --include-stretch  # also run the missing-order scenario
    python tool_calling.py --self-test     # offline checks, no API key needed
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MODEL_NAME = "gemini-3.1-flash-lite"

# orders.json lives next to this file, not in the caller's working directory.
ORDERS_PATH = Path(__file__).resolve().parent / "orders.json"
TRANSCRIPT_PATH = Path(__file__).resolve().parent / "transcript.md"

# An order id looks like a single letter followed by digits, e.g. "A1001".
_ORDER_ID_RE = re.compile(r"^[A-Za-z]\d{2,}$")

# Guard rails for the arithmetic evaluator.
_MAX_EXPRESSION_LEN = 200
_MAX_EXPONENT = 6


# --------------------------------------------------------------------------- #
# Tool 1: lookup_order
# --------------------------------------------------------------------------- #

def lookup_order(order_id: str) -> dict[str, Any]:
    """Look up a single order from ``orders.json``.

    Returns the order's details for a known id, or a structured ``not found``
    result for a well-formed but unknown id. Invalid input yields a structured
    error instead of raising, so the model can recover gracefully.
    """
    if not isinstance(order_id, str):
        return {"ok": False, "error": "order_id must be a string."}

    order_id = order_id.strip()
    if not order_id:
        return {"ok": False, "error": "order_id must not be empty."}

    if not _ORDER_ID_RE.match(order_id):
        return {
            "ok": False,
            "error": f"'{order_id}' is not a valid order id (expected format like A1001).",
        }

    if not ORDERS_PATH.exists():
        return {"ok": False, "error": f"Orders file not found at {ORDERS_PATH.name}."}

    try:
        with ORDERS_PATH.open("r", encoding="utf-8") as fh:
            orders = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"Could not read orders file: {exc}"}

    if not isinstance(orders, dict):
        return {"ok": False, "error": "Orders file does not contain a JSON object."}

    record = orders.get(order_id)
    if record is None:
        return {"ok": False, "error": f"Order {order_id} was not found."}

    # Return only the agreed, JSON-serializable fields.
    return {
        "ok": True,
        "order_id": order_id,
        "item": record.get("item"),
        "price": record.get("price"),
        "purchased": record.get("purchased"),
        "warranty_months": record.get("warranty_months"),
    }


# --------------------------------------------------------------------------- #
# Tool 2: calculate (safe AST arithmetic evaluator)
# --------------------------------------------------------------------------- #

# Allowed binary operators mapped to safe implementations.
_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


class _CalcError(Exception):
    """Raised internally when an expression is unsafe or invalid."""


def _eval_node(node: ast.AST) -> float | int:
    """Recursively evaluate a whitelisted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    # Numeric literals only - reject strings, booleans, None, collections, etc.
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _CalcError("Only numeric literals are allowed.")
        return node.value

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise _CalcError(f"Operator {op_type.__name__} is not allowed.")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if op_type is ast.Pow:
            # Keep exponentiation tightly bounded to avoid huge numbers.
            if not isinstance(right, int) or not (0 <= right <= _MAX_EXPONENT):
                raise _CalcError(
                    f"Exponent must be an integer between 0 and {_MAX_EXPONENT}."
                )
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise _CalcError("Division by zero is not allowed.")
        return _BIN_OPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise _CalcError(f"Unary operator {op_type.__name__} is not allowed.")
        return _UNARY_OPS[op_type](_eval_node(node.operand))

    raise _CalcError(f"Unsupported expression element: {type(node).__name__}.")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a simple arithmetic expression using ``ast``.

    Supports + - * / // % ** (bounded), parentheses, and unary +/-. Rejects
    names, calls, attributes, strings, collections, and any other construct.
    Never uses ``eval`` or ``exec``.
    """
    if not isinstance(expression, str):
        return {"ok": False, "error": "expression must be a string."}

    expression = expression.strip()
    if not expression:
        return {"ok": False, "error": "expression must not be empty."}
    if len(expression) > _MAX_EXPRESSION_LEN:
        return {"ok": False, "error": "expression is too long."}

    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree)
    except _CalcError as exc:
        return {"ok": False, "error": str(exc)}
    except (SyntaxError, ValueError):
        return {"ok": False, "error": "expression could not be parsed."}

    if isinstance(value, float):
        if not math.isfinite(value):
            return {"ok": False, "error": "result is not a finite number."}
        # Present integral floats as ints, so 1200 * 3 -> 3600 (not 3600.0).
        if value.is_integer():
            value = int(value)

    return {"ok": True, "expression": expression, "result": value}


# --------------------------------------------------------------------------- #
# Manual tool dispatcher
# --------------------------------------------------------------------------- #

# Maps the names the model is allowed to call to real Python implementations,
# together with the exact set of argument keys each accepts.
TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "lookup_order": {"func": lookup_order, "keys": {"order_id"}},
    "calculate": {"func": calculate, "keys": {"expression"}},
}


def dispatch_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Validate a model-requested tool call and execute the real function.

    Returns a JSON-serializable dict. Errors (unknown tool, wrong keys, runtime
    failures) are returned as structured results so the model can recover rather
    than the process crashing.
    """
    entry = TOOL_REGISTRY.get(name)
    if entry is None:
        return {"ok": False, "error": f"Unknown tool '{name}'."}

    if not isinstance(args, dict):
        return {"ok": False, "error": "Tool arguments must be an object."}

    expected_keys: set[str] = entry["keys"]
    provided_keys = set(args.keys())
    if provided_keys != expected_keys:
        return {
            "ok": False,
            "error": (
                f"Tool '{name}' expects exactly {sorted(expected_keys)}, "
                f"got {sorted(provided_keys)}."
            ),
        }

    try:
        return entry["func"](**args)
    except Exception as exc:  # defensive: never crash the loop on a tool error
        return {"ok": False, "error": f"Tool '{name}' failed: {exc}"}


# --------------------------------------------------------------------------- #
# Gemini setup (imported lazily so --self-test works without the SDK/key)
# --------------------------------------------------------------------------- #

def build_tool() -> Any:
    """Build the ``types.Tool`` with explicit function declarations."""
    from google.genai import types

    lookup_decl = types.FunctionDeclaration(
        name="lookup_order",
        description=(
            "Look up a customer order by its id (e.g. 'A1001') and return the "
            "item, price, purchase date, and warranty length. Use this whenever "
            "you need real order facts such as the price of an item."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "order_id": types.Schema(
                    type=types.Type.STRING,
                    description="The order id to look up, formatted like 'A1001'.",
                ),
            },
            required=["order_id"],
        ),
    )

    calculate_decl = types.FunctionDeclaration(
        name="calculate",
        description=(
            "Evaluate a simple arithmetic expression and return the exact number. "
            "Use this for any arithmetic (addition, subtraction, multiplication, "
            "division) instead of computing it yourself, since exact math matters."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "expression": types.Schema(
                    type=types.Type.STRING,
                    description="The arithmetic expression to evaluate, e.g. '1200 * 3'.",
                ),
            },
            required=["expression"],
        ),
    )

    return types.Tool(function_declarations=[lookup_decl, calculate_decl])


def get_api_key() -> str:
    """Read the API key from the environment without ever exposing it."""
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit(
            "ERROR: No API key found.\n"
            "Set GOOGLE_API_KEY (preferred) or GEMINI_API_KEY, e.g.:\n"
            '  export GOOGLE_API_KEY="your-gemini-key"   (macOS/Linux)\n'
            '  $env:GOOGLE_API_KEY = "your-gemini-key"    (Windows PowerShell)'
        )
    return key


# --------------------------------------------------------------------------- #
# Manual multi-turn conversation loop
# --------------------------------------------------------------------------- #

MAX_ITERATIONS = 8


def _args_to_dict(args: Any) -> dict[str, Any]:
    """Convert function-call args (a Mapping-like object) to a plain dict."""
    if args is None:
        return {}
    return dict(args)


def run_tool_conversation(client: Any, tool: Any, prompt: str) -> dict[str, Any]:
    """Run one conversation, manually looping until a final text answer.

    Returns a record describing what happened: the prompt, every tool call
    (name + arguments), every tool result, the final answer, and the tool-call
    count. Each call is its own conversation so context never leaks between
    scenarios.
    """
    from google.genai import types

    config = types.GenerateContentConfig(
        tools=[tool],
        # Disable the SDK's automatic Python-callable execution: we drive the
        # loop ourselves and only pass declarations, never real callables.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents: list[Any] = [
        types.Content(role="user", parts=[types.Part(text=prompt)])
    ]

    tool_calls: list[dict[str, Any]] = []

    print("\n" + "=" * 70)
    print(f"QUESTION: {prompt}")
    print("=" * 70)

    final_answer: str | None = None

    for _ in range(MAX_ITERATIONS):
        response = client.models.generate_content(
            model=MODEL_NAME, contents=contents, config=config
        )

        if not response.candidates:
            raise RuntimeError("Gemini returned no candidate to work with.")

        # Preserve the complete model content so function-call metadata stays
        # intact across turns.
        model_content = response.candidates[0].content
        contents.append(model_content)

        function_calls = response.function_calls or []

        if not function_calls:
            # No tool requested -> this should be the final text answer.
            final_answer = (response.text or "").strip()
            break

        # Execute every requested call (usually one, but handle many safely).
        response_parts: list[Any] = []
        for fc in function_calls:
            name = fc.name
            args = _args_to_dict(fc.args)
            print(f"\nTOOL CALL: {name}")
            print(f"  ARGS: {json.dumps(args)}")

            result = dispatch_tool_call(name, args)
            print(f"TOOL RESULT: {json.dumps(result)}")

            tool_calls.append({"name": name, "args": args, "result": result})
            response_parts.append(
                types.Part.from_function_response(name=name, response=result)
            )

        # Append the tool outputs as the next user turn.
        contents.append(types.Content(role="user", parts=response_parts))
    else:
        raise RuntimeError(
            f"Reached the maximum of {MAX_ITERATIONS} iterations without a "
            "final answer."
        )

    if final_answer is None:
        raise RuntimeError("Gemini did not produce a final text answer.")

    print(f"\nFINAL ANSWER: {final_answer}")
    print(f"TOOL CALL COUNT: {len(tool_calls)}")

    return {
        "prompt": prompt,
        "tool_calls": tool_calls,
        "final_answer": final_answer,
        "tool_call_count": len(tool_calls),
    }


# --------------------------------------------------------------------------- #
# Validation of the required behavior
# --------------------------------------------------------------------------- #

def validate_scenarios(
    chain: dict[str, Any], no_tool: dict[str, Any]
) -> list[str]:
    """Return a list of validation failures (empty list means all passed)."""
    failures: list[str] = []

    names = [c["name"] for c in chain["tool_calls"]]
    if "lookup_order" not in names:
        failures.append("Tool-chain scenario never called lookup_order.")
    if "calculate" not in names:
        failures.append("Tool-chain scenario never called calculate.")
    if "lookup_order" in names and "calculate" in names:
        if names.index("lookup_order") > names.index("calculate"):
            failures.append("lookup_order did not occur before calculate.")

    if no_tool["tool_call_count"] != 0:
        failures.append(
            f"No-tool scenario made {no_tool['tool_call_count']} tool call(s), expected 0."
        )

    return failures


# --------------------------------------------------------------------------- #
# Transcript generation (only from real observed events)
# --------------------------------------------------------------------------- #

def _format_scenario_md(title: str, record: dict[str, Any]) -> str:
    lines = [f"## {title}", "", f"**Question:** {record['prompt']}", ""]
    if record["tool_calls"]:
        lines.append("**Tool calls:**")
        lines.append("")
        for i, call in enumerate(record["tool_calls"], start=1):
            lines.append(f"{i}. `{call['name']}`")
            lines.append("")
            lines.append("   Arguments:")
            lines.append("")
            lines.append("   ```json")
            for ln in json.dumps(call["args"], indent=2).splitlines():
                lines.append(f"   {ln}")
            lines.append("   ```")
            lines.append("")
            lines.append("   Result:")
            lines.append("")
            lines.append("   ```json")
            for ln in json.dumps(call["result"], indent=2).splitlines():
                lines.append(f"   {ln}")
            lines.append("   ```")
            lines.append("")
    else:
        lines.append("**Tool calls:** none")
        lines.append("")
    lines.append(f"**Final answer:** {record['final_answer']}")
    lines.append("")
    lines.append(f"**Tool call count:** {record['tool_call_count']}")
    lines.append("")
    return "\n".join(lines)


def write_transcript(
    records: list[dict[str, Any]], validation_summary: str
) -> None:
    """Write transcript.md from the actual events of this live run."""
    parts = [
        "# Tool-Use Transcript",
        "",
        f"**Model:** `{MODEL_NAME}`",
        "",
        "This transcript was generated from a real Gemini API run.",
        "",
    ]
    titles = ["Scenario 1 - Tool chain (two tools in sequence)",
              "Scenario 2 - No tool needed"]
    for i, record in enumerate(records):
        title = titles[i] if i < len(titles) else f"Scenario {i + 1}"
        parts.append(_format_scenario_md(title, record))

    parts.append("## Validation summary")
    parts.append("")
    parts.append(validation_summary)
    parts.append("")

    TRANSCRIPT_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(f"\nWrote transcript to {TRANSCRIPT_PATH.name}")


# --------------------------------------------------------------------------- #
# Self-test (offline, no API key required)
# --------------------------------------------------------------------------- #

def run_self_test() -> int:
    """Offline checks for the tool functions. Returns a process exit code."""
    print("Running self-test (offline, no API key required)...")

    # lookup_order: known order
    order = lookup_order("A1001")
    assert order["ok"] is True, order
    assert order["item"] == "laptop", order
    assert order["price"] == 1200, order
    print("  ok: lookup_order('A1001') -> laptop, price 1200")

    # lookup_order: unknown but valid id
    missing = lookup_order("A9999")
    assert missing["ok"] is False, missing
    assert "not found" in missing["error"].lower(), missing
    print("  ok: lookup_order('A9999') -> structured not-found")

    # lookup_order: invalid input
    assert lookup_order("")["ok"] is False
    assert lookup_order("not an id")["ok"] is False
    assert lookup_order(123)["ok"] is False  # type: ignore[arg-type]
    print("  ok: lookup_order rejects empty / malformed / non-string ids")

    # calculate: basic arithmetic, integer result
    calc = calculate("1200 * 3")
    assert calc["ok"] is True, calc
    assert calc["result"] == 3600, calc
    assert isinstance(calc["result"], int), calc
    print("  ok: calculate('1200 * 3') -> 3600 (int)")

    # calculate: parentheses and unary
    assert calculate("-(2 + 3) * 4")["result"] == -20
    print("  ok: calculate handles parentheses and unary minus")

    # calculate: unsafe expressions rejected
    for bad in ["__import__('os')", "open('x')", "a + 1", "[1,2,3]",
                "'hello'", "True", "len(x)", "x.y"]:
        res = calculate(bad)
        assert res["ok"] is False, (bad, res)
    print("  ok: calculate rejects names, calls, attrs, strings, collections, bools")

    # calculate: division by zero rejected
    assert calculate("1 / 0")["ok"] is False
    assert calculate("5 % 0")["ok"] is False
    print("  ok: calculate rejects division by zero")

    # dispatcher: unknown tool and bad keys
    assert dispatch_tool_call("nope", {})["ok"] is False
    assert dispatch_tool_call("lookup_order", {"wrong": "x"})["ok"] is False
    assert dispatch_tool_call("calculate", {"expression": "2+2"})["result"] == 4
    print("  ok: dispatcher rejects unknown tools and wrong keys")

    print("\nSelf-test passed.")
    return 0


# --------------------------------------------------------------------------- #
# Live run
# --------------------------------------------------------------------------- #

CHAIN_PROMPT = (
    "For order A1001, what would the total be if I bought three of them? "
    "Use the available tools to look up the real price and perform the arithmetic."
)
NO_TOOL_PROMPT = "What can you help me with?"
STRETCH_PROMPT = (
    "Can you look up order A9999 and tell me about it? "
    "Use the available tools."
)


def run_live(include_stretch: bool) -> int:
    """Run the live scenarios, validate, and write the transcript."""
    from google import genai

    api_key = get_api_key()
    client = genai.Client(api_key=api_key)
    tool = build_tool()

    # Two independent conversations so context does not leak between them.
    chain_record = run_tool_conversation(client, tool, CHAIN_PROMPT)
    no_tool_record = run_tool_conversation(client, tool, NO_TOOL_PROMPT)

    records = [chain_record, no_tool_record]

    if include_stretch:
        stretch_record = run_tool_conversation(client, tool, STRETCH_PROMPT)
        records.append(stretch_record)

    # Validate the required chain programmatically against real events.
    print("\n" + "=" * 70)
    print("VALIDATION")
    print("=" * 70)
    failures = validate_scenarios(chain_record, no_tool_record)
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        print("\nValidation failed - not writing a successful transcript.")
        return 1

    checks = [
        "Scenario 1 called lookup_order: PASS",
        "Scenario 1 called calculate: PASS",
        "lookup_order occurred before calculate: PASS",
        "Scenario 2 made zero tool calls: PASS",
    ]
    for c in checks:
        print(f"  {c}")

    validation_summary = "\n".join(f"- {c}" for c in checks)
    write_transcript(records, validation_summary)
    print("\nAll required validations passed.")
    return 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Native Gemini function-calling tool-use lab."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline checks of the tools (no API key required).",
    )
    parser.add_argument(
        "--include-stretch",
        action="store_true",
        help="Also run the optional missing-order (A9999) scenario.",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    return run_live(include_stretch=args.include_stretch)


if __name__ == "__main__":
    raise SystemExit(main())
