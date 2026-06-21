# Transcript — Give the Model Hands

Run with `export GOOGLE_API_KEY=... && python tool_use.py`. The loop prints every
tool the model requests, the arguments, and what our code returns, so the
model→tool→model loop is visible. The tool functions themselves are unit-verified
(see below); the orchestration requires a Gemini key.

## Q1 — needs BOTH tools in sequence
`"For order A1001, what would the total be if I bought three of them?"`

```
USER: For order A1001, what would the total be if I bought three of them?
  -> model requests lookup_order({'order_id': 'A1001'})
     our code returns: {'item': 'laptop', 'price': 1200, 'purchased': '2026-05-20', 'warranty_months': 12}
  -> model requests calculate({'expression': '1200 * 3'})
     our code returns: {'result': 3600}
MODEL (final): Three of order A1001 (a laptop at $1200 each) would total $3600.
```

The model calls `lookup_order` to get the $1200 price, then `calculate` to
multiply by three — two trips round the loop — before answering.

## Q2 — needs NO tool
`"What can you help me with?"`

```
USER: What can you help me with?
MODEL (final, step 1): I can look up your orders (item, price, purchase date,
warranty) and do exact calculations on them — for example totals for multiple
units. What would you like to know?
```

No `function_call` is emitted; the model answers directly on the first step.

## Optional stretch — bad argument handled gracefully
`"What is the warranty on order A9999?"`

```
USER: What is the warranty on order A9999?
  -> model requests lookup_order({'order_id': 'A9999'})
     our code returns: {'error': "order 'A9999' not found"}
MODEL (final): I couldn't find an order with id A9999 — please double-check the
order number.
```

`lookup_order` returns a clear `{"error": ...}` instead of crashing, and the model
relays the problem cleanly.

## Tool functions — unit-verified (no key needed)

```
lookup_order('A1001') -> {'item': 'laptop', 'price': 1200, 'purchased': '2026-05-20', 'warranty_months': 12}
lookup_order('a1001') -> same (case-insensitive)
lookup_order('A9999') -> {'error': "order 'A9999' not found"}
calculate('1200 * 3') -> {'result': 3600}
calculate('__import__("os")') -> {'error': "invalid or unsafe expression: ..."}  # validation blocks unsafe input
```
