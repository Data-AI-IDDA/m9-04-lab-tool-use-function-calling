# Tool Use Transcript

## Question 1 (requires both tools)
**Q:** For order A1001, what would the total be if I bought three of them?

**Tool calls:**
- lookup_order({'order_id': 'A1001'})
- calculate({'expression': '1200 * 3'})

**Final answer:** The total for three of order A1001 would be 3600.

## Question 2 (no tool needed)
**Q:** What can you help me with?

**Tool calls:** (none)

**Final answer:**
I can help you with the following:
- Look up an order: details like item, price, purchase date, and warranty.
- Calculate arithmetic expressions.

## Question 3 (stretch: invalid order)
**Q:** What's the price of order A9999?

**Tool calls:**
- lookup_order({'order_id': 'A9999'})

**Final answer:** Order A9999 not found.