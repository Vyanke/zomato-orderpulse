## FRAUD-3.1  Repeat compensation claims
Customers with more than 4 compensation claims in a rolling 30-day window (refund_count_30d >= 5) must be reviewed by a human agent.
max_credit_inr: 0

## FRAUD-3.2  Early delivery false claim
If actual delivery occurred on or before promised ETA, deny delay credit politely citing verified delivery time.
max_credit_inr: 0
