## RDR-6.1  Zone congestion reroute alert
When breach probability >= 0.65 and zone congestion is high before pickup, dispatch rider reroute alert.
max_credit_inr: 0

## RDR-6.2  Unreachable delivery partner
If rider pings stall > 6 min, trigger zone ops alert and notify customer.
max_credit_inr: 75
