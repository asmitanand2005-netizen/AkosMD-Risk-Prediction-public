# Study notes: step 3e, pharmacy orders

## What was built
| File | What it does |
|---|---|
| `src/akosmd_risk/adapters/akosmd_v0/pharmacy.py` | `pharmacy_orders.csv` to the canonical prescriptions table |
| `tests/adapters/test_pharmacy.py` | Every printed form of every brand maps back; one test per rule; agreement with the answer key |

## Key ideas
- **From free text to a brand.** E-pharmacies print names like "TELMA 40 MG TABLET" or "Glycomet 500mg Tablet 10's". Removing pack words (tablet, tab, mg, 10's, strip of 15) leaves "BRAND STRENGTH", which is looked up in the drug dictionary.
- **A combination brand is several molecules.** Telma-AM 40 becomes two rows (telmisartan and amlodipine) sharing one `rx_line_id`, so counting lines still counts one order line.
- **Unknown products are kept, not dropped.** The order happened; the medicine is just unknown. It keeps a null molecule and is reported so the dictionary can be extended.
- **Only dispensed orders count.** Cancelled orders, and any status not listed as dispensed, are dropped with their own reason, so a new status in real data is noticed instead of being counted as medicine taken.
- **An order counts from its delivery** (decided 14 Oct 2026). Whether an order is kept depends on whether it was delivered, which is known only at delivery; timing it at the order would let a model see up to about 3 days ahead. So event time and available time are both the delivery time (the dispense date, guide 8.4).
- **Pending orders are not medicine taken:** an order still pending when the data were extracted is dropped as `not_dispensed`.

## Questions to test yourself
1. How does a product name become a dictionary key? What would break if "MG" were left in?
2. Why does a combination brand become several rows, and what keeps them together?
3. Why are unknown products kept, but unknown order statuses dropped?
4. Why is an order timed at delivery, and why are its event time and available time the same?
5. Why is an order still pending at the extract dropped, even though it was placed?
