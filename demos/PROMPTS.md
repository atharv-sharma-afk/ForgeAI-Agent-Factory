# Prompts used to synthesise the demo documents

The demo documents were synthesised by an LLM (Claude) from the prompts below, then saved as the Python source in
`make_demo_docs.py` so they are reproducible. Re-run `python demos/make_demo_docs.py` to rebuild every file.

## Demo 1 - HR Policy Assistant (3 PDFs)
"Write three realistic but fictional corporate HR documents for a shipping company called Harborline Shipping Ltd:
(1) an Employee Leave Policy, (2) an Employee Benefits Guide, (3) a Remote Work Policy. Each should be 1-2 pages, use numbered sections,
and contain many specific, checkable facts (numbers of days, percentages, amounts, notice periods, eligibility rules). Make the three
documents interact (e.g. remote work vs leave, benefits eligibility after probation) so some questions need two documents."

## Demo 2 - Ship-Spare Procurement Assistant (CSV + 2 PDFs)
"Create (1) a ship spare-parts catalogue CSV with columns part_id, part_name, category, supplier, unit_price_usd, stock_on_hand,
reorder_point, lead_time_days for about 20 realistic marine parts (engine, valves, pumps, seals, electrical, safety);
(2) a Supplier Information Sheet PDF describing the 4 suppliers that appear in the CSV (location, specialities, lead times, payment terms,
minimum order, discounts, performance rating rules); (3) a Fleet Procurement Policy PDF (approval thresholds, emergency purchases,
supplier selection, quotes, stock levels). The CSV, supplier names and lead times must be consistent with the PDFs."

## Unseen-brief test set - IT Helpdesk (2 TXT files)
"Write two short plain-text documents for a company called Nimbus Labs: an IT Helpdesk FAQ and a Hardware Policy, with specific
numbers (password expiry, lockout, response times, refresh cycle, approval times)." Used to show the same pipeline works on a third,
unseen domain with a different file type.
