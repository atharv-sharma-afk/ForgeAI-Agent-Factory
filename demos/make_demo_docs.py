"""Builds the synthetic demo documents. The text below was LLM-synthesised (Claude) from the prompts in PROMPTS.md
and is committed so the demos are reproducible. Run:  python demos/make_demo_docs.py"""
import csv, random
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

HERE = Path(__file__).parent
SS = getSampleStyleSheet()


def pdf(path, title, sections):
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    flow = [Paragraph(title, SS["Title"]), Spacer(1, 10)]
    for h, paras in sections:
        flow.append(Paragraph(h, SS["Heading2"]))
        for p in paras:
            flow += [Paragraph(p, SS["BodyText"]), Spacer(1, 4)]
    doc.build(flow)


HR = {
 "Employee_Leave_Policy.pdf": ("Harborline Shipping Ltd - Employee Leave Policy (v3.2)", [
  ("1. Annual Leave", [
   "Full-time shore staff are entitled to 24 days of paid annual leave per calendar year. Part-time staff receive leave pro rata to their contracted hours.",
   "Up to 5 unused annual leave days may be carried over to the next year and must be used by 31 March, after which they lapse.",
   "Leave requests of more than 5 consecutive days must be submitted at least 30 days in advance. Requests of 5 days or fewer need 7 days notice.",
   "Annual leave is approved by the line manager within 3 working days of the request."]),
  ("2. Sick Leave", [
   "Employees receive 12 days of paid sick leave per year. A medical certificate is required for absences longer than 3 consecutive days.",
   "Sick leave must be reported to the line manager before 9:30 AM on the first day of absence."]),
  ("3. Parental Leave", [
   "Primary caregivers are entitled to 26 weeks of paid maternity or adoption leave. Secondary caregivers are entitled to 4 weeks of paid paternity leave.",
   "Parental leave may be taken in a single block or split into two blocks within 12 months of the birth or adoption."]),
  ("4. Other Leave", [
   "Bereavement leave is 5 days for immediate family and 2 days for extended family. Marriage leave is 3 days, taken once during employment.",
   "Unpaid leave of up to 30 days may be granted after 2 years of service with approval from the department head and HR."])]),
 "Employee_Benefits_Guide.pdf": ("Harborline Shipping Ltd - Employee Benefits Guide", [
  ("1. Health Insurance", [
   "All employees are covered by the company group health insurance from their first day. Coverage includes hospitalisation up to 500,000 per year.",
   "Spouse and up to two children can be added at a company contribution of 50 percent of the premium.",
   "Annual health check-ups are covered once every 12 months at partner clinics."]),
  ("2. Retirement and Savings", [
   "The company matches employee provident fund contributions up to 8 percent of basic salary. Matching begins after the 6-month probation period.",
   "Employees become fully vested in the company contribution after 3 years of service."]),
  ("3. Learning and Development", [
   "Each employee has a learning budget of 1,200 per year for approved courses and certifications. Unused budget does not carry over.",
   "Maritime-specific certifications are reimbursed at 100 percent; other courses at 75 percent."]),
  ("4. Allowances", [
   "A meal allowance of 150 per working day applies to employees at the Port Terminal office. The commuter allowance is 2,000 per month for staff living more than 15 km from the office.",
   "Employees who refer a successful hire receive a referral bonus of 5,000 after the new hire completes 6 months."])]),
 "Remote_Work_Policy.pdf": ("Harborline Shipping Ltd - Remote Work Policy", [
  ("1. Eligibility", [
   "Employees may work remotely after completing their 6-month probation period. Roles that need physical presence at the port, such as terminal operations, are not eligible.",
   "Eligible employees may work remotely up to 2 days per week, with Tuesday and Thursday designated as mandatory office days."]),
  ("2. Equipment and Allowance", [
   "The company provides a laptop and one external monitor. A one-time home office allowance of 15,000 can be claimed once every 3 years.",
   "A monthly internet reimbursement of 800 is paid to remote-eligible employees with a valid bill."]),
  ("3. Security and Availability", [
   "Remote employees must connect through the company VPN and must not use public Wi-Fi for company data. Core availability hours are 10:00 to 16:00 local time.",
   "Working remotely from outside the country for more than 14 days in a year requires written approval from HR and the department head."]),
  ("4. Annual Leave interaction", [
   "Remote work days do not count against annual leave. Employees on sick leave may not work remotely on the same day."])])}

SUPPLIERS = ("Supplier Information Sheet - Approved Marine Spares Vendors", [
  ("1. NordMarine Components AS", ["Based in Bergen, Norway. Specialises in engine components and fuel system parts. Standard lead time is 14 days by sea freight and 5 days by air freight. Payment terms: net 45 days. Minimum order value 2,000 USD. Contact: orders@nordmarine.example."]),
  ("2. Pacific Valve and Pump Co.", ["Based in Busan, South Korea. Supplies valves, pumps and seals. Standard lead time is 21 days; expedited shipping of 7 days is available for a 12 percent surcharge. Payment terms: net 30 days. Minimum order value 1,500 USD. Holds ISO 9001 and class society approvals (DNV, ABS)."]),
  ("3. Gulf Electrical Marine LLC", ["Based in Dubai, UAE. Supplies electrical items: cables, breakers, navigation lights and sensors. Standard lead time is 10 days. Payment terms: net 60 days. No minimum order value. Offers a 5 percent discount on orders above 10,000 USD."]),
  ("4. Rotterdam Safety Supply BV", ["Based in Rotterdam, Netherlands. Supplies safety equipment: life jackets, fire extinguishers, immersion suits. Standard lead time is 8 days. Payment terms: net 30 days. Minimum order value 800 USD. All products carry SOLAS compliance certificates."]),
  ("5. Supplier performance", ["Suppliers are rated quarterly on on-time delivery and defect rate. A supplier with on-time delivery below 90 percent for two consecutive quarters is placed on probation. Pacific Valve and Pump Co. was placed on probation in Q2 for late deliveries."])])

POLICY = ("Fleet Procurement Policy (v2.4)", [
  ("1. Approval Thresholds", ["Purchases up to 5,000 USD may be approved by the Chief Engineer. Purchases above 5,000 USD and up to 25,000 USD require Fleet Superintendent approval. Purchases above 25,000 USD require approval from the Procurement Director and two written quotes."]),
  ("2. Emergency Purchases", ["Emergency purchases are allowed when a safety-critical item is needed to keep a vessel seaworthy. The Chief Engineer may approve emergency spend up to 15,000 USD, which must be ratified by the Fleet Superintendent within 48 hours."]),
  ("3. Supplier Selection", ["Orders must be placed with approved suppliers listed in the Supplier Information Sheet. Orders to non-approved suppliers need written Procurement Director approval. Suppliers on probation may be used only for items with no alternative source."]),
  ("4. Quotes and Delivery", ["At least 2 quotes are required for orders over 10,000 USD. Delivery to the vessel is arranged at the next port call; air freight is allowed only when the vessel is within 10 days of a required inspection or the item is safety-critical."]),
  ("5. Stock Levels", ["Each vessel must hold the minimum stock level listed in the catalogue for critical spares. When on-hand quantity falls to the reorder point, a requisition must be raised within 3 working days."])])

PARTS = [("Fuel injector nozzle", "Engine", "NordMarine Components AS", 185.00, 12, 4, 14),
 ("Piston ring set", "Engine", "NordMarine Components AS", 640.00, 5, 2, 14),
 ("Fuel filter element", "Engine", "NordMarine Components AS", 42.50, 40, 15, 14),
 ("Turbocharger cartridge", "Engine", "NordMarine Components AS", 4200.00, 1, 1, 14),
 ("Cylinder head gasket", "Engine", "NordMarine Components AS", 310.00, 6, 2, 14),
 ("Ball valve 2 inch", "Valves", "Pacific Valve and Pump Co.", 96.00, 18, 6, 21),
 ("Butterfly valve DN100", "Valves", "Pacific Valve and Pump Co.", 280.00, 7, 3, 21),
 ("Centrifugal pump impeller", "Pumps", "Pacific Valve and Pump Co.", 515.00, 4, 2, 21),
 ("Bilge pump 24V", "Pumps", "Pacific Valve and Pump Co.", 740.00, 3, 2, 21),
 ("Mechanical shaft seal", "Seals", "Pacific Valve and Pump Co.", 128.00, 20, 8, 21),
 ("O-ring kit assorted", "Seals", "Pacific Valve and Pump Co.", 35.00, 25, 10, 21),
 ("Navigation light LED", "Electrical", "Gulf Electrical Marine LLC", 88.00, 14, 6, 10),
 ("Circuit breaker 63A", "Electrical", "Gulf Electrical Marine LLC", 64.00, 22, 8, 10),
 ("Marine cable 3x2.5mm per metre", "Electrical", "Gulf Electrical Marine LLC", 7.80, 300, 100, 10),
 ("Temperature sensor PT100", "Electrical", "Gulf Electrical Marine LLC", 53.00, 16, 5, 10),
 ("Alternator voltage regulator", "Electrical", "Gulf Electrical Marine LLC", 270.00, 3, 2, 10),
 ("Life jacket SOLAS adult", "Safety", "Rotterdam Safety Supply BV", 58.00, 60, 40, 8),
 ("Immersion suit", "Safety", "Rotterdam Safety Supply BV", 410.00, 24, 20, 8),
 ("Fire extinguisher 9kg CO2", "Safety", "Rotterdam Safety Supply BV", 175.00, 12, 10, 8),
 ("Lifebuoy with light", "Safety", "Rotterdam Safety Supply BV", 92.00, 8, 6, 8)]


def build():
    for sub in ("hr", "procurement", "unseen_it"):
        (HERE / sub).mkdir(exist_ok=True)
    for name, (title, secs) in HR.items():
        pdf(HERE / "hr" / name, title, secs)
    pdf(HERE / "procurement" / "Supplier_Information.pdf", *SUPPLIERS)
    pdf(HERE / "procurement" / "Procurement_Policy.pdf", *POLICY)
    with open(HERE / "procurement" / "Spare_Parts_Catalogue.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part_id", "part_name", "category", "supplier", "unit_price_usd", "stock_on_hand", "reorder_point", "lead_time_days"])
        for i, (n, c, s, p, st, rp, lt) in enumerate(PARTS, 1):
            w.writerow([f"SP-{1000 + i}", n, c, s, p, st, rp, lt])
    # unseen set: IT helpdesk (plain text) used to prove the factory generalises
    (HERE / "unseen_it" / "it_support_faq.txt").write_text(
        "IT Helpdesk FAQ - Nimbus Labs\n\nPassword resets: Passwords expire every 90 days. Use the self-service portal at id.nimbus.example to reset. "
        "After 5 failed attempts the account locks for 30 minutes. Passwords must be at least 12 characters and include a number.\n\n"
        "VPN access: Staff must use the Nimbus VPN client for any access to internal systems from outside the office. VPN accounts are enabled after completing the security training. "
        "VPN sessions disconnect after 8 hours of inactivity.\n\nHelpdesk hours: Monday to Friday, 8:00 to 18:00. Priority 1 incidents (system outage) get a response within 30 minutes; "
        "Priority 2 within 4 hours; Priority 3 within 2 business days.\n")
    (HERE / "unseen_it" / "hardware_policy.txt").write_text(
        "Hardware Policy - Nimbus Labs\n\nLaptop refresh: Laptops are replaced every 4 years. Developers may request a 32 GB RAM configuration with manager approval. "
        "Lost or stolen devices must be reported to the helpdesk within 24 hours.\n\nPeripherals: Each employee may claim one monitor and one keyboard-mouse set. "
        "Personal USB storage devices are not permitted on company laptops. Software installation requires an approved request through the service portal; "
        "approval takes up to 3 business days.\n")
    print("Demo documents written to", HERE)


if __name__ == "__main__":
    build()
