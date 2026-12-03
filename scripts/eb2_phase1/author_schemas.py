"""Author customer-pattern JSON Schemas for all 50 ExtractBench-2 Phase 1a pilot docs.

Grounded in the 33,038-capture production analysis:
- >75% of schemas include >=1 array of objects
- ~50% include explicit enums
- 100% of fields carry explicit, unambiguous descriptions and nullable types

Usage:
    uv run --directory ~/ExtractBench python scripts/eb2_phase1/author_schemas.py \\
        --dir ~/ExtractBench/eb2_phase1a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _opt(typ: str, desc: str, *, enum: list[str] | None = None) -> dict[str, Any]:
    base: dict[str, Any] = {"type": typ}
    if enum is not None:
        base["enum"] = enum
    return {"anyOf": [base, {"type": "null"}], "default": None, "description": desc}


def _arr(item_props: dict[str, Any], desc: str) -> dict[str, Any]:
    return {
        "anyOf": [
            {"type": "array", "items": {"type": "object", "properties": item_props}},
            {"type": "null"},
        ],
        "default": None,
        "description": desc,
    }


def _obj(title: str, props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "title": title, "properties": props}


def schema_for_slot(row: dict[str, Any]) -> dict[str, Any]:
    l2 = row["l2"]
    doc_id = row["doc_id"]

    if l2 == "invoice" or doc_id == "eb2_abstention_schema_doc_mismatch_001":
        s = _obj("Commercial Invoice Extraction", {
            "invoice_number": _opt("string", "Invoice identifier/number verbatim as printed; null if absent."),
            "invoice_date": _opt("string", "Invoice issue date as printed (prefer YYYY-MM-DD when unambiguous); null if absent."),
            "due_date": _opt("string", "Payment due date; null if not printed."),
            "vendor_name": _opt("string", "Seller / issuing company name verbatim; null if absent."),
            "buyer_name": _opt("string", "Customer / bill-to company or person name; null if absent."),
            "currency": _opt("string", "3-letter ISO currency code (e.g. USD, EUR, GBP); null if not shown.", enum=["USD", "EUR", "GBP", "CAD", "MXN", "JPY", "OTHER"]),
            "subtotal": _opt("number", "Subtotal before tax as a JSON number; null if not printed."),
            "tax_amount": _opt("number", "Total tax / VAT / TVA amount as a JSON number; null if absent."),
            "total_amount": _opt("number", "Grand total amount due as a JSON number; null if absent."),
            "line_items": _arr({
                "description": _opt("string", "Item or service description."),
                "quantity": _opt("number", "Quantity billed as a number; null if omitted."),
                "unit_price": _opt("number", "Unit price excluding tax; null if omitted."),
                "line_total": _opt("number", "Extended line total as a number."),
            }, "Itemized invoice line items (exclude subtotal/tax/total summary rows); null if no line items."),
        })

    elif l2 == "shipping_logistics":
        s = _obj("Shipping & Logistics Document Extraction", {
            "document_type": _opt("string", "Type of logistics document.", enum=["bill_of_lading", "air_waybill", "packing_list", "commercial_invoice", "other"]),
            "document_number": _opt("string", "BOL, AWB, or Packing List reference number."),
            "ship_date": _opt("string", "Shipment or issue date; null if absent."),
            "carrier_name": _opt("string", "Carrier or freight forwarder name; null if absent."),
            "shipper_name": _opt("string", "Shipper / exporter company name."),
            "consignee_name": _opt("string", "Consignee / receiver company name."),
            "origin": _opt("string", "Origin city, port, or airport code; null if absent."),
            "destination": _opt("string", "Destination city, port, or airport code; null if absent."),
            "total_weight": _opt("number", "Total gross shipment weight as a number; null if absent."),
            "weight_unit": _opt("string", "Unit of total_weight.", enum=["kg", "lbs", "tons"]),
            "items": _arr({
                "sku_or_hs_code": _opt("string", "SKU, part number, or HS tariff code; null if absent."),
                "description": _opt("string", "Commodity or item description."),
                "quantity": _opt("number", "Number of pieces, pallets, or units."),
                "gross_weight": _opt("number", "Line gross weight as a number; null if absent."),
            }, "List of shipped commodities or packed items (exclude grand total row)."),
        })

    elif l2 == "po_quote":
        s = _obj("Purchase Order / Quotation Extraction", {
            "document_type": _opt("string", "Whether this is a purchase order or sales quotation.", enum=["purchase_order", "quotation"]),
            "reference_number": _opt("string", "PO number or Quote number verbatim."),
            "issue_date": _opt("string", "Order or quote date."),
            "valid_or_delivery_date": _opt("string", "Quote expiration date or requested delivery date; null if absent."),
            "vendor_name": _opt("string", "Issuing vendor / supplier name."),
            "buyer_name": _opt("string", "Buyer / prepared-for organization name."),
            "payment_terms": _opt("string", "Payment terms (e.g. Net 30, 50% Deposit); null if absent."),
            "subtotal": _opt("number", "Subtotal before tax/discount/shipping."),
            "total_amount": _opt("number", "Final authorized or quoted total amount."),
            "line_items": _arr({
                "part_number": _opt("string", "Part or model number; null if absent."),
                "description": _opt("string", "Item description."),
                "quantity": _opt("number", "Quantity ordered or quoted."),
                "unit_price": _opt("number", "Unit price."),
                "extended_price": _opt("number", "Line extended total."),
            }, "Ordered or quoted line items (exclude summary totals)."),
        })

    elif l2 == "receipt":
        s = _obj("Retail / Restaurant Receipt Extraction", {
            "merchant_name": _opt("string", "Store or restaurant name; null if absent."),
            "date": _opt("string", "Transaction date; null if not printed."),
            "subtotal": _opt("number", "Subtotal before tax/service charge; null if absent."),
            "tax_amount": _opt("number", "Tax amount; null if absent."),
            "total_amount": _opt("number", "Final total paid."),
            "items": _arr({
                "name": _opt("string", "Purchased item name verbatim."),
                "quantity": _opt("number", "Quantity purchased; null if not printed."),
                "price": _opt("number", "Line price as printed."),
            }, "Itemized purchased items on the receipt."),
        })

    elif l2 == "payroll_payslip":
        s = _obj("Employee Pay Stub Extraction", {
            "employer_name": _opt("string", "Employer legal name."),
            "employee_name": _opt("string", "Employee full name."),
            "employee_id": _opt("string", "Employee ID; null if absent."),
            "pay_period_start": _opt("string", "Pay period start date."),
            "pay_period_end": _opt("string", "Pay period end date."),
            "pay_date": _opt("string", "Check / pay date."),
            "gross_pay_current": _opt("number", "Current period gross pay."),
            "total_deductions_and_taxes_current": _opt("number", "Total current period taxes and deductions."),
            "net_pay_current": _opt("number", "Current period net pay deposited."),
            "earnings": _arr({
                "category": _opt("string", "Earning line description (e.g. Regular Salary, Bonus)."),
                "hours": _opt("number", "Hours worked; null if N/A."),
                "current_amount": _opt("number", "Current period amount."),
                "ytd_amount": _opt("number", "Year-to-date amount."),
            }, "Individual earning lines (exclude the Gross Pay summary row)."),
            "taxes_and_deductions": _arr({
                "name": _opt("string", "Tax or deduction name."),
                "current_amount": _opt("number", "Current period amount."),
                "ytd_amount": _opt("number", "Year-to-date amount."),
            }, "Individual tax and pre/post-tax deduction lines (exclude summary total row)."),
        })

    elif l2 == "utility_bill":
        s = _obj("Utility Statement Extraction", {
            "provider_name": _opt("string", "Utility provider name."),
            "account_number": _opt("string", "Customer account number."),
            "customer_name": _opt("string", "Account holder name."),
            "service_address": _opt("string", "Service address."),
            "bill_date": _opt("string", "Statement / bill date."),
            "due_date": _opt("string", "Payment due date."),
            "total_amount_due": _opt("number", "Total amount due."),
            "charges": _arr({
                "service_description": _opt("string", "Service or charge line description."),
                "meter_number": _opt("string", "Meter ID; null if not applicable."),
                "usage": _opt("string", "Usage with unit (e.g. '310 kWh'); null if N/A."),
                "amount": _opt("number", "Charge amount as a number."),
            }, "Itemized utility charges."),
        })

    elif l2 == "exam_coursework":
        s = _obj("Academic Exam Extraction", {
            "institution": _opt("string", "University or institution name; null if absent."),
            "course_code_or_title": _opt("string", "Course number and/or title."),
            "exam_title": _opt("string", "Exam name (e.g. Final Exam, Midterm, 定期試験問題)."),
            "term_or_date": _opt("string", "Academic term or exam date; null if absent."),
            "time_limit": _opt("string", "Allowed exam duration; null if not stated."),
            "total_points": _opt("number", "Maximum total score/points; null if not stated."),
            "problems": _arr({
                "problem_number": _opt("string", "Problem identifier (e.g. '1', 'Problem 2', '第1問')."),
                "topic": _opt("string", "Short topic or title of the problem."),
                "points": _opt("number", "Points allocated to this problem; null if not printed."),
            }, "List of exam problems/questions."),
        })

    elif l2 == "academic_record":
        s = _obj("Academic Transcript / Syllabus Extraction", {
            "document_type": _opt("string", "Type of academic record.", enum=["transcript", "syllabus", "certificate", "other"]),
            "institution": _opt("string", "University or institution name."),
            "student_or_instructor_name": _opt("string", "Student name (transcript) or instructor name (syllabus)."),
            "program_or_course": _opt("string", "Degree program or course code/title."),
            "cumulative_gpa": _opt("number", "Cumulative GPA as a number; null if not a transcript."),
            "total_credits": _opt("number", "Total credits earned or course credit hours; null if absent."),
            "entries": _arr({
                "code_or_component": _opt("string", "Course code (e.g. MATH 421) or syllabus grading component."),
                "title": _opt("string", "Course title or assessment description."),
                "credits_or_weight": _opt("string", "Credit hours or percentage weight."),
                "grade_or_due": _opt("string", "Letter grade earned or scheduled due date."),
            }, "Courses taken (for transcripts) or assessment breakdown (for syllabi)."),
        })

    elif l2 == "contract":
        s = _obj("Legal Contract Extraction", {
            "contract_title": _opt("string", "Title of the agreement."),
            "reference_number": _opt("string", "Contract or exhibit reference number; null if absent."),
            "effective_date": _opt("string", "Effective or execution date; null if absent."),
            "governing_law": _opt("string", "Governing jurisdiction / law; null if absent."),
            "parties": _arr({
                "name": _opt("string", "Legal entity or individual name."),
                "role": _opt("string", "Role in the contract (e.g. Client, Provider, Borrower, Lender)."),
            }, "Contracting parties."),
            "term_duration": _opt("string", "Initial contract duration or expiration date; null if absent."),
            "fee_items": _arr({
                "label": _opt("string", "Lot, milestone, or fee item label."),
                "amount": _opt("number", "Monetary amount as a number; null if non-monetary."),
                "billing_schedule": _opt("string", "Billing or payment trigger; null if absent."),
            }, "Scheduled fee/payment items if tabularly specified; null if none."),
        })

    elif l2 == "regulatory_policy":
        s = _obj("Regulatory Notice / Federal Register Extraction", {
            "publication": _opt("string", "Publication name (e.g. Federal Register)."),
            "publication_date": _opt("string", "Publication date."),
            "volume_and_number": _opt("string", "Volume and issue number; null if absent."),
            "agency": _opt("string", "Primary issuing federal agency or department."),
            "rule_title": _opt("string", "Title of the primary rule, notice, or regulation."),
            "cfr_citation": _opt("string", "CFR title/part citation if present; null if absent."),
            "effective_or_comment_date": _opt("string", "Effective date or comment deadline; null if absent."),
        })

    elif l2 == "court_litigation":
        s = _obj("Court Judgment / Litigation Extraction", {
            "court_name": _opt("string", "Name of the court."),
            "case_number": _opt("string", "Docket or case number verbatim."),
            "judgment_date": _opt("string", "Date judgment was delivered."),
            "plaintiff": _opt("string", "Plaintiff name."),
            "defendant": _opt("string", "Defendant name."),
            "awarded_amount": _opt("number", "Total monetary damages awarded by the court; null if none."),
            "currency": _opt("string", "Currency of awarded_amount.", enum=["JPY", "USD", "EUR", "OTHER"]),
            "damage_items": _arr({
                "item": _opt("string", "Damage category description."),
                "claimed_amount": _opt("number", "Amount claimed."),
                "awarded_amount": _opt("number", "Amount awarded by the court."),
            }, "Itemized damages breakdown if present."),
        })

    elif l2 == "bank_credit_card":
        s = _obj("Bank / Credit Card Statement Extraction", {
            "institution_name": _opt("string", "Bank or card issuer name."),
            "statement_type": _opt("string", "Checking/savings bank statement or credit card statement.", enum=["bank_checking", "credit_card"]),
            "account_holder": _opt("string", "Account or cardholder name."),
            "account_number_masked": _opt("string", "Account/card number or CLABE as printed."),
            "period_start": _opt("string", "Statement period start date; null if only closing date printed."),
            "period_end": _opt("string", "Statement closing / period end date."),
            "currency": _opt("string", "3-letter ISO currency code.", enum=["USD", "MXN", "EUR", "GBP", "OTHER"]),
            "beginning_balance": _opt("number", "Opening / previous balance."),
            "ending_balance": _opt("number", "Closing / new balance."),
            "transactions": _arr({
                "date": _opt("string", "Transaction date."),
                "description": _opt("string", "Transaction or merchant description."),
                "debit": _opt("number", "Debit / withdrawal / purchase amount as positive number; null if credit."),
                "credit": _opt("number", "Credit / deposit amount as positive number; null if debit."),
            }, "Itemized statement transactions."),
        })

    elif l2 == "investment_fund":
        s = _obj("Investment Fund Fact Sheet Extraction", {
            "fund_name": _opt("string", "Full fund or ETF name."),
            "ticker": _opt("string", "Ticker symbol; null if absent."),
            "as_of_date": _opt("string", "Fact sheet as-of date."),
            "net_expense_ratio_pct": _opt("number", "Net expense ratio percentage (e.g. 0.08 for 0.08%)."),
            "nav": _opt("number", "Net Asset Value per share."),
            "total_net_assets": _opt("string", "Total net assets as printed (e.g. '$4.82 Billion')."),
            "one_year_return_pct": _opt("number", "1-year annualized return percentage."),
            "top_holdings": _arr({
                "name": _opt("string", "Holding company name."),
                "ticker": _opt("string", "Holding ticker symbol."),
                "weight_pct": _opt("number", "Portfolio weight percentage."),
            }, "Top portfolio holdings table."),
        })

    elif l2 == "datasheet_spec":
        s = _obj("Technical Component Datasheet Extraction", {
            "manufacturer": _opt("string", "Component manufacturer name."),
            "part_number": _opt("string", "Primary part or model number."),
            "product_category": _opt("string", "Short component category/description."),
            "supply_voltage_range": _opt("string", "Operating supply voltage range with units."),
            "operating_temperature_range": _opt("string", "Operating temperature range with units; null if absent."),
            "specifications": _arr({
                "parameter": _opt("string", "Specification parameter name."),
                "value": _opt("string", "Nominal/min/max specification value."),
                "unit": _opt("string", "Measurement unit; null if dimensionless."),
            }, "Key technical specifications extracted from the main specification table."),
        })

    elif l2 == "inspection_maintenance":
        s = _obj("Facility / Equipment Inspection Report Extraction", {
            "report_number": _opt("string", "Inspection report ID."),
            "inspection_date": _opt("string", "Date of inspection."),
            "facility_name": _opt("string", "Inspected facility or site name."),
            "inspector_name": _opt("string", "Lead inspector name."),
            "overall_status": _opt("string", "Overall inspection verdict.", enum=["PASS", "PASS WITH MINOR DEFICIENCIES", "FAIL"]),
            "reinspection_due_date": _opt("string", "Re-inspection due date; null if none."),
            "findings": _arr({
                "asset_id": _opt("string", "Equipment / asset tag ID."),
                "equipment": _opt("string", "Equipment description."),
                "status": _opt("string", "Asset inspection result.", enum=["PASS", "DEFICIENT", "FAIL"]),
                "finding": _opt("string", "Finding or required corrective action."),
            }, "Per-asset inspection findings."),
        })

    elif l2 == "lab_diagnostic" or doc_id == "eb2_abstention_schema_doc_mismatch_002":
        s = _obj("Laboratory Diagnostic / Analytical Report Extraction", {
            "laboratory_name": _opt("string", "Testing laboratory name; null if absent."),
            "report_or_accession_id": _opt("string", "Accession number or work order ID; null if absent."),
            "collection_date": _opt("string", "Sample collection date; null if absent."),
            "report_date": _opt("string", "Report issue date; null if absent."),
            "patient_or_client_name": _opt("string", "Patient name or client organization; null if absent."),
            "results": _arr({
                "analyte_name": _opt("string", "Test or analyte name."),
                "result_value": _opt("string", "Measured result verbatim as string."),
                "units": _opt("string", "Measurement units; null if absent."),
                "reference_or_limit": _opt("string", "Reference range or MCL limit; null if absent."),
                "flag_or_compliance": _opt("string", "Abnormality flag or compliance verdict.", enum=["Normal", "HIGH", "LOW", "PASS", "FAIL", "OTHER"]),
            }, "Individual laboratory test results; null if document is not a lab report."),
        })

    elif l2 == "clinical_note":
        s = _obj("Clinical Consultation Note Extraction", {
            "clinic_name": _opt("string", "Hospital or clinic name."),
            "consultation_date": _opt("string", "Date of consultation."),
            "physician_name": _opt("string", "Attending physician name."),
            "specialty": _opt("string", "Medical specialty."),
            "patient_name": _opt("string", "Patient name."),
            "patient_dob": _opt("string", "Patient date of birth."),
            "blood_pressure": _opt("string", "Blood pressure reading with units (e.g. '138/84 mmHg')."),
            "heart_rate_bpm": _opt("number", "Heart rate in bpm."),
            "allergies": _opt("string", "Known allergies; null if none."),
            "prescriptions": _arr({
                "medication": _opt("string", "Medication name."),
                "dosage": _opt("string", "Dose and frequency."),
            }, "Prescribed medications."),
        })

    elif l2 == "price_list_brochure":
        s = _obj("Product Catalog / Price List Extraction", {
            "vendor_name": _opt("string", "Company or catalog publisher name."),
            "catalog_title": _opt("string", "Catalog or price list title."),
            "effective_date_or_edition": _opt("string", "Effective date, version, or edition; null if absent."),
            "currency": _opt("string", "Currency of prices.", enum=["USD", "JPY", "EUR", "OTHER"]),
            "items": _arr({
                "sku": _opt("string", "SKU or catalog part number."),
                "name": _opt("string", "Product name / description."),
                "unit": _opt("string", "Unit or pack size."),
                "list_price": _opt("number", "Standard list / unit price (pre-tax if both shown)."),
            }, "First 10 catalog items listed (or all items if <=10)."),
        })

    elif l2 == "financial_statement":
        s = _obj("SEC 10-Q Financial Statement Extraction", {
            "company_name": _opt("string", "Exact registrant company name."),
            "form_type": _opt("string", "SEC form type (e.g. '10-Q')."),
            "period_ended": _opt("string", "Quarterly period end date."),
            "currency_unit": _opt("string", "Reporting scale (e.g. 'in millions', 'in thousands')."),
            "total_revenue": _opt("number", "Most recent 3-month total revenue / net sales in reported units."),
            "net_income": _opt("number", "Most recent 3-month net income in reported units."),
            "diluted_eps": _opt("number", "Most recent 3-month diluted earnings per share."),
            "total_assets": _opt("number", "Total assets as of period end in reported units; null if not present in excerpt."),
            "total_liabilities": _opt("number", "Total liabilities as of period end in reported units; null if not present in excerpt."),
        })

    elif l2 == "resume_cv":
        s = _obj("Resume / CV Extraction", {
            "full_name": _opt("string", "Candidate full name."),
            "location": _opt("string", "City/region/country."),
            "email": _opt("string", "Email address; null if absent."),
            "current_title": _opt("string", "Most recent job title or headline."),
            "experience": _arr({
                "title": _opt("string", "Job title."),
                "company": _opt("string", "Employer / organization name."),
                "dates": _opt("string", "Employment date range."),
            }, "Work experience entries in reverse chronological order."),
            "education": _arr({
                "degree": _opt("string", "Degree earned."),
                "institution": _opt("string", "University or institution."),
                "graduation_year": _opt("string", "Graduation year or date range."),
            }, "Education entries."),
        })

    elif l2 == "claim_eob":
        s = _obj("Insurance Explanation of Benefits (EOB) Extraction", {
            "insurer_name": _opt("string", "Health plan / insurer name."),
            "claim_number": _opt("string", "Claim ID."),
            "statement_date": _opt("string", "EOB statement date."),
            "member_name": _opt("string", "Plan member name."),
            "member_id": _opt("string", "Member ID."),
            "provider_name": _opt("string", "Healthcare provider name."),
            "total_billed": _opt("number", "Total billed charges."),
            "total_plan_paid": _opt("number", "Total amount paid by plan."),
            "total_patient_responsibility": _opt("number", "Total amount member owes."),
            "claim_lines": _arr({
                "cpt_code": _opt("string", "CPT / procedure code."),
                "description": _opt("string", "Service description."),
                "billed": _opt("number", "Billed amount."),
                "allowed": _opt("number", "Allowed amount."),
                "plan_paid": _opt("number", "Plan paid amount."),
                "patient_owes": _opt("number", "Member responsibility for this line."),
            }, "Itemized claim service lines (exclude totals row)."),
        })

    elif l2 == "policy_quote":
        s = _obj("Insurance Policy Declarations Extraction", {
            "insurer_name": _opt("string", "Insurance carrier name."),
            "policy_number": _opt("string", "Policy number."),
            "effective_date": _opt("string", "Policy effective start date."),
            "expiration_date": _opt("string", "Policy expiration date."),
            "named_insured": _opt("string", "Named insured individual(s)."),
            "property_address": _opt("string", "Insured property address."),
            "total_annual_premium": _opt("number", "Total annual policy premium."),
            "coverages": _arr({
                "section": _opt("string", "Coverage code/section (e.g. Coverage A)."),
                "description": _opt("string", "Coverage description."),
                "limit": _opt("number", "Limit of liability as a number."),
                "deductible": _opt("number", "Deductible as a number; null if N/A."),
            }, "Scheduled coverage limits."),
        })

    elif l2 == "personal_id_reg":
        s = _obj("Identity / Residence Card Extraction", {
            "document_type": _opt("string", "Document title (e.g. Residence Card / 在留カード)."),
            "card_number": _opt("string", "ID / card number verbatim."),
            "full_name": _opt("string", "Holder full name as printed."),
            "date_of_birth": _opt("string", "Date of birth."),
            "sex": _opt("string", "Sex / gender code.", enum=["M", "F", "X"]),
            "nationality": _opt("string", "Nationality / region."),
            "address": _opt("string", "Registered address."),
            "status_of_residence": _opt("string", "Visa / residence status; null if absent."),
            "expiration_date": _opt("string", "Card expiration date."),
            "is_specimen": _opt("boolean", "True if explicitly marked SPECIMEN / 見本, else false."),
        })

    elif l2 == "generic_form":
        s = _obj("Scanned Business Form Extraction", {
            "form_title": _opt("string", "Top title or heading of the form."),
            "date": _opt("string", "Primary date printed on the form; null if absent."),
            "sender_or_author": _opt("string", "Sender, author, or submitting department; null if absent."),
            "recipient": _opt("string", "Recipient name or organization; null if absent."),
            "key_fields": _arr({
                "label": _opt("string", "Printed field label."),
                "value": _opt("string", "Filled-in value corresponding to the label."),
            }, "Key-value pairs filled in on the form."),
        })

    elif l2 == "tax_form":
        s = _obj("IRS Tax Form Template Extraction", {
            "form_number": _opt("string", "IRS form number (e.g. '1099-NEC')."),
            "form_title": _opt("string", "Official form title."),
            "tax_year": _opt("string", "Printed tax year; null if blank/continuous-use."),
            "omb_number": _opt("string", "OMB approval number verbatim."),
            "copy_label": _opt("string", "Copy designation on page 1 (e.g. 'Copy A')."),
            "payer_name": _opt("string", "Filled-in payer name; null if blank form."),
            "recipient_name": _opt("string", "Filled-in recipient name; null if blank form."),
            "box_1_nonemployee_compensation": _opt("number", "Filled-in Box 1 dollar amount; null if blank form."),
        })

    elif l2 == "deed_lease_listing":
        s = _obj("Residential Lease Agreement Extraction", {
            "lease_id": _opt("string", "Lease identifier; null if absent."),
            "landlord_name": _opt("string", "Landlord legal name."),
            "tenants": _arr({"name": _opt("string", "Tenant full name.")}, "Named tenants on the lease."),
            "property_address": _opt("string", "Leased premises address."),
            "start_date": _opt("string", "Lease commencement date."),
            "end_date": _opt("string", "Lease expiration date."),
            "monthly_rent": _opt("number", "Monthly base rent amount."),
            "security_deposit": _opt("number", "Security deposit amount."),
            "renewal_notice_days": _opt("number", "Required written notice days prior to expiration; null if absent."),
        })

    elif l2 == "spreadsheet_log":
        s = _obj("Tabular Time-Series CSV Extraction", {
            "series_column": _opt("string", "Value column header name (e.g. 'UNRATE')."),
            "first_observation_date": _opt("string", "Earliest observation_date in the file."),
            "last_observation_date": _opt("string", "Latest observation_date in the file."),
            "row_count": _opt("number", "Total number of data rows (excluding header)."),
            "latest_five_observations": _arr({
                "date": _opt("string", "Observation date."),
                "value": _opt("number", "Numeric observation value."),
            }, "The final 5 observations in chronological order."),
        })

    elif l2 == "multi_doc_bundle":
        s = _obj("Multi-Document Export Packet Extraction", {
            "packet_reference": _opt("string", "Overall shipment/dossier reference number."),
            "exporter_name": _opt("string", "Exporter / seller company name."),
            "importer_name": _opt("string", "Importer / buyer company name."),
            "invoice_number": _opt("string", "Commercial invoice number inside the packet."),
            "invoice_total_eur": _opt("number", "Commercial invoice grand total in EUR."),
            "total_pallets": _opt("number", "Total pallet count from the packing list."),
            "total_gross_weight_kg": _opt("number", "Total gross weight in kg from the packing list."),
            "origin_certificate_number": _opt("string", "Certificate of Origin number."),
            "country_of_origin": _opt("string", "Certified country of origin."),
            "invoice_lines": _arr({
                "code": _opt("string", "Product code."),
                "description": _opt("string", "Item description."),
                "quantity": _opt("number", "Quantity."),
                "total_eur": _opt("number", "Line total in EUR."),
            }, "Commercial invoice line items."),
        })

    else:
        raise ValueError(f"Unhandled l2: {l2}")

    s["_metadata"] = {
        "doc_id": doc_id,
        "l1": row["l1"],
        "l2": l2,
        "modality": row["modality"],
        "page_band": row["page_band"],
        "language": row["language"],
        "source_kind": row["source_kind"],
        "source_url": row.get("source_url", ""),
        "license": row.get("license", ""),
    }
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    manifest_path = root / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    updated = []
    for r in rows:
        schema = schema_for_slot(r)
        sp = root / f"{r['doc_id']}.schema.json"
        sp.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        r["schema_path"] = sp.name
        updated.append(r)

    manifest_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in updated) + "\n", encoding="utf-8")
    n_arr = sum(
        1
        for r in updated
        if any(
            isinstance(v, dict)
            and any(isinstance(a, dict) and a.get("type") == "array" for a in v.get("anyOf", []))
            for v in json.loads((root / r["schema_path"]).read_text())["properties"].values()
        )
    )
    print(f"Wrote {len(updated)} schemas to {root} ({n_arr}/{len(updated)} = {n_arr/len(updated):.0%} have arrays of objects)")


if __name__ == "__main__":
    main()
