from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Any

from app.source_registry import DatabaseSource, SourceRegistry


CREDIT_POLICY = "D01_Credit_Policy.pdf"
PERSONAL_SHEET = "D02_Personal_Loan_Product_Sheet.md"
SME_SHEET = "D03_SME_Growth_Loan_Product_Sheet.md"
JULY_CIRCULAR = "D04_Circular_2026-07.md"
NOVEMBER_CIRCULAR = "D05_Circular_2026-11.md"
SECURITY_GUIDELINES = "D07_Collateral_and_Guarantor_Guidelines.md"

MONEY = Decimal("0.01")
PERCENT = Decimal("0.01")


def calculate_emi(principal: int | float | Decimal, annual_rate: int | float | Decimal, months: int) -> Decimal:
    """Calculate reducing-balance EMI with stable decimal arithmetic."""
    principal_value = Decimal(str(principal))
    annual_rate_value = Decimal(str(annual_rate))
    if principal_value <= 0:
        raise ValueError("principal must be greater than zero")
    if annual_rate_value < 0:
        raise ValueError("annual_rate must not be negative")
    if months <= 0:
        raise ValueError("months must be greater than zero")

    with localcontext() as context:
        context.prec = 40
        monthly_rate = annual_rate_value / Decimal("1200")
        if monthly_rate == 0:
            emi = principal_value / Decimal(months)
        else:
            factor = (Decimal(1) + monthly_rate) ** months
            emi = principal_value * monthly_rate * factor / (factor - Decimal(1))
    return emi.quantize(MONEY, rounding=ROUND_HALF_UP)


def approval_authority(amount: int) -> str:
    """Return the approving body for a requested loan amount."""
    if amount <= 1_000_000:
        return "Branch Manager"
    if amount <= 3_000_000:
        return "Regional Credit Committee"
    return "Head Office Credit Committee"


def effective_product_terms(
    product: str,
    application_date: str,
    *,
    woman_entrepreneur: bool = False,
) -> dict[str, Any]:
    """Resolve rate and limits from the product sheet and effective circulars."""
    product = product.upper().strip()
    try:
        effective_on = date.fromisoformat(application_date)
    except ValueError as exc:
        raise ValueError(f"Invalid application_date: {application_date}") from exc

    if product == "PERSONAL":
        return {
            "annual_rate": Decimal("11.5"),
            "minimum_amount": 50_000,
            "maximum_amount": 2_000_000,
            "minimum_tenure_months": 12,
            "maximum_tenure_months": 60,
            "processing_fee_rate": Decimal("1.0"),
            "rate_source": PERSONAL_SHEET,
            "amount_source": PERSONAL_SHEET,
            "tenure_source": PERSONAL_SHEET,
            "citations": [PERSONAL_SHEET],
        }

    if product != "SME":
        raise ValueError(f"Unsupported product: {product}")

    if effective_on >= date(2026, 11, 1):
        rate = Decimal("8.5") if woman_entrepreneur else Decimal("11.0")
        rate_source = NOVEMBER_CIRCULAR
        maximum_tenure = 72
    elif effective_on >= date(2026, 7, 1):
        rate = Decimal("9.5") if woman_entrepreneur else Decimal("12.0")
        rate_source = JULY_CIRCULAR
        maximum_tenure = 60
    else:
        rate = Decimal("10.0") if woman_entrepreneur else Decimal("12.5")
        rate_source = SME_SHEET
        maximum_tenure = 60

    citations = [SME_SHEET]
    if rate_source != SME_SHEET:
        citations.append(rate_source)
    return {
        "annual_rate": rate,
        "minimum_amount": 500_000,
        "maximum_amount": 5_000_000,
        "minimum_tenure_months": 12,
        "maximum_tenure_months": maximum_tenure,
        "processing_fee_rate": Decimal("0.75"),
        "rate_source": rate_source,
        "amount_source": SME_SHEET,
        "tenure_source": NOVEMBER_CIRCULAR if maximum_tenure == 72 else SME_SHEET,
        "citations": citations,
    }


class LoanDomainService:
    """Read applications and apply Nodi Bank's published loan rules exactly."""

    def __init__(self, registry: SourceRegistry) -> None:
        self.registry = registry

    def _database(self) -> DatabaseSource:
        self.registry.refresh()
        preferred = self.registry.databases.get("loans")
        if preferred and "applications" in preferred.schema:
            return preferred
        for database in self.registry.databases.values():
            if "applications" in database.schema:
                return database
        raise ValueError("No database with an applications table is available.")

    def get_application(self, app_id: int) -> dict[str, Any]:
        """Return one application from the assessment database, read-only."""
        database = self._database()
        uri = f"file:{database.path.resolve()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        try:
            row = connection.execute(
                "SELECT * FROM applications WHERE app_id = ?",
                (int(app_id),),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise ValueError(f"Application {app_id} was not found.")
        result = dict(row)
        result["citation"] = database.path.name
        return result

    @staticmethod
    def calc_emi(principal: int | float, annual_rate: int | float, months: int) -> dict[str, Any]:
        """Return an exact two-decimal reducing-balance EMI result."""
        emi = calculate_emi(principal, annual_rate, months)
        return {
            "principal": int(principal),
            "annual_rate": float(Decimal(str(annual_rate))),
            "months": int(months),
            "emi": float(emi),
            "formula": "P*r*(1+r)^n/((1+r)^n-1), r=annual_rate/12/100",
        }

    @staticmethod
    def _check(
        checks: list[dict[str, Any]],
        *,
        rule: str,
        passed: bool,
        actual: Any,
        requirement: str,
        citation: str,
    ) -> None:
        checks.append(
            {
                "rule": rule,
                "passed": bool(passed),
                "actual": actual,
                "requirement": requirement,
                "citation": citation,
            }
        )

    def check_eligibility(self, app_id: int) -> dict[str, Any]:
        """Apply every product, affordability, guarantor, collateral, and LTV rule."""
        application = self.get_application(app_id)
        product = str(application["product"]).upper()
        terms = effective_product_terms(
            product,
            str(application["application_date"]),
            woman_entrepreneur=bool(application["woman_entrepreneur"]),
        )
        annual_rate = Decimal(str(terms["annual_rate"]))
        emi = calculate_emi(
            int(application["requested_amount"]),
            annual_rate,
            int(application["tenure_months"]),
        )
        income = Decimal(str(application["monthly_income"]))
        existing_emi = Decimal(str(application["existing_emi"]))
        dbr = (
            ((existing_emi + emi) / income * Decimal("100")).quantize(
                PERCENT,
                rounding=ROUND_HALF_UP,
            )
            if income > 0
            else Decimal("Infinity")
        )
        requested_amount = int(application["requested_amount"])
        tenure_months = int(application["tenure_months"])
        collateral_value = int(application["collateral_value"])
        has_guarantor = bool(application["has_guarantor"])
        checks: list[dict[str, Any]] = []

        if product == "PERSONAL":
            self._check(
                checks,
                rule="age",
                passed=21 <= int(application["age"]) <= 60,
                actual=int(application["age"]),
                requirement="21 to 60 years inclusive",
                citation=CREDIT_POLICY,
            )
            self._check(
                checks,
                rule="employment_years",
                passed=float(application["employment_years"]) >= 1,
                actual=float(application["employment_years"]),
                requirement="at least 1 year with current employer",
                citation=CREDIT_POLICY,
            )
            self._check(
                checks,
                rule="monthly_income",
                passed=int(application["monthly_income"]) >= 30_000,
                actual=int(application["monthly_income"]),
                requirement="at least BDT 30,000",
                citation=CREDIT_POLICY,
            )
            self._check(
                checks,
                rule="credit_score",
                passed=int(application["credit_score"]) >= 650,
                actual=int(application["credit_score"]),
                requirement="at least 650",
                citation=CREDIT_POLICY,
            )
        elif product == "SME":
            self._check(
                checks,
                rule="business_years",
                passed=float(application["business_years"]) >= 2,
                actual=float(application["business_years"]),
                requirement="business operating for at least 2 years",
                citation=CREDIT_POLICY,
            )
            self._check(
                checks,
                rule="age",
                passed=21 <= int(application["age"]) <= 65,
                actual=int(application["age"]),
                requirement="21 to 65 years inclusive",
                citation=CREDIT_POLICY,
            )
            self._check(
                checks,
                rule="credit_score",
                passed=int(application["credit_score"]) >= 680,
                actual=int(application["credit_score"]),
                requirement="at least 680",
                citation=CREDIT_POLICY,
            )
        else:
            raise ValueError(f"Unsupported product: {product}")

        self._check(
            checks,
            rule="loan_amount",
            passed=terms["minimum_amount"] <= requested_amount <= terms["maximum_amount"],
            actual=requested_amount,
            requirement=f"BDT {terms['minimum_amount']:,} to BDT {terms['maximum_amount']:,}",
            citation=terms["amount_source"],
        )
        self._check(
            checks,
            rule="tenure_months",
            passed=terms["minimum_tenure_months"] <= tenure_months <= terms["maximum_tenure_months"],
            actual=tenure_months,
            requirement=(
                f"{terms['minimum_tenure_months']} to {terms['maximum_tenure_months']} months"
            ),
            citation=terms["tenure_source"],
        )
        self._check(
            checks,
            rule="dbr",
            passed=dbr <= Decimal("50"),
            actual=None if not dbr.is_finite() else float(dbr),
            requirement="not above 50%",
            citation=CREDIT_POLICY,
        )

        if product == "PERSONAL" and requested_amount > 500_000:
            self._check(
                checks,
                rule="personal_guarantor",
                passed=has_guarantor,
                actual=has_guarantor,
                requirement="one personal guarantor above BDT 500,000",
                citation=SECURITY_GUIDELINES,
            )
        if product == "SME":
            self._check(
                checks,
                rule="proprietor_guarantee",
                passed=has_guarantor,
                actual=has_guarantor,
                requirement="personal guarantee of the proprietor",
                citation=SECURITY_GUIDELINES,
            )

        ltv: Decimal | None = None
        if requested_amount > 1_000_000:
            has_collateral = collateral_value > 0
            self._check(
                checks,
                rule="collateral",
                passed=has_collateral,
                actual=collateral_value,
                requirement="collateral required above BDT 1,000,000",
                citation=SECURITY_GUIDELINES,
            )
            if has_collateral:
                ltv = (
                    Decimal(requested_amount) / Decimal(collateral_value) * Decimal("100")
                ).quantize(PERCENT, rounding=ROUND_HALF_UP)
            self._check(
                checks,
                rule="ltv",
                passed=ltv is not None and ltv <= Decimal("70"),
                actual=float(ltv) if ltv is not None else None,
                requirement="loan-to-value not above 70%",
                citation=SECURITY_GUIDELINES,
            )

        fee = Decimal(requested_amount) * Decimal(str(terms["processing_fee_rate"])) / Decimal("100")
        if product == "PERSONAL":
            fee = min(max(fee, Decimal("1000")), Decimal("10000"))
        fee = fee.quantize(MONEY, rounding=ROUND_HALF_UP)

        failures = [check for check in checks if not check["passed"]]
        citations = [
            application["citation"],
            terms["rate_source"],
            *(check["citation"] for check in checks),
        ]
        return {
            "app_id": int(application["app_id"]),
            "applicant_name": application["applicant_name"],
            "product": product,
            "application_date": application["application_date"],
            "requested_amount": requested_amount,
            "tenure_months": tenure_months,
            "annual_rate": float(annual_rate),
            "rate_source": terms["rate_source"],
            "emi": float(emi),
            "existing_emi": int(application["existing_emi"]),
            "monthly_income": int(application["monthly_income"]),
            "dbr_percent": None if not dbr.is_finite() else float(dbr),
            "processing_fee": float(fee),
            "ltv_percent": float(ltv) if ltv is not None else None,
            "approval_authority": approval_authority(requested_amount),
            "eligible": not failures,
            "decision": "eligible" if not failures else "ineligible",
            "checks": checks,
            "failure_reasons": [
                f"{item['rule']}: actual {item['actual']}; requires {item['requirement']}"
                for item in failures
            ],
            "application": application,
            "citations": list(dict.fromkeys(citations)),
        }


def format_eligibility_answer(result: dict[str, Any], *, bangla: bool = False) -> str:
    """Create a deterministic answer if the chat model cannot format tool output."""
    if bangla:
        decision = "হ্যাঁ, যোগ্য" if result["eligible"] else "না, যোগ্য নয়"
        details = (
            f"{decision}। আবেদন {result['app_id']}: BDT {result['requested_amount']:,}, "
            f"{result['tenure_months']} মাস, {result['annual_rate']}% হারে মাসিক কিস্তি "
            f"প্রায় BDT {result['emi']:,.0f}; DBR {result['dbr_percent']:.2f}%।"
        )
        if result["failure_reasons"]:
            details += " ব্যর্থ শর্ত: " + "; ".join(result["failure_reasons"])
        return details

    decision = "Yes, eligible" if result["eligible"] else "No, ineligible"
    details = (
        f"{decision}. Application {result['app_id']}: BDT {result['requested_amount']:,} for "
        f"{result['tenure_months']} months; EMI about BDT {result['emi']:,.0f} at "
        f"{result['annual_rate']}%; DBR {result['dbr_percent']:.2f}%."
    )
    if result["failure_reasons"]:
        details += " Failed rules: " + "; ".join(result["failure_reasons"])
    return details
