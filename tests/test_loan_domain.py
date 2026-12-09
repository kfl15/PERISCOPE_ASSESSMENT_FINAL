import sqlite3
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from app.loan_domain import (
    LoanDomainService,
    approval_authority,
    calculate_emi,
    effective_product_terms,
)
from app.source_registry import SourceRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LoanDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = SourceRegistry(
            PROJECT_ROOT / "data" / "documents",
            PROJECT_ROOT / "data" / "databases",
        )
        registry.refresh()
        cls.loan_domain = LoanDomainService(registry)

    def test_reducing_balance_emi_is_decimal_stable(self):
        self.assertEqual(calculate_emi(300_000, Decimal("11.5"), 36), Decimal("9892.80"))

    def test_effective_sme_circular_terms(self):
        standard = effective_product_terms("SME", "2026-11-01")
        woman = effective_product_terms(
            "SME",
            "2026-11-01",
            woman_entrepreneur=True,
        )
        self.assertEqual(standard["annual_rate"], Decimal("11.0"))
        self.assertEqual(woman["annual_rate"], Decimal("8.5"))
        self.assertEqual(standard["maximum_tenure_months"], 72)
        self.assertEqual(standard["rate_source"], "D05_Circular_2026-11.md")

    def test_application_1007_is_eligible(self):
        result = self.loan_domain.check_eligibility(1007)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["emi"], 9892.8)
        self.assertEqual(result["dbr_percent"], 24.82)
        self.assertEqual(result["annual_rate"], 11.5)
        self.assertEqual(result["failure_reasons"], [])
        self.assertIn("loans.db", result["citations"])
        self.assertIn("D01_Credit_Policy.pdf", result["citations"])

    def test_high_ltv_application_is_ineligible(self):
        result = self.loan_domain.check_eligibility(1025)
        failed_rules = {item["rule"] for item in result["checks"] if not item["passed"]}
        self.assertFalse(result["eligible"])
        self.assertIn("ltv", failed_rules)
        self.assertEqual(result["ltv_percent"], 83.33)

    def test_approval_authority_boundaries(self):
        self.assertEqual(approval_authority(1_000_000), "Branch Manager")
        self.assertEqual(approval_authority(2_500_000), "Regional Credit Committee")
        self.assertEqual(approval_authority(3_000_001), "Head Office Credit Committee")

    def _check_synthetic(self, **overrides):
        columns = [
            "app_id", "applicant_name", "product", "age", "employment_years",
            "business_years", "monthly_income", "existing_emi", "credit_score",
            "requested_amount", "tenure_months", "collateral_value", "has_guarantor",
            "woman_entrepreneur", "branch", "application_date",
        ]
        row = {
            "app_id": 9001,
            "applicant_name": "Synthetic Applicant",
            "product": "PERSONAL",
            "age": 34,
            "employment_years": 4.0,
            "business_years": 0.0,
            "monthly_income": 60_000,
            "existing_emi": 0,
            "credit_score": 720,
            "requested_amount": 300_000,
            "tenure_months": 36,
            "collateral_value": 0,
            "has_guarantor": 0,
            "woman_entrepreneur": 0,
            "branch": "Test",
            "application_date": "2026-11-03",
        }
        row.update(overrides)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs, databases = root / "documents", root / "databases"
            docs.mkdir()
            databases.mkdir()
            connection = sqlite3.connect(databases / "loans.db")
            connection.execute(
                "CREATE TABLE applications (app_id INTEGER PRIMARY KEY, applicant_name TEXT, "
                "product TEXT, age INTEGER, employment_years REAL, business_years REAL, "
                "monthly_income INTEGER, existing_emi INTEGER, credit_score INTEGER, "
                "requested_amount INTEGER, tenure_months INTEGER, collateral_value INTEGER, "
                "has_guarantor INTEGER, woman_entrepreneur INTEGER, branch TEXT, "
                "application_date TEXT)"
            )
            placeholders = ",".join("?" for _ in columns)
            connection.execute(
                f"INSERT INTO applications ({','.join(columns)}) VALUES ({placeholders})",
                [row[column] for column in columns],
            )
            connection.commit()
            connection.close()
            registry = SourceRegistry(docs, databases)
            registry.refresh()
            return LoanDomainService(registry).check_eligibility(9001)

    def test_personal_rule_failures_are_all_enforced(self):
        cases = {
            "age": {"age": 20},
            "employment_years": {"employment_years": 0.5},
            "monthly_income": {"monthly_income": 25_000},
            "credit_score": {"credit_score": 640},
            "loan_amount": {"requested_amount": 40_000},
            "tenure_months": {"tenure_months": 6},
            "dbr": {"existing_emi": 40_000},
            "personal_guarantor": {"requested_amount": 600_000},
            "collateral": {"requested_amount": 1_200_000, "has_guarantor": 1},
            "ltv": {
                "requested_amount": 1_200_000,
                "collateral_value": 1_500_000,
                "has_guarantor": 1,
            },
        }
        for expected_rule, overrides in cases.items():
            with self.subTest(rule=expected_rule):
                result = self._check_synthetic(**overrides)
                failed = {check["rule"] for check in result["checks"] if not check["passed"]}
                self.assertFalse(result["eligible"])
                self.assertIn(expected_rule, failed)

    def test_sme_business_age_score_and_guarantee_failures(self):
        base = {
            "product": "SME",
            "age": 40,
            "employment_years": 0,
            "business_years": 3,
            "monthly_income": 200_000,
            "credit_score": 700,
            "requested_amount": 1_000_000,
            "tenure_months": 60,
            "has_guarantor": 1,
        }
        cases = {
            "business_years": {"business_years": 1},
            "age": {"age": 66},
            "credit_score": {"credit_score": 670},
            "proprietor_guarantee": {"has_guarantor": 0},
        }
        for expected_rule, override in cases.items():
            with self.subTest(rule=expected_rule):
                result = self._check_synthetic(**{**base, **override})
                failed = {check["rule"] for check in result["checks"] if not check["passed"]}
                self.assertFalse(result["eligible"])
                self.assertIn(expected_rule, failed)


if __name__ == "__main__":
    unittest.main()
