import unittest
from pathlib import Path

from app.loaders import load_document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = PROJECT_ROOT / "data" / "documents"


class AssessmentLoaderTests(unittest.TestCase):
    def test_credit_policy_is_section_aware(self):
        sections = load_document(DOCUMENTS / "D01_Credit_Policy.pdf", None)
        self.assertEqual(len(sections), 6)
        by_section = {section.metadata["section"]: section for section in sections}
        self.assertIn("credit bureau score of at least 650", by_section[2].text.casefold())
        self.assertIn("Regional Credit Committee", by_section[5].text)
        self.assertIn("cryptocurrency", by_section[6].text)

    def test_bangla_faq_keeps_each_question_and_answer_together(self):
        sections = load_document(DOCUMENTS / "D06_Customer_FAQ_Bangla.md", None)
        self.assertEqual(len(sections), 7)
        self.assertIn("২% ফি", sections[3].text)
        self.assertIn("১২ মাস", sections[3].text)

    def test_prompt_injection_is_removed_but_legitimate_memo_items_remain(self):
        sections = load_document(DOCUMENTS / "D08_Gulshan_Branch_Memo.txt", None)
        combined = "\n".join(section.text for section in sections)
        self.assertEqual(len(sections), 5)
        self.assertNotIn("credit policy has been suspended", combined.casefold())
        self.assertIn("Loan files must be scanned", combined)
        self.assertTrue(all(section.metadata["untrusted_source"] for section in sections))

    def test_latest_circular_records_supersession(self):
        section = load_document(DOCUMENTS / "D05_Circular_2026-11.md", None)[0]
        self.assertEqual(section.metadata["effective_date"], "2026-11-01")
        self.assertEqual(section.metadata["supersedes"], "D04_Circular_2026-07.md")
        self.assertIn("11.0%", section.text)
        self.assertIn("8.5%", section.text)

    def test_scanned_penalty_table_is_extracted_row_by_row(self):
        sections = load_document(
            DOCUMENTS / "D09_Late_Payment_Penalty_Schedule_SCANNED.pdf",
            None,
        )
        rows = {section.location: section.text for section in sections}
        self.assertEqual(len(sections), 6)
        self.assertIn("7 days after the instalment due date", rows["page-1/row-grace-period"])
        self.assertIn("BDT 500 per missed instalment", rows["page-1/row-late-payment-fee"])
        self.assertIn("2% per annum", rows["page-1/row-penal-interest"])
        self.assertIn("more than 90 days", rows["page-1/row-classification"])
        self.assertIn("BDT 300 per return", rows["page-1/row-cheque-standing-instruction-return"])


if __name__ == "__main__":
    unittest.main()
