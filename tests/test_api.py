import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main


class FakeService:
    def __init__(self, result=None):
        self.result = result or {
            "answer": "The minimum credit score is 650.",
            "citations": ["D01_Credit_Policy.pdf#page=2"],
            "evidence": [{"internal": "not public"}],
            "tool_trace": [{"internal": "not public"}],
            "routing_trace": {"internal": "not public"},
        }
        self.last_ingestion_error = None

    def ingest(self):
        return {"status": "ready"}

    def health(self):
        return {"status": "ready"}

    def answer(self, question):
        self.question = question
        return self.result


class AskApiContractTests(unittest.TestCase):
    def client_for(self, fake_service):
        return patch.object(main, "service", fake_service), TestClient(main.app)

    def test_ask_returns_exact_required_fields(self):
        fake = FakeService()
        service_patch, client = self.client_for(fake)
        with service_patch, client:
            response = client.post("/ask", json={"question": "  Minimum credit score?  "})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {"answer", "citations", "status"})
        self.assertEqual(response.json()["status"], "answered")
        self.assertEqual(response.json()["citations"], ["D01_Credit_Policy.pdf"])
        self.assertEqual(fake.question, "Minimum credit score?")

    def test_not_found_has_no_citations(self):
        fake = FakeService(
            {
                "answer": "I don't know based on the provided sources.",
                "citations": ["irrelevant.txt#document"],
            }
        )
        service_patch, client = self.client_for(fake)
        with service_patch, client:
            response = client.post("/ask", json={"question": "Do you offer home loans?"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "not_found")
        self.assertEqual(response.json()["citations"], [])

    def test_embedded_unknown_phrase_is_not_found(self):
        fake = FakeService(
            {
                "answer": "No home-loan evidence. I don't know based on the provided sources.",
                "citations": ["D01_Credit_Policy.pdf"],
            }
        )
        service_patch, client = self.client_for(fake)
        with service_patch, client:
            response = client.post("/ask", json={"question": "Home-loan rate?"})
        self.assertEqual(response.json()["status"], "not_found")
        self.assertEqual(response.json()["citations"], [])

    def test_explicit_not_found_status_supports_localized_answers(self):
        fake = FakeService(
            {
                "answer": "প্রদত্ত উৎসে এই তথ্য নেই।",
                "citations": ["irrelevant.txt#document"],
                "status": "not_found",
            }
        )
        service_patch, client = self.client_for(fake)
        with service_patch, client:
            response = client.post("/ask", json={"question": "হোম লোন আছে?"})

        self.assertEqual(response.json()["status"], "not_found")
        self.assertEqual(response.json()["citations"], [])

    def test_whitespace_question_is_rejected(self):
        service_patch, client = self.client_for(FakeService())
        with service_patch, client:
            response = client.post("/ask", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

    def test_old_chat_endpoint_is_removed(self):
        service_patch, client = self.client_for(FakeService())
        with service_patch, client:
            response = client.post("/chat", json={"question": "test"})
        self.assertEqual(response.status_code, 404)

    def test_health_is_retained(self):
        service_patch, client = self.client_for(FakeService())
        with service_patch, client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ready"})

    def test_internal_error_uses_stable_public_message(self):
        fake = FakeService()

        def fail(_question):
            raise RuntimeError("provider secret details")

        fake.answer = fail
        service_patch, client = self.client_for(fake)
        with service_patch, client:
            response = client.post("/ask", json={"question": "test"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Unable to answer the question."})


if __name__ == "__main__":
    unittest.main()
