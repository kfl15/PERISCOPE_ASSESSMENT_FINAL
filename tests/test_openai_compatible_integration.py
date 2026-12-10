import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app.config import Settings
from app.service import AssistantService


class MockAIHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        """Hide normal mock-server request logs during the test."""
        return

    def _json_body(self):
        """Read the JSON body sent to the mock AI server."""
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def _respond(self, payload):
        """Return one JSON response from the mock AI server."""
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self):
        """Imitate OpenAI-compatible embedding and chat endpoints."""
        body = self._json_body()
        if self.path == "/v1/embeddings":
            texts = body.get("input", [])
            if isinstance(texts, str):
                texts = [texts]
            data = []
            for index, text in enumerate(texts):
                lowered = text.lower()
                data.append(
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": [
                            float("leave" in lowered),
                            float("manager" in lowered or "approve" in lowered),
                            0.1,
                        ],
                    }
                )
            self._respond({"object": "list", "model": "mock-embed", "data": data})
            return

        if self.path == "/v1/chat/completions":
            has_tool_result = any(message.get("role") == "tool" for message in body.get("messages", []))
            if not body.get("tools"):
                message = {
                    "role": "assistant",
                    "content": "Leave requires manager approval [policy.txt#document].",
                }
                finish_reason = "stop"
            elif not has_tool_result:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "search_documents",
                                "arguments": json.dumps({"query": "leave manager approval", "top_k": 1}),
                            },
                        }
                    ],
                }
                finish_reason = "tool_calls"
            else:
                message = {
                    "role": "assistant",
                    "content": "Leave requires manager approval [policy.txt#document].",
                }
                finish_reason = "stop"
            self._respond(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "mock-chat",
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
            )
            return

        self.send_error(404)


class OpenAICompatibleIntegrationTests(unittest.TestCase):
    def test_real_client_ingestion_and_tool_loop(self):
        """Check the full pipeline through a real HTTP client and mock server."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), MockAIHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                documents = root / "documents"
                databases = root / "databases"
                documents.mkdir()
                databases.mkdir()
                (documents / "policy.txt").write_text(
                    "Employees must obtain manager approval before taking annual leave.",
                    encoding="utf-8",
                )
                settings = Settings(
                    ai_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    ai_api_key="test-key",
                    chat_model="mock-chat",
                    embedding_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    embedding_api_key="test-key",
                    embedding_model="mock-embed",
                    vision_model="mock-vision",
                    documents_dir=documents,
                    databases_dir=databases,
                    chroma_path=root / "chroma",
                    chroma_collection="integration_test",
                    enable_vision=False,
                )
                service = AssistantService(settings)
                ingestion = service.ingest()
                self.assertEqual(ingestion["chunks"], 1)
                result = service.answer("Who approves annual leave?")
                self.assertIn("manager", result["answer"].lower())
                self.assertEqual(result["citations"], ["policy.txt#document"])
                self.assertEqual(result["evidence"][0]["type"], "document_chunk")
                self.assertIn("manager approval", result["evidence"][0]["text"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
