from __future__ import annotations

import base64

from openai import OpenAI


class VisionDescriber:
    def __init__(self, client: OpenAI, model: str) -> None:
        """Remember which AI client and vision model should inspect images."""
        self.client = client
        self.model = model

    def __call__(self, data: bytes, mime_type: str, context: str) -> str:
        """Send one image to the vision model and return its description."""
        encoded = base64.b64encode(data).decode("ascii")
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=1000,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract information faithfully for later question answering. "
                        "Transcribe visible text, then describe tables, charts, diagrams, "
                        "labels, and relevant relationships. Do not infer unseen facts."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": context},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                        },
                    ],
                },
            ],
        )
        return (response.choices[0].message.content or "").strip()

