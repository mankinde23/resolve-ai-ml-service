import os
from functools import lru_cache

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class GeminiNotConfiguredError(Exception):
    pass


class GeminiClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.generation_model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash",
        )
        self.embedding_model = os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "gemini-embedding-001",
        )

        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise GeminiNotConfiguredError(
                "Gemini API key has not been configured."
            )

        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)

        return self._client

    async def embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()

        response = await client.aio.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )

        if not response.embeddings:
            raise RuntimeError("Gemini returned no embeddings.")

        return [
            list(embedding.values)
            for embedding in response.embeddings
        ]

    async def generate_resolution(self, prompt: str):
        client = self._get_client()

        response = await client.aio.models.generate_content(
            model=self.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=2500,
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "properties": {
                        "summary": {"type": "STRING"},
                        "probable_causes": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                        },
                        "troubleshooting_steps": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "title": {"type": "STRING"},
                                    "description": {"type": "STRING"},
                                    "risk": {"type": "STRING"},
                                    "requires_approval": {
                                        "type": "BOOLEAN"
                                    },
                                },
                                "required": [
                                    "title",
                                    "description",
                                    "risk",
                                    "requires_approval",
                                ],
                            },
                        },
                        "missing_information": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                        },
                        "escalation_recommended": {
                            "type": "BOOLEAN"
                        },
                        "escalation_reason": {"type": "STRING"},
                    },
                    "required": [
                        "summary",
                        "probable_causes",
                        "troubleshooting_steps",
                        "missing_information",
                        "escalation_recommended",
                        "escalation_reason",
                    ],
                },
            ),
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text


@lru_cache
def get_gemini_client() -> GeminiClient:
    return GeminiClient()