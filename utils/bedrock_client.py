"""
utils/bedrock_client.py
Centralized AWS Bedrock client — reused by all 3 agents.
"""

import json
import boto3
import logging
from typing import Optional
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import os

load_dotenv()
logger = logging.getLogger(__name__)


class BedrockClient:
    """Singleton wrapper around boto3 Bedrock runtime client."""

    def __init__(self, region: str = None):
        self.region = region or os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        self.model_id = os.getenv(
            "BEDROCK_MODEL_ID",
            "anthropic.claude-3-sonnet-20240229-v1:0"
        )
        self._client = None
        self._kb_client = None

    @property
    def client(self):
        if self._client is None:
            self._client = boto3.client(
                service_name="bedrock-runtime",
                region_name=self.region,
            )
        return self._client

    @property
    def kb_client(self):
        """Knowledge Base retrieval client."""
        if self._kb_client is None:
            self._kb_client = boto3.client(
                service_name="bedrock-agent-runtime",
                region_name=self.region,
            )
        return self._kb_client

    def invoke(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """
        Call Claude via Bedrock Messages API.

        Args:
            prompt: User message
            system: System prompt
            max_tokens: Max output tokens
            temperature: Sampling temperature (0 = deterministic)

        Returns:
            Model response as string
        """
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system

        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(response["body"].read())
            return result["content"][0]["text"]

        except ClientError as e:
            logger.error(f"Bedrock invocation failed: {e}")
            raise

    def retrieve_from_kb(
        self,
        query: str,
        knowledge_base_id: str = None,
        n_results: int = 5,
    ) -> list[dict]:
        """
        Retrieve relevant chunks from a Bedrock Knowledge Base (RAG).

        Args:
            query: Natural language query
            knowledge_base_id: KB ID (falls back to env var)
            n_results: Number of chunks to retrieve

        Returns:
            List of retrieved text chunks with scores
        """
        kb_id = knowledge_base_id or os.getenv("BEDROCK_KNOWLEDGE_BASE_ID")
        if not kb_id:
            logger.warning("No Knowledge Base ID provided — skipping RAG retrieval.")
            return []

        try:
            response = self.kb_client.retrieve(
                knowledgeBaseId=kb_id,
                retrievalQuery={"text": query},
                retrievalConfiguration={
                    "vectorSearchConfiguration": {"numberOfResults": n_results}
                },
            )
            return [
                {
                    "text": r["content"]["text"],
                    "score": r["score"],
                    "source": r.get("location", {}).get("s3Location", {}).get("uri", ""),
                }
                for r in response.get("retrievalResults", [])
            ]
        except ClientError as e:
            logger.error(f"Knowledge Base retrieval failed: {e}")
            return []


# Shared singleton
bedrock = BedrockClient()
