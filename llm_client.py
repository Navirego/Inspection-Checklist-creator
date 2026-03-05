"""Azure OpenAI client with error handling, retries, and structured outputs.

This module provides a production-ready wrapper around the Azure OpenAI API
with support for:
- Structured output via Pydantic models
- Multimodal input (text + images)
- Automatic retry with exponential backoff
- Comprehensive error handling
- Request/response logging
"""

import os
import json
import time
import logging
from typing import Type, TypeVar, Optional, List, Union

from openai import AzureOpenAI, APIError, RateLimitError, APIConnectionError, Timeout
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Configuration constants
DEFAULT_API_VERSION = "2024-12-01-preview"
DEFAULT_MODEL = "gpt-4.1"
DEFAULT_TEMPERATURE = 0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 1.0  # seconds
DEFAULT_TIMEOUT = 120  # seconds
MAX_IMAGE_SIZE_MB = 20  # per-image limit for logging warning


class LLMClientError(Exception):
    """Base exception for LLM client errors."""
    pass


class LLMConfigurationError(LLMClientError):
    """Raised when client configuration is invalid or missing."""
    pass


class LLMAPIError(LLMClientError):
    """Raised when the Azure OpenAI API returns an error."""
    pass


class LLMValidationError(LLMClientError):
    """Raised when response validation fails."""
    pass


def build_multimodal_content(
    text: str,
    images: Optional[List[str]] = None,
    detail: str = "auto",
) -> Union[str, List[dict]]:
    """Build user-message content, optionally including base64 images.

    Args:
        text: The text portion of the user message.
        images: Optional list of base64-encoded PNG strings (no data-URI prefix).
        detail: OpenAI vision detail level — "auto", "low", or "high".

    Returns:
        A plain string when there are no images (backward-compatible), or
        a list of content-part dicts when images are provided.

    Raises:
        ValueError: If detail is not one of the allowed values.

    Examples:
        >>> content = build_multimodal_content("Analyze this image")
        >>> isinstance(content, str)
        True
        >>> content = build_multimodal_content("Analyze", images=["abc123"])
        >>> isinstance(content, list)
        True
    """
    if detail not in {"auto", "low", "high"}:
        raise ValueError(f"detail must be 'auto', 'low', or 'high', got: {detail}")

    if not images:
        return text

    parts: List[dict] = [{"type": "text", "text": text}]
    for i, b64 in enumerate(images):
        if not b64:
            logger.warning("Skipping empty image at index %d", i)
            continue

        # Estimate size (base64 is ~4/3 of binary size)
        est_size_mb = (len(b64) * 3 / 4) / (1024 * 1024)
        if est_size_mb > MAX_IMAGE_SIZE_MB:
            logger.warning(
                "Image %d is large (~%.1f MB) — may impact token cost",
                i,
                est_size_mb,
            )

        parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{b64}",
                    "detail": detail,
                },
            }
        )

    return parts


class LLMClient:
    """Production-ready wrapper around Azure OpenAI API.

    Features:
    - Automatic retry with exponential backoff for transient errors
    - Structured output parsing with Pydantic models
    - Multimodal support (text + images)
    - Comprehensive error handling and logging

    Attributes:
        client: Azure OpenAI client instance.
        model: Deployed model name.
        timeout: Request timeout in seconds.
        max_retries: Maximum number of retry attempts for transient errors.

    Raises:
        LLMConfigurationError: If required environment variables are missing
            or invalid.

    Examples:
        >>> from models import FieldDefinition
        >>> client = LLMClient()
        >>> response = client.structured_call(
        ...     system_prompt="You are a data analyst",
        ...     user_prompt="Define a field for item number",
        ...     response_model=FieldDefinition
        ... )
    """

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: int = DEFAULT_TIMEOUT,
    ):
        """Initialize the Azure OpenAI client.

        Args:
            max_retries: Maximum number of retry attempts for transient errors.
            timeout: Request timeout in seconds.

        Raises:
            LLMConfigurationError: If AZURE_OPENAI_API_KEY or
                AZURE_OPENAI_ENDPOINT are not set.
        """
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION)

        if not api_key:
            raise LLMConfigurationError(
                "AZURE_OPENAI_API_KEY environment variable is required. "
                "Please set it in your .env file."
            )

        if not endpoint:
            raise LLMConfigurationError(
                "AZURE_OPENAI_ENDPOINT environment variable is required. "
                "Please set it in your .env file."
            )

        # Validate endpoint format
        if not endpoint.startswith(("http://", "https://")):
            raise LLMConfigurationError(
                f"AZURE_OPENAI_ENDPOINT must be a valid URL, got: {endpoint}"
            )

        self.client = AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=endpoint,
            timeout=timeout,
        )
        self.model = os.getenv("AZURE_OPENAI_MODEL", DEFAULT_MODEL)
        self.timeout = timeout
        self.max_retries = max_retries

        logger.info(
            "LLMClient initialized: model=%s, api_version=%s, "
            "max_retries=%d, timeout=%ds",
            self.model,
            api_version,
            max_retries,
            timeout,
        )

    def structured_call(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        images: Optional[List[str]] = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> T:
        """LLM call with Pydantic structured output (strict schema enforcement).

        Uses Azure OpenAI's structured output feature (beta.chat.completions.parse)
        to enforce the response conforms to the given Pydantic model schema.

        Args:
            system_prompt: System message content defining LLM behavior/role.
            user_prompt: User message text content.
            response_model: Pydantic model class for structured output parsing.
            images: Optional list of base64-encoded PNG strings to include
                as visual context alongside the text.
            temperature: Sampling temperature (0.0 = deterministic).

        Returns:
            Parsed instance of response_model.

        Raises:
            LLMAPIError: If the API call fails after all retries.
            LLMValidationError: If the response cannot be parsed into
                response_model.

        Examples:
            >>> from models import FieldDefinition
            >>> field = client.structured_call(
            ...     system_prompt="You are a data analyst",
            ...     user_prompt="Define a field named 'status'",
            ...     response_model=FieldDefinition
            ... )
            >>> field.name
            'status'
        """
        logger.info(
            "Structured call: model=%s, schema=%s, images=%d, temp=%.1f",
            self.model,
            response_model.__name__,
            len(images) if images else 0,
            temperature,
        )

        content = build_multimodal_content(user_prompt, images)

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.beta.chat.completions.parse(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                    temperature=temperature,
                    response_format=response_model,
                )

                parsed = response.choices[0].message.parsed
                if parsed is None:
                    raise LLMValidationError(
                        f"API returned None for parsed response. "
                        f"Raw content: {response.choices[0].message.content}"
                    )

                logger.info(
                    "Structured call succeeded on attempt %d: %s",
                    attempt,
                    type(parsed).__name__,
                )
                return parsed

            except (RateLimitError, APIConnectionError, Timeout) as e:
                if attempt < self.max_retries:
                    delay = DEFAULT_RETRY_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "Transient error on attempt %d/%d: %s. Retrying in %.1fs...",
                        attempt,
                        self.max_retries,
                        type(e).__name__,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "Structured call failed after %d attempts: %s",
                        self.max_retries,
                        str(e),
                    )
                    raise LLMAPIError(
                        f"API call failed after {self.max_retries} retries: {e}"
                    ) from e

            except ValidationError as e:
                logger.error("Response validation failed: %s", str(e))
                raise LLMValidationError(
                    f"Could not parse API response into {response_model.__name__}: {e}"
                ) from e

            except APIError as e:
                logger.error("API error: %s", str(e))
                raise LLMAPIError(f"Azure OpenAI API error: {e}") from e

            except Exception as e:
                logger.exception("Unexpected error during structured call")
                raise LLMAPIError(f"Unexpected error: {e}") from e

        # Should never reach here due to raise in loop, but satisfy type checker
        raise LLMAPIError("Exhausted all retry attempts")

    def json_call(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> dict:
        """LLM call expecting freeform JSON output.

        Uses Azure OpenAI's JSON mode to ensure the response is valid JSON.
        Does not enforce a specific schema.

        Args:
            system_prompt: System message content defining LLM behavior/role.
            user_prompt: User message text content.
            images: Optional list of base64-encoded PNG strings to include
                as visual context alongside the text.
            temperature: Sampling temperature (0.0 = deterministic).

        Returns:
            Parsed JSON dictionary from the LLM response.

        Raises:
            LLMAPIError: If the API call fails after all retries or if the
                response is not valid JSON.

        Examples:
            >>> result = client.json_call(
            ...     system_prompt="Return JSON with key 'status'",
            ...     user_prompt="What is the status?"
            ... )
            >>> 'status' in result
            True
        """
        logger.info(
            "JSON call: model=%s, images=%d, temp=%.1f",
            self.model,
            len(images) if images else 0,
            temperature,
        )

        content = build_multimodal_content(user_prompt, images)

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )

                content_str = response.choices[0].message.content
                if not content_str:
                    raise LLMValidationError("API returned empty content")

                parsed = json.loads(content_str)
                logger.info(
                    "JSON call succeeded on attempt %d: %d keys",
                    attempt,
                    len(parsed) if isinstance(parsed, dict) else 0,
                )
                return parsed

            except (RateLimitError, APIConnectionError, Timeout) as e:
                if attempt < self.max_retries:
                    delay = DEFAULT_RETRY_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "Transient error on attempt %d/%d: %s. Retrying in %.1fs...",
                        attempt,
                        self.max_retries,
                        type(e).__name__,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "JSON call failed after %d attempts: %s",
                        self.max_retries,
                        str(e),
                    )
                    raise LLMAPIError(
                        f"API call failed after {self.max_retries} retries: {e}"
                    ) from e

            except json.JSONDecodeError as e:
                logger.error(
                    "Invalid JSON response: %s", content_str[:200]
                )
                raise LLMValidationError(
                    f"API response is not valid JSON: {e}"
                ) from e

            except APIError as e:
                logger.error("API error: %s", str(e))
                raise LLMAPIError(f"Azure OpenAI API error: {e}") from e

            except Exception as e:
                logger.exception("Unexpected error during JSON call")
                raise LLMAPIError(f"Unexpected error: {e}") from e

        # Should never reach here due to raise in loop, but satisfy type checker
        raise LLMAPIError("Exhausted all retry attempts")
