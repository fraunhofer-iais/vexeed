"""OpenAI-compatible GenAI client used for LLM-based mutations."""

from __future__ import annotations

import os
from typing import Any, ClassVar

from openai import APIConnectionError, AuthenticationError, OpenAI
from pydantic import Field

from vexeed.utils.custom_exceptions import ConnectionError
from vexeed.utils.strict_model import StrictSpec
from vexeed.utils.custom_exceptions import ConfigurationError


class GenAIClient:
    """Lightweight singleton wrapper around an OpenAI-compatible Chat Completions API.

    Works with any endpoint that implements the OpenAI API. The endpoint is
    always taken from ``Spec.base_url``; there is no implicit default.
    """

    _instance: ClassVar[GenAIClient | None] = None
    _initialized: ClassVar[bool] = False

    # ------------------------------------------------------------------
    # Spec
    # ------------------------------------------------------------------

    class Spec(StrictSpec):
        """GenAI settings used to configure the client.

        Attributes:
            base_url (str): Base URL of the OpenAI-compatible API endpoint, e.g.
                ``https://api.openai.com/v1``. Required.
            default_headers (dict[str, str] | None): Extra HTTP headers sent with every
                request.
            mutation_timeout (float): Hard per-mutation timeout in seconds, including
                any LLM call.
        """

        base_url: str = Field(
            min_length=1,
            description=(
                "Base URL of the OpenAI-compatible API endpoint, "
                "e.g. https://api.openai.com/v1. Required."
            ),
        )
        default_headers: dict[str, str] | None = Field(
            default=None,
            description="Extra HTTP headers sent with every request.",
        )
        mutation_timeout: float = Field(
            default=10.0,
            description=(
                "Hard per-mutation timeout in seconds (default 10s). Bounds how "
                "long a single mutation - including any LLM call - is allowed to "
                "run before the parallel mutation strategy abandons it and all "
                "of that iteration's worker threads are forcibly joined/stopped."
            ),
        )

    # ------------------------------------------------------------------
    # Singleton construction
    # ------------------------------------------------------------------

    def __new__(
        cls, spec: GenAIClient.Spec | None = None, api_key: str | None = None
    ) -> GenAIClient:
        """Ensures only a single instance of GenAIClient ever exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, spec: GenAIClient.Spec | None = None, api_key: str | None = None) -> None:
        """Initialises the GenAI client.

        Args:
            spec (Optional[GenAIClient.Spec]): Non-secret configuration.
                Required on first initialisation. Ignored on subsequent calls
                since the client is a singleton.
            api_key (Optional[str]): Explicit runtime key, used by the dashboard.
                Campaigns leave this unset and read ``API_KEY`` from the
                environment instead.

        Raises:
            ValueError: If ``spec`` is None on first initialisation, or if the
                API key is missing.
        """
        # Singleton guard: skip re-initialisation once already set up.
        if GenAIClient._initialized:
            return

        if spec is None:
            raise ValueError("GenAIClient must be initialized with a spec on first use.")

        api_key = api_key or os.getenv("API_KEY")
        if not api_key:
            raise ValueError("API key argument or API_KEY environment variable is required.")

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            # Use the configured mutation timeout as the client-wide default
            # request timeout, so any call that doesn't explicitly override
            # it is still bounded (previously referenced non-existent
            # `spec.request_timeout` / `spec.max_retries` fields).
            "timeout": spec.mutation_timeout,
            # Always passed explicitly, so the OpenAI SDK never falls back to
            # OPENAI_BASE_URL or api.openai.com.
            "base_url": spec.base_url,
        }
        if spec.default_headers is not None:
            kwargs["default_headers"] = spec.default_headers

        self._client = OpenAI(**kwargs)

        # Exposed so callers (e.g. LLMTextMutation) can read/forward it
        # explicitly to individual requests.
        self.mutation_timeout = spec.mutation_timeout

        GenAIClient._initialized = True

    # ------------------------------------------------------------------
    # Singleton interface
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(cls) -> GenAIClient | None:
        """Returns the singleton instance, or None if not initialised.

        Returns:
            Optional[GenAIClient]: The singleton instance, or None.
        """
        if cls._instance is None or not cls._initialized:
            return None
        return cls._instance

    @classmethod
    def get(cls) -> GenAIClient:
        """Returns the singleton instance.

        Returns:
            GenAIClient: The singleton instance.

        Raises:
            RuntimeError: If the client has not been initialised.
        """
        if cls._instance is None or not cls._initialized:
            raise RuntimeError(
                "GenAIClient not initialized. Create an instance with GenAIClient(spec) first."
            )
        return cls._instance

    @classmethod
    def is_initialized(cls) -> bool:
        """Checks if the client has been initialised.

        Returns:
            bool: True if initialised, False otherwise.
        """
        return cls._instance is not None and cls._initialized

    @classmethod
    def reset(cls) -> None:
        """Resets the singleton instance.

        Useful for testing or reinitialising with a different configuration.
        """
        cls._instance = None
        cls._initialized = False

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    def verify_credentials(self) -> bool:
        """Verifies that the credentials are valid.

        Returns:
            bool: True if credentials are valid, False if authentication failed.

        Raises:
            ConnectionError: If a connection to the API could not be established.
        """
        try:
            # Listing models is a cheap call that also validates auth.
            self._client.models.list()
        except AuthenticationError:
            raise ConfigurationError("Authentication failed: API key is missing or invalid.")
        except APIConnectionError as e:
            raise ConnectionError("Failed to establish connection with GenAI provider.") from e
        return True

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        timeout: float | None = None,
        seed: int | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Creates a chat completion and returns the raw JSON response.

        Args:
            model (str): Name of the model to use.
            messages (List[Dict[str, str]]): List of message dicts with ``role`` and
                ``content`` keys.
            temperature (float): Sampling temperature for generation.
            timeout (Optional[float]): Request timeout in seconds. Defaults to
                ``self.mutation_timeout`` when not provided (passing ``None``
                straight to the OpenAI SDK would disable the timeout entirely).
            seed (Optional[int]): Optional deterministic seed. Defaults to None.
            stream (bool): Whether to stream the response. Defaults to False.

        Returns:
            Dict[str, Any]: Raw JSON response as a dictionary.

        Raises:
            Exception: Any exception raised by the underlying OpenAI client is propagated.
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "stream": bool(stream),
        }
        if seed is not None:
            kwargs["seed"] = int(seed)

        effective_timeout = timeout if timeout is not None else self.mutation_timeout
        response = self._client.chat.completions.create(timeout=effective_timeout, **kwargs)
        return response.model_dump()

    def simple_completion(
        self,
        model: str,
        prompt: str,
        temperature: float,
        system_prompt: str | None = None,
        timeout: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Convenience wrapper for simple single-turn completions.

        Args:
            model (str): Name of the model to use.
            prompt (str): The user prompt.
            temperature (float): Sampling temperature for generation.
            system_prompt (Optional[str]): Optional system prompt. Defaults to None.
            timeout (Optional[float]): Request timeout in seconds. Defaults to
                ``self.mutation_timeout`` when not provided.
            seed (Optional[int]): Optional deterministic seed. Defaults to None.

        Returns:
            str: The assistant's response content as a string.
        """
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.chat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            timeout=timeout,
            seed=seed,
        )
        return response["choices"][0]["message"]["content"]

    def response(
        self,
        model: str,
        input: str,
        instructions: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Convenience wrapper for the newer ``responses`` API endpoint.

        Args:
            model (str): Name of the model to use.
            input (str): The input/prompt text.
            instructions (Optional[str]): Optional system-level instructions.
                Defaults to None.
            timeout (Optional[float]): Request timeout in seconds. Defaults to
                ``self.mutation_timeout`` when not provided.

        Returns:
            str: The generated output text.
        """
        kwargs: dict[str, Any] = {"model": model, "input": input}
        if instructions is not None:
            kwargs["instructions"] = instructions

        effective_timeout = timeout if timeout is not None else self.mutation_timeout
        response = self._client.responses.create(timeout=effective_timeout, **kwargs)
        return response.output_text
