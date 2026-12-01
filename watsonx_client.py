"""
watsonx_client.py – IBM watsonx.ai REST Client for ResumeIQ
============================================================
Provides a thin, reusable client for the watsonx.ai text generation endpoint
with built-in IAM bearer-token caching and greedy decoding.

Design decisions
----------------
- IAM token is cached in-memory and auto-refreshed 60 s before expiry.
  The API key is read from the IBM_CLOUD_API_KEY environment variable by
  default; callers may also supply it explicitly to WatsonxClient().
- Greedy decoding (decoding_method="greedy") is used for both agents:
  reproducible, deterministic outputs are preferred over sampling diversity
  for structured JSON generation.
- Temperature 0.3 is passed but only takes effect when decoding_method is
  "sample"; it is kept here so callers can switch modes without code changes.
- Model: ibm/granite-4-h-small
- Endpoint pattern: {region_url}/ml/v1/text/generation?version=2023-05-29

Usage
-----
    from watsonx_client import WatsonxClient

    client = WatsonxClient(
        api_key="<your IBM Cloud API key>",
        project_id="<watsonx project id>",
        region_url="https://eu-de.ml.cloud.ibm.com",
    )
    text, prompt_tokens, completion_tokens, latency = client.generate(
        prompt="Analyse this resume: ...",
        max_new_tokens=1024,
    )
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IAM_TOKEN_URL: str = "https://iam.cloud.ibm.com/identity/token"
WATSONX_API_VERSION: str = "2023-05-29"
MODEL_ID: str = "ibm/granite-4-h-small"

# Generation defaults – shared by both agents
DEFAULT_TEMPERATURE: float = 0.3
DEFAULT_MAX_NEW_TOKENS: int = 1024

# Token refresh guard: refresh when fewer than this many seconds remain
_TOKEN_REFRESH_BUFFER_S: int = 60


# ---------------------------------------------------------------------------
# IAMTokenCache
# ---------------------------------------------------------------------------

class IAMTokenCache:
    """
    Thread-safe (GIL-protected) in-memory IAM bearer-token cache.

    The cache fetches a new token on first use and transparently refreshes it
    whenever the remaining lifetime drops below ``_TOKEN_REFRESH_BUFFER_S``
    seconds.  A single cache instance should be shared across all calls that
    use the same IBM Cloud API key.
    """

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError(
                "IBM Cloud API key must not be empty. "
                "Set IBM_CLOUD_API_KEY in your environment or pass it explicitly."
            )
        self._api_key: str = api_key
        self._token: Optional[str] = None
        self._expires_at: float = 0.0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def get_token(self) -> str:
        """Return a valid bearer token, refreshing if necessary."""
        if self._token and time.time() < self._expires_at - _TOKEN_REFRESH_BUFFER_S:
            return self._token
        logger.debug("IAM token cache miss – fetching new token.")
        self._token, self._expires_at = self._fetch()
        return self._token

    def invalidate(self) -> None:
        """Force the next call to re-fetch the token (useful after a 401)."""
        self._token = None
        self._expires_at = 0.0

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _fetch(self) -> tuple[str, float]:
        resp = requests.post(
            IAM_TOKEN_URL,
            data={
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": self._api_key,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        token: str = payload["access_token"]
        expires_in: int = int(payload.get("expires_in", 3600))
        expires_at: float = time.time() + expires_in
        logger.info("IAM token refreshed – valid for %d s.", expires_in)
        return token, expires_at


# ---------------------------------------------------------------------------
# WatsonxClient
# ---------------------------------------------------------------------------

class WatsonxClient:
    """
    Minimal watsonx.ai text-generation client used by both pipeline agents.

    Parameters
    ----------
    api_key      : IBM Cloud API key.  Falls back to ``IBM_CLOUD_API_KEY``
                   environment variable when not supplied.
    project_id   : watsonx.ai project ID.
    region_url   : Regional ML endpoint, e.g. ``https://eu-de.ml.cloud.ibm.com``.
    temperature  : Sampling temperature (default 0.3).  Unused when
                   ``decoding_method`` is ``"greedy"``.
    """

    def __init__(
        self,
        project_id: str,
        region_url: str,
        api_key: str = "",
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        resolved_key = api_key or os.environ.get("IBM_CLOUD_API_KEY", "")
        self._token_cache = IAMTokenCache(resolved_key)
        self._project_id = project_id
        self._region_url = region_url.rstrip("/")
        self._temperature = temperature

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        *,
        agent_label: str = "agent",
    ) -> tuple[str, int, int, float]:
        """
        Call the watsonx.ai text generation endpoint with greedy decoding.

        Parameters
        ----------
        prompt          : Full prompt string to send to the model.
        max_new_tokens  : Maximum tokens to generate (default 1024).
        agent_label     : Human-readable label used in log messages only.

        Returns
        -------
        (generated_text, prompt_tokens, completion_tokens, latency_seconds)
        """
        url = (
            f"{self._region_url}/ml/v1/text/generation"
            f"?version={WATSONX_API_VERSION}"
        )
        headers = {
            "Authorization": f"Bearer {self._token_cache.get_token()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        body = {
            "model_id": MODEL_ID,
            "project_id": self._project_id,
            "input": prompt,
            "parameters": {
                "decoding_method": "greedy",
                "max_new_tokens": max_new_tokens,
                # temperature is kept for reference / easy mode switch
                "temperature": self._temperature,
                "stop_sequences": ["</answer>"],
            },
        }

        logger.debug("[%s] POST %s  max_new_tokens=%d", agent_label, url, max_new_tokens)
        t0 = time.monotonic()
        resp = requests.post(url, json=body, headers=headers, timeout=120)
        latency = time.monotonic() - t0

        # On 401, invalidate cache and retry once
        if resp.status_code == 401:
            logger.warning("[%s] 401 received – refreshing IAM token and retrying.", agent_label)
            self._token_cache.invalidate()
            headers["Authorization"] = f"Bearer {self._token_cache.get_token()}"
            t0 = time.monotonic()
            resp = requests.post(url, json=body, headers=headers, timeout=120)
            latency = time.monotonic() - t0

        resp.raise_for_status()
        data = resp.json()

        result_obj = data["results"][0]
        generated_text: str = result_obj["generated_text"]
        prompt_tokens: int = result_obj.get("input_token_count", 0)
        completion_tokens: int = result_obj.get("generated_token_count", 0)

        logger.info(
            "[%s] done in %.2f s  prompt=%d  completion=%d tokens",
            agent_label, latency, prompt_tokens, completion_tokens,
        )
        return generated_text, prompt_tokens, completion_tokens, latency
