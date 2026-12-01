"""
cos_storage.py – IBM Cloud Object Storage Integration for ResumeIQ
===================================================================
Provides optional archival of:
  - Uploaded resume PDFs  → bucket path: resumes/<session_id>/<filename>
  - JSON analysis reports → bucket path: reports/<session_id>/report.json

This module is a no-op when COS credentials are absent; the caller checks
`is_configured()` before calling upload functions.

Dependencies
------------
  pip install ibm-cos-sdk

Environment variables (all optional – set via Streamlit sidebar at runtime):
  COS_API_KEY          – IBM Cloud API key with Writer access to the bucket
  COS_INSTANCE_CRN     – Service Instance Resource CRN (resource_instance_id)
  COS_ENDPOINT         – Public or private regional endpoint URL
  COS_BUCKET           – Target bucket name
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class COSConfig:
    api_key: str
    instance_crn: str
    endpoint: str
    bucket: str


@dataclass
class UploadResult:
    success: bool
    object_key: str = ""
    message: str = ""


# ---------------------------------------------------------------------------
# Client factory (lazy – import ibm_boto3 only when needed)
# ---------------------------------------------------------------------------

def _build_client(config: COSConfig):  # type: ignore[return]
    """Return an ibm_boto3 S3 client, or raise ImportError if SDK is absent."""
    try:
        import ibm_boto3  # type: ignore
        from ibm_botocore.client import Config  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ibm-cos-sdk is not installed. "
            "Run: pip install ibm-cos-sdk"
        ) from exc

    client = ibm_boto3.client(
        "s3",
        ibm_api_key_id=config.api_key,
        ibm_service_instance_id=config.instance_crn,
        ibm_auth_endpoint="https://iam.cloud.ibm.com/identity/token",
        config=Config(signature_version="oauth"),
        endpoint_url=config.endpoint,
    )
    return client


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def is_configured(config: Optional[COSConfig]) -> bool:
    """Return True only when all four COS fields are non-empty."""
    if config is None:
        return False
    return all([config.api_key, config.instance_crn, config.endpoint, config.bucket])


def upload_pdf(
    config: COSConfig,
    pdf_bytes: bytes,
    filename: str,
    session_id: str,
) -> UploadResult:
    """
    Upload a resume PDF to COS.

    Object key: resumes/<session_id>/<filename>
    """
    object_key = f"resumes/{session_id}/{filename}"
    try:
        client = _build_client(config)
        client.put_object(
            Bucket=config.bucket,
            Key=object_key,
            Body=io.BytesIO(pdf_bytes),
            ContentType="application/pdf",
        )
        logger.info("COS upload OK: s3://%s/%s", config.bucket, object_key)
        return UploadResult(success=True, object_key=object_key, message="PDF archived.")
    except Exception as exc:  # noqa: BLE001
        logger.error("COS PDF upload failed: %s", exc)
        return UploadResult(success=False, message=str(exc))


def upload_report(
    config: COSConfig,
    report: dict,
    session_id: str,
) -> UploadResult:
    """
    Upload a JSON analysis report to COS.

    Object key: reports/<session_id>/report.json
    """
    object_key = f"reports/{session_id}/report.json"
    try:
        client = _build_client(config)
        body = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
        client.put_object(
            Bucket=config.bucket,
            Key=object_key,
            Body=io.BytesIO(body),
            ContentType="application/json",
        )
        logger.info("COS upload OK: s3://%s/%s", config.bucket, object_key)
        return UploadResult(success=True, object_key=object_key, message="Report archived.")
    except Exception as exc:  # noqa: BLE001
        logger.error("COS report upload failed: %s", exc)
        return UploadResult(success=False, message=str(exc))


def list_session_objects(config: COSConfig, session_id: str) -> list[str]:
    """
    Return all object keys under resumes/<session_id>/ and reports/<session_id>/.
    Useful for the dashboard to display archived artefacts.
    """
    prefixes = [f"resumes/{session_id}/", f"reports/{session_id}/"]
    keys: list[str] = []
    try:
        client = _build_client(config)
        for prefix in prefixes:
            response = client.list_objects_v2(Bucket=config.bucket, Prefix=prefix)
            for obj in response.get("Contents", []):
                keys.append(obj["Key"])
    except Exception as exc:  # noqa: BLE001
        logger.error("COS list failed: %s", exc)
    return keys


def build_config_from_dict(d: dict) -> Optional[COSConfig]:
    """
    Build a COSConfig from a dict (e.g. Streamlit session state).
    Returns None if any required key is missing or empty.
    """
    try:
        cfg = COSConfig(
            api_key=d["cos_api_key"].strip(),
            instance_crn=d["cos_instance_crn"].strip(),
            endpoint=d["cos_endpoint"].strip(),
            bucket=d["cos_bucket"].strip(),
        )
        return cfg if is_configured(cfg) else None
    except (KeyError, AttributeError):
        return None
