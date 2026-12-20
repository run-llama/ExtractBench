"""Provider for Extend AI EXTRACT using the official Python SDK.

Based on Extend AI documentation: https://docs.extend.ai/developers/sd-ks
SDK: pip install extend-ai
"""

import hashlib
import json
import os
import re
import threading
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from extend_ai import Extend
from extend_ai.core.api_error import ApiError
from extend_ai.core.request_options import RequestOptions

from extract_bench.inference.cost_accounting import record_response_cost
from extract_bench.inference.cost_contract import (
    COMPLETE,
    COST_ACCOUNTING,
    COST_PER_PAGE_USD,
    COST_USD,
    KNOWN_COST_USD,
    RAW_COST_COMPLETE,
)
from extract_bench.inference.events import emit_provider_event
from extract_bench.inference.limits import DEFAULT_POLL_INTERVAL_S, ExecutionBudget, execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.citations import (
    extract_extend_field_citations,
    format_field_path,
)
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.extract_output import ExtractOutput
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from extract_bench.schemas.product import ProductType

# Extend bills file parsing separately from document processing for older
# response payloads where processor_run.usage.credits covers extraction only.
# Newer payloads can include usage.totalCredits, which is the authoritative
# roll-up for work triggered by the run. Override the parse estimate per
# pipeline with `parse_credits_per_page` when totalCredits is absent.
# Source: https://docs.extend.ai/general/how-credits-work
DEFAULT_PARSE_CREDITS_PER_PAGE = 2.0

# Conversion rate for saved configurations without an explicit usd_per_credit.
USD_PER_CREDIT = 0.0125

EXTEND_METADATA_KEY = "_extend_metadata"

# JSON Schema properties not supported by Extend AI
UNSUPPORTED_SCHEMA_PROPERTIES = {
    "$defs",
    "$schema",
    "pattern",
    "not",
    "allOf",
    "anyOf",
    "oneOf",
    "if",
    "then",
    "else",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "patternProperties",
    "format",
    "const",
    "contentMediaType",
    "contentEncoding",
    "default",
    "examples",
    "definitions",
    "title",
}

# Property names Extend AI reserves for internal use and rejects at processor
# creation ("Field key '<name>' is reserved for internal use"). These are legal
# JSON Schema keys accepted by every other provider, so we rename them to a
# collision-free alias only in the schema submitted to Extend and restore the
# original name in the result -- the shared dataset schema/GT are never touched.
RESERVED_PROPERTY_NAMES = frozenset({"id"})


def _adapt_schema_for_extend(
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, dict[str, str]]]:
    """
    Adapt a JSON schema for Extend AI compatibility.

    Extend AI has limited JSON Schema support:
    1. Array items must have type "object" (no primitive arrays like string[])
    2. Object schemas must declare at least one property (no empty-object items)
    3. A handful of property names ("id", ...) are reserved
    4. Many advanced keywords (pattern, not, allOf, etc.) are not supported

    This adapter:
    - Wraps primitive array items in objects with a "value" property
    - Treats an array whose items are an empty object ({} == "return an empty
      array") as a primitive string array, so Extend accepts it
    - Renames reserved property names to a collision-free alias
    - Strips unsupported schema properties

    Returns:
        tuple: (adapted_schema, primitive_array_paths, renamed_props) where
               primitive_array_paths maps array JSON paths to the primitive
               types that were wrapped, and renamed_props maps each parent
               object's JSON path to an {alias: original_name} table.
    """
    primitive_array_paths: dict[str, list[str]] = {}
    renamed_props: dict[str, dict[str, str]] = {}

    def alias_for(name: str, siblings: dict[str, Any]) -> str:
        """Pick a non-reserved alias that does not collide with a sibling key."""
        candidate = f"{name}_field"
        while candidate in siblings or candidate in RESERVED_PROPERTY_NAMES:
            candidate = f"{candidate}_"
        return candidate

    def resolve_json_pointer(ref: str) -> dict[str, Any] | None:
        if not ref.startswith("#/"):
            return None

        current: Any = schema
        for raw_part in ref[2:].split("/"):
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, dict):
                return None
            current = current.get(part)

        return current if isinstance(current, dict) else None

    def is_null_schema(node: Any) -> bool:
        return isinstance(node, dict) and node.get("type") == "null"

    def normalize_nullable_schema(node: dict[str, Any]) -> dict[str, Any]:
        """Preserve nullable primitives in the type-list shape Extend accepts."""
        node_type = node.get("type")
        # Extend rejects nullable container types. Container optionality is
        # retained by leaving these properties out of their parent's required.
        if isinstance(node_type, list):
            if "array" in node_type or "object" in node_type:
                return {**node, "type": "array" if "array" in node_type else "object"}
        for union_key in ("anyOf", "oneOf"):
            options = node.get(union_key)
            if not isinstance(options, list):
                continue
            non_null_options = [option for option in options if not is_null_schema(option)]
            nullable = len(non_null_options) < len(options)
            if len(non_null_options) == 1:
                result = dict(resolve_ref_node(non_null_options[0]))
            else:
                types = [option.get("type") if isinstance(option, dict) else None for option in non_null_options]
                if not (
                    "string" in types
                    and ("number" in types or "integer" in types)
                    and all(value in ("string", "number", "integer") for value in types)
                ):
                    continue
                # Extend cannot express mixed number/string primitives. Text
                # preserves quantities such as both 12 and "as needed".
                result = {"type": "string"}
            if "type" not in result:
                continue
            if nullable and result["type"] not in ("array", "object"):
                result_type = result["type"]
                if isinstance(result_type, list):
                    result["type"] = result_type if "null" in result_type else [*result_type, "null"]
                else:
                    result["type"] = [result_type, "null"]
            for key, value in node.items():
                if key != union_key and key not in result:
                    result[key] = value
            return result

        return node

    def is_nullable_container(node: dict[str, Any]) -> bool:
        node = resolve_ref_node(node)
        node_type = node.get("type")
        if isinstance(node_type, list):
            return "null" in node_type and ("array" in node_type or "object" in node_type)
        for key in ("anyOf", "oneOf"):
            options = node.get(key)
            if isinstance(options, list) and any(is_null_schema(option) for option in options):
                return normalize_nullable_schema(node).get("type") in ("array", "object")
        return False

    def non_null_type(node: dict[str, Any]) -> Any:
        """Inspect the container/item type without changing the emitted schema."""
        node_type = node.get("type")
        if isinstance(node_type, list):
            types = [value for value in node_type if value != "null"]
            return types[0] if len(types) == 1 else node_type
        return node_type

    def resolve_ref_node(node: dict[str, Any]) -> dict[str, Any]:
        ref = node.get("$ref")
        if isinstance(ref, str):
            resolved = resolve_json_pointer(ref)
            if resolved is not None:
                merged = dict(resolved)
                for key, value in node.items():
                    if key != "$ref":
                        merged[key] = value
                return merged
        return node

    def adapt_node(node: dict[str, Any], path: str = "") -> dict[str, Any]:
        if not isinstance(node, dict):
            return node

        node = resolve_ref_node(node)
        node = normalize_nullable_schema(node)
        node = resolve_ref_node(node)
        result: dict[str, Any] = {}
        node_type = non_null_type(node)

        for key, value in node.items():
            # Skip unsupported properties
            if key in UNSUPPORTED_SCHEMA_PROPERTIES:
                continue

            if key == "properties" and isinstance(value, dict):
                # Recurse into properties, renaming any reserved key. The child
                # path keeps the ORIGINAL name so primitive_array_paths and the
                # result adapter stay aligned; only the emitted key is aliased.
                adapted_props: dict[str, Any] = {}
                for prop_name, prop_schema in value.items():
                    child_path = f"{path}.{prop_name}" if path else prop_name
                    out_name = prop_name
                    if prop_name in RESERVED_PROPERTY_NAMES:
                        out_name = alias_for(prop_name, value)
                        renamed_props.setdefault(path, {})[out_name] = prop_name
                    adapted_props[out_name] = adapt_node(prop_schema, child_path)
                result["properties"] = adapted_props
            elif key == "required" and isinstance(value, list):
                properties = node.get("properties") or {}
                result[key] = [name for name in value if not is_nullable_container(properties.get(name) or {})]
            elif key == "items" and node_type == "array":
                # Handle array items
                if isinstance(value, dict):
                    resolved_items = normalize_nullable_schema(resolve_ref_node(value))
                    items_type = non_null_type(resolved_items)
                    is_empty_object = items_type == "object" and not resolved_items.get("properties")
                    # A primitive array, or an empty-object array (a field whose
                    # values are never populated -- GT is always []). Extend
                    # rejects both, so wrap them in an object with a "value" key.
                    if items_type in ("string", "number", "integer", "boolean") or is_empty_object:
                        wrapped_type: str = "string" if is_empty_object else str(items_type)
                        primitive_array_paths[path] = [wrapped_type]
                        result["items"] = {
                            "type": "object",
                            "properties": {"value": {"type": "string" if is_empty_object else resolved_items["type"]}},
                        }
                    else:
                        # Recurse into object items
                        result["items"] = adapt_node(value, f"{path}[items]")
                else:
                    result["items"] = value
            elif isinstance(value, dict):
                result[key] = adapt_node(value, path)
            elif isinstance(value, list):
                result[key] = [adapt_node(item, path) if isinstance(item, dict) else item for item in value]
            else:
                result[key] = value

        return result

    adapted = adapt_node(schema)
    return adapted, primitive_array_paths, renamed_props


def _adapt_result_from_extend(
    data: Any,
    primitive_array_paths: dict[str, list[str]],
    renamed_props: dict[str, dict[str, str]] | None = None,
    path: str = "",
) -> Any:
    """
    Adapt extraction results back to match the original schema.

    Unwraps primitive values that were wrapped in objects for Extend AI
    compatibility, and restores any reserved property name that was aliased in
    the submitted schema.
    """
    renamed_props = renamed_props or {}

    if data is None:
        return None

    if isinstance(data, dict):
        result = {}
        rename_here = renamed_props.get(path, {})
        for key, value in data.items():
            original_key = rename_here.get(key, key)
            current_path = f"{path}.{original_key}" if path else f"{original_key}"
            result[original_key] = _adapt_result_from_extend(value, primitive_array_paths, renamed_props, current_path)
        return result

    if isinstance(data, list):
        # Check if this array path had primitive items that were wrapped
        if path in primitive_array_paths:
            # Unwrap the "value" from each object
            return [item.get("value") if isinstance(item, dict) else item for item in data]
        else:
            # Recurse into array items
            return [
                _adapt_result_from_extend(item, primitive_array_paths, renamed_props, f"{path}[items]") for item in data
            ]

    return data


def _restore_adapted_citation_path(
    path: str | None,
    primitive_array_paths: dict[str, list[str]],
    renamed_props: dict[str, dict[str, str]] | None = None,
) -> str | None:
    """Undo Extend schema adaptations (wrapped primitive arrays, aliased keys) on citation paths."""
    if not path:
        return path
    renamed_props = renamed_props or {}
    parts = re.findall(r"[^.\[\]]+|\[\d+\]", path)
    restored: list[str] = []
    template = ""
    for index, part in enumerate(parts):
        if part.startswith("["):
            restored.append(part)
            template += "[items]"
            continue
        if (
            part == "value"
            and index == len(parts) - 1
            and template.endswith("[items]")
            and template.removesuffix("[items]") in primitive_array_paths
        ):
            continue
        original = renamed_props.get(template, {}).get(part, part)
        restored.append(original)
        template += ("." if template else "") + original
    return format_field_path(restored)


def _coerce_nonnegative_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value >= 0:
        return float(value)
    return None


def _attach_cost_stats(raw_output: dict[str, Any], pipeline_config: dict[str, Any]) -> None:
    """Surface Extend billing data as top-level raw_output keys.

    build_operational_stats picks up `credits_used`, `parse_credits`,
    `total_credits`, `cost_usd` and `cost_per_page_usd` from raw_output, and
    `num_pages` additionally enables per-page latency. Called from both
    run_inference (so .raw.json is self-describing) and normalize (so
    `bench inference renormalize` backfills stats on older runs).
    """
    processor_run = raw_output.get("processor_run") or {}

    num_pages = 0
    for file_info in processor_run.get("files") or []:
        page_count = ((file_info or {}).get("metadata") or {}).get("page_count")
        if isinstance(page_count, (int, float)):
            num_pages += int(page_count)
    if num_pages:
        raw_output["num_pages"] = num_pages

    # Doc-processing (extraction) credits, measured by the API. Absent for
    # runs created before 2025-10-07 or on legacy billing.
    usage = processor_run.get("usage") or {}
    credits_used = _coerce_nonnegative_float(usage.get("credits"))
    total_credits_from_usage = _coerce_nonnegative_float(usage.get("totalCredits"))
    if total_credits_from_usage is None:
        total_credits_from_usage = _coerce_nonnegative_float(usage.get("total_credits"))
    raw_output[RAW_COST_COMPLETE] = total_credits_from_usage is not None or (credits_used is not None and num_pages > 0)
    if credits_used is None and total_credits_from_usage is None:
        return
    if credits_used is not None:
        raw_output["credits_used"] = credits_used

    if total_credits_from_usage is not None:
        total_credits = total_credits_from_usage
        if credits_used is not None:
            raw_output["parse_credits"] = max(0.0, total_credits - credits_used)
    else:
        parse_credits_per_page = float(pipeline_config.get("parse_credits_per_page", DEFAULT_PARSE_CREDITS_PER_PAGE))
        parse_credits = parse_credits_per_page * num_pages
        raw_output["parse_credits"] = parse_credits
        total_credits = float(credits_used or 0.0) + parse_credits
    raw_output["total_credits"] = total_credits

    # USD conversion at PAYG list pricing so the dashboard cost columns populate.
    rate = float(pipeline_config.get("usd_per_credit", USD_PER_CREDIT))
    raw_output["usd_per_credit"] = rate
    cost_usd = total_credits * rate
    raw_output[COST_USD] = cost_usd
    if num_pages:
        raw_output["credits_per_page"] = total_credits / num_pages
        raw_output[COST_PER_PAGE_USD] = cost_usd / num_pages


@register_provider("extend")
class ExtendProvider(Provider):
    """
    Provider for Extend AI document extraction using the official SDK.

    This provider uses the extend-ai Python SDK for extraction tasks.
    SDK Documentation: https://docs.extend.ai/developers/sd-ks

    Workflow:
    1. Upload file via client.file.upload()
    2. Create processor with schema via client.processor.create() (cached per schema hash)
    3. Run processor via client.processor_run.create() with sync=True

    Note: This provider adapts schemas to handle Extend AI's limited JSON Schema support:
    - Primitive arrays (string[], number[]) are wrapped in objects
    - Unsupported properties (pattern, not, allOf, etc.) are stripped
    """

    _poll_interval_config_key = "async_poll_interval"
    _attach_cost_stats = staticmethod(_attach_cost_stats)

    def __init__(
        self,
        provider_name: str,
        base_config: dict[str, Any] | None = None,
    ):
        """
        Initialize the provider.

        :param provider_name: Name of the provider
        :param base_config: Optional configuration with:
            - `api_key`: Extend AI API key (defaults to EXTEND_API_KEY env var)
            - `base_url`: Optional base URL for different deployments
              (default: https://api.extend.ai, alternatives: https://api.us2.extend.app,
               https://api.eu1.extend.ai)
            - `processor_name_prefix`: Prefix for processor names (default: "bench_")
            - `timeout`: Request timeout in seconds (default: 300)
        """
        super().__init__(provider_name, base_config)

        # Get API key
        api_key = self.base_config.get("api_key") or os.getenv("EXTEND_API_KEY")
        if not api_key:
            raise ProviderConfigError(
                "Extend AI API key is required. Set EXTEND_API_KEY environment variable or pass api_key in base_config."
            )

        # Configuration
        self._processor_name_prefix = self.base_config.get("processor_name_prefix", "bench_")
        timeout = self.base_config.get("timeout", 300)

        # Async run mode. When enabled, the processor run is created WITHOUT
        # sync=True and we poll the get endpoint until it reaches a terminal
        # status. This sidesteps two problems with the synchronous path:
        #   1. Extend's sync API has a hard 5-minute server cap, so any run
        #      slower than that can never return a result synchronously.
        #   2. A sync call that outlives the client timeout raises a client-side
        #      ReadTimeout, which the harness treats as transient and retries —
        #      and every retry re-uploads and starts a NEW billed run
        #      server-side while the original keeps running. One slow document
        #      can be billed several times and still be recorded as a failure.
        # Polling a single created run to completion fixes both, and transient
        # errors while polling re-poll the SAME run instead of creating another.
        # Enabled per-pipeline via config {"async_run": true}.
        self._async_run = bool(self.base_config.get("async_run", False))
        self._async_max_poll_errors = int(self.base_config.get("async_max_poll_errors", 15))

        # Initialize the Extend client
        client_kwargs: dict[str, Any] = {
            "token": api_key,
            "timeout": float(timeout),
        }

        # Optional base URL for different deployments (US2, EU1, etc.)
        base_url = self.base_config.get("base_url")
        if base_url:
            client_kwargs["base_url"] = base_url
        if "api_version" in self.base_config:
            client_kwargs["extend_api_version"] = self.base_config["api_version"]

        self._client = Extend(**client_kwargs)

        # Cache for processor IDs by schema hash (thread-safe)
        self._processor_cache: dict[str, str] = {}
        self._processor_cache_lock = threading.Lock()
        self._active_budgets: dict[str, ExecutionBudget] = {}
        self._active_budgets_lock = threading.Lock()

    def cancel(self, example_id: str) -> bool:
        with self._active_budgets_lock:
            budget = self._active_budgets.get(example_id)
        if budget is None:
            return False
        budget.cancel()
        return True

    @staticmethod
    def _request_options() -> RequestOptions:
        # Fern types seconds as int; its HTTP transport also accepts fractional seconds.
        return cast(RequestOptions, {"timeout_in_seconds": execution_budget().remaining(), "max_retries": 0})

    def _get_config_hash(self, config: dict[str, Any]) -> str:
        """Get a deterministic hash of a config for caching processors."""
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]

    def _handle_api_error(self, e: ApiError, context: str) -> None:
        """Convert SDK ApiError to appropriate ProviderError."""
        status_code = getattr(e, "status_code", None)
        error_body = getattr(e, "body", str(e))

        if status_code == 429:
            raise ProviderRateLimitError(f"Rate limit exceeded during {context}: {error_body}")
        elif status_code in (502, 503, 504):
            raise ProviderTransientError(f"Transient error during {context}: {status_code} - {error_body}")
        elif status_code and status_code >= 400:
            raise ProviderPermanentError(f"Error during {context}: {status_code} - {error_body}")
        else:
            raise ProviderPermanentError(f"API error during {context}: {error_body}")

    def _upload_file(self, file_path: str) -> str:
        """
        Upload a file to Extend AI.

        :param file_path: Path to the file to upload
        :return: File ID from Extend AI
        :raises ProviderError: For any upload errors
        """
        try:
            with Path(file_path).open("rb") as f:
                upload_response = self._client.files.upload(file=f, request_options=self._request_options())

            # API 2025-04-21 wraps the file; API 2026-02-09 returns it directly.
            # The SDK permits missing fields, so hasattr(id) alone accepts None.
            payload = self._run_response_to_dict(upload_response)
            file_data = payload.get("file", payload)
            file_id = file_data.get("id")
            if isinstance(file_id, str) and len(file_id) > 0:
                return file_id
            raise ProviderPermanentError("No file ID in upload response", debug_payload={"upload_response": payload})

        except ApiError as e:
            self._handle_api_error(e, "file upload")
            raise  # Should not reach here, but satisfies type checker
        except ProviderError:
            raise
        except Exception as e:
            error_str = str(e).lower()
            if any(kw in error_str for kw in ["timeout", "timed out", "connection", "network", "readtimeout"]):
                raise ProviderTransientError(f"Transient error during file upload: {e}") from e
            raise ProviderPermanentError(f"Unexpected error during file upload: {e}") from e

    def _build_processor_config(self, schema: dict[str, Any], pipeline_config: dict[str, Any]) -> dict[str, Any]:
        """
        Build the processor config by merging schema with pipeline config options.

        :param schema: JSON schema for extraction
        :param pipeline_config: Pipeline configuration options
        :return: Complete processor config
        """
        config: dict[str, Any] = {
            "type": "EXTRACT",
            "schema": schema,
        }

        # Add baseProcessor if specified (e.g., "extraction_performance")
        if "baseProcessor" in pipeline_config:
            config["baseProcessor"] = pipeline_config["baseProcessor"]

        # Add baseVersion if specified (e.g., "4.1.1")
        if "baseVersion" in pipeline_config:
            config["baseVersion"] = pipeline_config["baseVersion"]

        # Add advancedOptions if specified
        if "advancedOptions" in pipeline_config:
            config["advancedOptions"] = pipeline_config["advancedOptions"]

        return config

    def _find_processor_by_name(self, name: str) -> str | None:
        """
        Find an existing processor by name.

        Handles pagination to search through all processors.

        :param name: Name of the processor to find
        :return: Processor ID if found, None otherwise
        """
        try:
            next_page_token: str | None = None

            while True:
                # List processors with pagination
                if next_page_token:
                    list_response = self._client.processor.list(
                        next_page_token=next_page_token, request_options=self._request_options()
                    )
                else:
                    list_response = self._client.processor.list(request_options=self._request_options())

                # Extract processors from response
                processors: list[Any] = []
                if hasattr(list_response, "processors"):
                    processors = list_response.processors or []
                elif hasattr(list_response, "data"):
                    processors = list_response.data or []
                elif isinstance(list_response, list):
                    processors = list_response

                # Search for processor by name
                for processor in processors:
                    proc_name = getattr(processor, "name", None)
                    if proc_name == name:
                        proc_id = getattr(processor, "id", None)
                        if proc_id:
                            return str(proc_id)

                # Check for next page
                next_page_token = getattr(list_response, "next_page_token", None)
                if not next_page_token:
                    break

            return None

        except TimeoutError:
            raise
        except Exception:
            # If listing fails, return None and let creation handle it
            return None

    def _create_processor(self, processor_config: dict[str, Any], config_hash: str) -> str:
        """
        Create an extraction processor with the given config.

        :param processor_config: Full processor configuration including schema
        :param config_hash: Hash of the config for naming
        :return: Processor ID
        :raises ProviderError: For any creation errors
        """
        processor_name = f"{self._processor_name_prefix}{config_hash}"

        try:
            processor_response = self._client.processor.create(
                name=processor_name,
                type="EXTRACT",  # type: ignore[arg-type]
                config=processor_config,  # type: ignore[arg-type]
                request_options=self._request_options(),
            )

            # Extract processor ID from response
            # Response is ProcessorCreateResponse with a 'processor' attribute
            if hasattr(processor_response, "processor"):
                processor = processor_response.processor
                if hasattr(processor, "id"):
                    return str(processor.id)
            elif hasattr(processor_response, "id"):
                return str(processor_response.id)
            elif isinstance(processor_response, dict):
                # Handle dict response
                if "processor" in processor_response:
                    processor_id = processor_response["processor"].get("id")
                else:
                    processor_id = processor_response.get("id") or processor_response.get("processorId")
                if processor_id:
                    return str(processor_id)

            raise ProviderPermanentError(f"No processor ID in creation response: {processor_response}")

        except ApiError as e:
            # Check if processor already exists
            error_body = getattr(e, "body", {})
            error_msg = ""
            if isinstance(error_body, dict):
                error_msg = error_body.get("error", "")
            else:
                error_msg = str(error_body)

            if "already exists" in error_msg.lower():
                # Try to find the existing processor
                existing_id = self._find_processor_by_name(processor_name)
                if existing_id:
                    return existing_id

            self._handle_api_error(e, "processor creation")
            raise  # Should not reach here, but satisfies type checker
        except Exception as e:
            error_str = str(e).lower()
            if any(kw in error_str for kw in ["timeout", "timed out", "connection", "network", "readtimeout"]):
                raise ProviderTransientError(f"Transient error during processor creation: {e}") from e
            raise ProviderPermanentError(f"Unexpected error during processor creation: {e}") from e

    def _get_or_create_processor(self, processor_config: dict[str, Any]) -> str:
        """
        Get existing processor ID or create a new one for the given config.

        Thread-safe: uses locking to prevent concurrent creation of same processor.

        :param processor_config: Full processor configuration including schema
        :return: Processor ID
        """
        config_hash = self._get_config_hash(processor_config)
        processor_name = f"{self._processor_name_prefix}{config_hash}"

        # Fast path: check cache without lock
        if config_hash in self._processor_cache:
            return self._processor_cache[config_hash]

        # Slow path: acquire lock to prevent concurrent creation
        with self._processor_cache_lock:
            # Double-check after acquiring lock
            if config_hash in self._processor_cache:
                return self._processor_cache[config_hash]

            # Check if processor already exists in Extend before creating
            existing_id = self._find_processor_by_name(processor_name)
            if existing_id:
                self._processor_cache[config_hash] = existing_id
                return existing_id

            # Create new processor
            processor_id = self._create_processor(processor_config, config_hash)
            self._processor_cache[config_hash] = processor_id
            return processor_id

    @staticmethod
    def _run_response_to_dict(run_response: Any) -> dict[str, Any]:
        """Convert an SDK processor-run response into a plain dict for storage.

        Both the sync create response and the async get response are
        ProcessorRun*Response models carrying a top-level ``processor_run``,
        so normalize()'s ``processor_run.output.value`` lookup works either way.
        """
        if hasattr(run_response, "model_dump"):
            return cast(dict[str, Any], run_response.model_dump())
        elif hasattr(run_response, "dict"):
            return cast(dict[str, Any], run_response.dict())
        elif isinstance(run_response, dict):
            return run_response
        # Try to extract attributes manually
        result: dict[str, Any] = {}
        for attr in [
            "id",
            "status",
            "output",
            "extracted_data",
            "extractedData",
            "data",
            "result",
            "error",
            "processorId",
            "fileId",
            "processor_run",
            "success",
        ]:
            if hasattr(run_response, attr):
                value = getattr(run_response, attr)
                if not callable(value):
                    result[attr] = value
        return result

    def _record_run_cost(
        self,
        payload: dict[str, Any],
        config: dict[str, Any],
        previous: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._attach_cost_stats(payload, config)
        run = payload.get("processor_run", {})
        cost = payload.get(COST_USD)
        complete = payload.get(RAW_COST_COMPLETE, cost is not None) and run.get("status") in (
            "PROCESSED",
            "FAILED",
            "CANCELLED",
        )
        # A response without billing cannot erase charges from an earlier poll.
        if cost is None and previous is not None:
            cost = previous[KNOWN_COST_USD]
            payload[COST_USD] = cost
        payload[RAW_COST_COMPLETE] = complete
        snapshot = {KNOWN_COST_USD: cost, COMPLETE: complete}
        if cost is not None:
            usage = run.get("usage")
            record_response_cost(
                cost,
                usage if usage is not None else {},
                complete=complete,
                component_id=f"extend/{run['id']}",
            )
        return snapshot

    def _run_processor(
        self,
        processor_id: str,
        file_id: str,
        pipeline_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Run a processor on a file synchronously.

        :param processor_id: ID of the processor to run
        :param file_id: ID of the uploaded file
        :return: Raw response from the processor run
        :raises ProviderError: For any run errors
        """
        try:
            run_response = self._client.processor_run.create(
                processor_id=processor_id,
                file={"fileId": file_id},  # type: ignore[arg-type]
                sync=True,  # Synchronous processing - waits for completion
                request_options=self._request_options(),
            )
            payload = self._run_response_to_dict(run_response)
            self._record_run_cost(payload, self.base_config if pipeline_config is None else pipeline_config)
            emit_provider_event(
                "stage.completed",
                provider="extend",
                stage="processor_run",
                raw_output=payload,
            )
            return payload

        except ApiError as e:
            self._handle_api_error(e, "processor run")
            raise  # Should not reach here, but satisfies type checker
        except Exception as e:
            error_str = str(e).lower()
            if any(kw in error_str for kw in ["timeout", "timed out", "connection", "network", "readtimeout"]):
                raise ProviderTransientError(f"Transient error during processor run: {e}") from e
            raise ProviderPermanentError(f"Unexpected error during processor run: {e}") from e

    @staticmethod
    def _extract_run_id(create_response: Any) -> str | None:
        """Pull the processor-run id out of an async create response."""
        run = getattr(create_response, "processor_run", None)
        run_id = getattr(run, "id", None)
        if run_id:
            return str(run_id)
        if isinstance(create_response, dict):
            run_obj = create_response.get("processor_run") or create_response.get("processorRun") or {}
            if isinstance(run_obj, dict) and run_obj.get("id"):
                return str(run_obj["id"])
        return None

    def _run_processor_async(
        self,
        processor_id: str,
        file_id: str,
        pipeline_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Poll one billed run within the document budget and retain its diagnostics."""
        config = self.base_config if pipeline_config is None else pipeline_config
        budget = execution_budget()
        try:
            create_response = self._client.processor_run.create(
                processor_id=processor_id,
                file={"file_id": file_id},
                sync=False,
                request_options=self._request_options(),
            )
        except ApiError as error:
            self._handle_api_error(error, "processor run create")
            raise
        except Exception as error:
            # An ambiguous POST failure may have created a billed run. Retrying
            # the document would create another one without an id to reconcile.
            raise ProviderPermanentError(f"Processor run creation failed: {error}") from error

        run_id = self._extract_run_id(create_response)
        if not run_id:
            raise ProviderPermanentError(f"No processor run id in async create response: {create_response}")

        emit_provider_event(
            "vendor.job_created",
            provider="extend",
            stage="processor_run",
            job_id=run_id,
        )
        poll_history: list[dict[str, Any]] = []
        execution: dict[str, Any] = {
            "create_response": self._run_response_to_dict(create_response),
            "poll_history": poll_history,
        }
        execution[COST_ACCOUNTING] = self._record_run_cost(execution["create_response"], config)
        consecutive_poll_errors = 0
        try:
            while True:
                budget.wait(self._poll_interval)
                try:
                    get_response = self._client.processor_run.get(id=run_id, request_options=self._request_options())
                    consecutive_poll_errors = 0
                except TimeoutError:
                    raise
                except Exception as error:
                    budget.remaining()
                    retryable = (
                        error.status_code in (429, 500, 502, 503, 504)
                        if isinstance(error, ApiError)
                        else any(
                            word in str(error).lower() for word in ("timeout", "timed out", "connection", "network")
                        )
                    )
                    consecutive_poll_errors += 1
                    if not retryable or consecutive_poll_errors > self._async_max_poll_errors:
                        raise ProviderPermanentError(
                            f"Cannot poll Extend processor run {run_id}: {error}",
                            job_id=run_id,
                            debug_payload={
                                "_extend_execution": execution,
                                COST_ACCOUNTING: execution.get(
                                    COST_ACCOUNTING, {KNOWN_COST_USD: None, COMPLETE: False}
                                ),
                            },
                        ) from error
                    budget.wait(self._poll_interval * 2)
                    continue

                payload = self._run_response_to_dict(get_response)
                execution["last_response"] = dict(payload)
                execution[COST_ACCOUNTING] = self._record_run_cost(payload, config, execution[COST_ACCOUNTING])
                # Record returned terminal data even when the scoring deadline has passed.
                if getattr(getattr(get_response, "processor_run", None), "status", None) == "PROCESSED":
                    emit_provider_event(
                        "stage.completed",
                        provider="extend",
                        stage="processor_run",
                        job_id=run_id,
                        raw_output=self._run_response_to_dict(get_response),
                    )
                # A response arriving after cancellation must not become a late success.
                budget.remaining()
                run = getattr(get_response, "processor_run", None)
                status = str(getattr(run, "status", "") or "")
                poll_history.append({"at": datetime.now(UTC).isoformat(), "status": status})
                if status in ("PROCESSED", "FAILED", "CANCELLED"):
                    terminal_payload = payload
                    terminal_payload[COST_ACCOUNTING] = execution[COST_ACCOUNTING]
                    terminal_payload["_extend_execution"] = execution
                    if status == "PROCESSED":
                        return terminal_payload
                    reason = getattr(run, "failure_reason", None)
                    message = getattr(run, "failure_message", None)
                    detail = " ".join(part for part in (reason, message) if part).strip()
                    raise ProviderPermanentError(
                        f"Extend processor run {run_id} ended with status {status}" + (f": {detail}" if detail else ""),
                        job_id=run_id,
                        debug_payload=terminal_payload,
                    )
        except TimeoutError as error:
            # Cleanup gets one polling interval beyond the exhausted document
            # budget, without SDK retries; retain failures for remote recovery.
            emit_provider_event("vendor.cancellation_requested", provider="extend", job_id=run_id)
            try:
                response = self._client.processor_run.cancel(
                    id=run_id,
                    request_options=cast(
                        RequestOptions,
                        {"timeout_in_seconds": DEFAULT_POLL_INTERVAL_S, "max_retries": 0},
                    ),
                )
                execution["cancel_response"] = self._run_response_to_dict(response)
                if execution["cancel_response"].get("processor_run", {}).get("usage") is not None:
                    execution[COST_ACCOUNTING] = self._record_run_cost(
                        execution["cancel_response"], config, execution[COST_ACCOUNTING]
                    )
            except Exception as cancel_error:
                execution["cancel_error"] = str(cancel_error)
                emit_provider_event(
                    "vendor.cancellation_failed",
                    provider="extend",
                    job_id=run_id,
                    error=str(cancel_error),
                )
            else:
                emit_provider_event(
                    "vendor.cancellation_completed",
                    provider="extend",
                    job_id=run_id,
                    response=execution["cancel_response"],
                )
            raise ProviderPermanentError(
                f"Extend processor run {run_id} cancelled or exceeded its deadline",
                job_id=run_id,
                debug_payload={
                    "_extend_execution": execution,
                    COST_ACCOUNTING: execution.get(COST_ACCOUNTING, {KNOWN_COST_USD: None, COMPLETE: False}),
                },
            ) from error

    def _extract_document(
        self,
        file_path: str,
        schema: dict[str, Any],
        pipeline_config: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Extract data from a document using Extend AI.

        :param file_path: Path to the document file
        :param schema: JSON schema for extraction
        :param pipeline_config: Pipeline configuration options
        :return: Raw API response with extracted data
        :raises ProviderError: For any extraction errors
        """
        # Step 0: Adapt schema for Extend AI compatibility
        adapted_schema, primitive_array_paths, renamed_props = _adapt_schema_for_extend(schema)

        # Step 1: Upload file
        file_id = self._upload_file(file_path)

        # Step 2: Build processor config with adapted schema and pipeline options
        processor_config = self._build_processor_config(adapted_schema, pipeline_config)

        # Step 3: Get or create processor for this config
        processor_id = self._get_or_create_processor(processor_config)

        # Keep the adapted request on both success and failure artifacts.
        metadata = {
            "file_id": file_id,
            "processor_id": processor_id,
            "requested_processor_config": processor_config,
            "sdk_version": version("extend-ai"),
            "primitive_array_paths": primitive_array_paths,
            "renamed_props": renamed_props,
        }
        try:
            if self._async_run:
                result = self._run_processor_async(processor_id, file_id, pipeline_config)
            else:
                result = self._run_processor(processor_id, file_id, pipeline_config)
        except ProviderError as error:
            if error.debug_payload is None:
                error.debug_payload = {}
            error.debug_payload[EXTEND_METADATA_KEY] = metadata
            raise
        result[EXTEND_METADATA_KEY] = metadata
        return result

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        """
        Run inference and return raw results.

        :param pipeline: Pipeline specification
        :param request: Inference request (must include schema_override for EXTRACT)
        :return: Raw inference result
        :raises ProviderError: For any provider-related failures
        """
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"ExtendProvider only supports EXTRACT product type, got {request.product_type}"
            )

        # Schema is required for extraction
        if not request.schema_override:
            raise ProviderPermanentError(
                "schema_override is required for EXTRACT product type. "
                "Provide a JSON schema in InferenceRequest.schema_override"
            )

        started_at = datetime.now()

        # Check if file exists
        file_path = Path(request.source_file_path)
        if not file_path.exists():
            raise ProviderPermanentError(f"File not found: {file_path}")

        budget = execution_budget()
        with self._active_budgets_lock:
            self._active_budgets[request.example_id] = budget
        try:
            with budget.activate():
                # Run extraction with pipeline config options
                raw_output = self._extract_document(
                    file_path=str(file_path),
                    schema=request.schema_override,
                    pipeline_config=pipeline.config,
                )

                budget.remaining()
                completed_at = datetime.now()
                latency_ms = int((completed_at - started_at).total_seconds() * 1000)

                self._attach_cost_stats(raw_output, pipeline.config)

                return RawInferenceResult(
                    request=request,
                    pipeline=pipeline,
                    pipeline_name=pipeline.pipeline_name,
                    product_type=request.product_type,
                    raw_output=raw_output,
                    started_at=started_at,
                    completed_at=completed_at,
                    latency_in_ms=latency_ms,
                )

        except ProviderError:
            # Preserve transient/rate-limit classification so the harness
            # retries — wrapping these as permanent disabled all retry and
            # turned vendor 429s into hard per-doc failures.
            raise
        except Exception as e:
            raise ProviderPermanentError(f"Unexpected error during inference: {e}") from e
        finally:
            with self._active_budgets_lock:
                if self._active_budgets.get(request.example_id) is budget:
                    self._active_budgets.pop(request.example_id)

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        """
        Normalize raw inference result to produce ExtractOutput.

        :param raw_result: Raw inference result from run_inference()
        :return: Inference result with both raw and normalized outputs
        :raises ProviderError: For any normalization failures
        """
        if raw_result.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"ExtendProvider only supports EXTRACT product type, got {raw_result.product_type}"
            )

        # Backfill cost stats for raw results recorded before cost tracking
        # existed (renormalize path); no-op when run_inference already set them.
        self._attach_cost_stats(raw_result.raw_output, raw_result.pipeline.config)

        # Extract the structured data from processor_run.output.value; every
        # level can be null (not just absent) on failed or partial runs.
        processor_run = raw_result.raw_output.get("processor_run") or {}
        extracted_data = (processor_run.get("output") or {}).get("value") or {}

        # Adapt the result back to match the original schema
        # (unwrap primitive arrays that were wrapped for Extend AI)
        extend_metadata = raw_result.raw_output.get(EXTEND_METADATA_KEY) or {}
        primitive_array_paths = extend_metadata.get("primitive_array_paths") or {}
        renamed_props = extend_metadata.get("renamed_props") or {}
        if primitive_array_paths or renamed_props:
            extracted_data = _adapt_result_from_extend(extracted_data, primitive_array_paths, renamed_props)

        advanced_options = raw_result.pipeline.config.get("advancedOptions") or {}
        run_config = processor_run.get("config") or {}
        run_advanced_options = run_config.get("advancedOptions") or {}
        base_processor = raw_result.pipeline.config.get("baseProcessor") or run_config.get("baseProcessor")
        # Operator manages review natively and returns reviewAgentScore without
        # requiring advancedOptions.reviewAgent.enabled in the request config.
        review_agent_enabled = (
            (advanced_options.get("reviewAgent") or {}).get("enabled") is True
            or (run_advanced_options.get("reviewAgent") or {}).get("enabled") is True
            or base_processor == "extraction_operator"
        )
        field_citations = extract_extend_field_citations(raw_result.raw_output, review_agent=review_agent_enabled)
        if primitive_array_paths or renamed_props:
            for citation in field_citations:
                citation.field_path = _restore_adapted_citation_path(
                    citation.field_path, primitive_array_paths, renamed_props
                )

        output = ExtractOutput(
            task_type="extract",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            extracted_data=extracted_data,
            field_citations=field_citations,
        )

        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw_result.raw_output,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )
