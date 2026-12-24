from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any


def path_tokens(path: str) -> list[str | int]:
    tokens: list[str | int] = []
    for part in path.split("."):
        if not part:
            continue
        match = re.match(r"^([^\[]+)", part)
        if match:
            tokens.append(match.group(1))
        for index in re.findall(r"\[(\d+)\]", part):
            tokens.append(int(index))
    return tokens


def iter_field_values(
    value: Any,
    prefix: str = "",
    *,
    include_containers: bool = False,
) -> Iterator[tuple[str, Any]]:
    if len(prefix) > 0 and (include_containers or not isinstance(value, (dict, list))):
        yield prefix, value
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and len(key) > 0:
                child_path = f"{prefix}.{key}" if len(prefix) > 0 else key
                yield from iter_field_values(child, child_path, include_containers=include_containers)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_field_values(child, f"{prefix}[{index}]", include_containers=include_containers)


def resolve_schema_ref(root: Any, node: Any) -> Any:
    seen: set[str] = set()
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return node
        seen.add(ref)
        cursor = root
        for raw_part in ref[2:].split("/"):
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cursor, dict) or part not in cursor:
                return node
            cursor = cursor[part]
        node = cursor
    return node


def schema_path_exists(schema: object, path: str) -> bool:
    """Check whether any branch declares the entire path, without validating the instance."""
    tokens = path_tokens(path)
    pending = [(schema, 0)]
    seen: set[tuple[int, int]] = set()
    while len(pending) > 0:
        raw_node, offset = pending.pop()
        node = resolve_schema_ref(schema, raw_node)
        if node is None:
            continue
        if offset == len(tokens):
            return True
        if not isinstance(node, dict):
            continue

        # A recursive reference may revisit a node after consuming a path token.
        state = (id(node), offset)
        if state in seen:
            continue
        seen.add(state)
        for keyword in ("anyOf", "oneOf"):
            variants = node.get(keyword)
            if isinstance(variants, list):
                pending.extend((variant, offset) for variant in variants)

        token = tokens[offset]
        if isinstance(token, int):
            pending.append((node.get("items"), offset + 1))
        elif node.get("type") == "array" or ("items" in node and "properties" not in node):
            # An unindexed path can name a field on the array's items.
            pending.append((node.get("items"), offset))
        else:
            properties = node.get("properties")
            if isinstance(properties, dict) and token in properties:
                pending.append((properties[token], offset + 1))
    return False


def path_without_indices(path: str) -> str:
    return re.sub(r"\[\d+\]", "[]", path)
