"""Validate Codex external review results: schema, IDs, evidence refs, data version, completeness."""
from __future__ import annotations

from typing import Any

CODEX_RESULT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["task_id", "event_id", "summary", "observations", "assessments",
                 "counter_evidence", "evidence_limitations", "data_version"],
    "properties": {
        "task_id": {"type": "string", "minLength": 1},
        "event_id": {"type": "string", "minLength": 1},
        "summary": {"type": "string", "minLength": 1},
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "evidence_refs"],
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "timestamps_sec": {"type": "array", "items": {"type": "number"}},
                },
            },
        },
        "assessments": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "explanation", "status", "evidence_refs"],
                "properties": {
                    "label": {"type": "string", "minLength": 1},
                    "explanation": {"type": "string"},
                    "status": {"type": "string",
                               "enum": ["confirmed", "probable", "uncertain", "artifact", "rejected"]},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "alternative_explanations": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "counter_evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "evidence_refs", "alternative_explanation"],
                "properties": {
                    "description": {"type": "string", "minLength": 1},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "alternative_explanation": {"type": "string"},
                },
            },
        },
        "evidence_limitations": {"type": "array", "items": {"type": "string"}},
        "data_version": {
            "type": "object",
            "required": ["schema_version"],
            "properties": {"schema_version": {"type": "string", "minLength": 1}},
        },
    },
}


def _manual_schema_errors(obj: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["result must be a JSON object"]
    required = ["task_id", "event_id", "summary", "observations", "assessments",
                "counter_evidence", "evidence_limitations", "data_version"]
    for k in required:
        if k not in obj:
            errs.append(f"missing required field: {k}")
    if errs:
        return errs
    if not isinstance(obj["task_id"], str) or not obj["task_id"].strip():
        errs.append("task_id must be non-empty string")
    if not isinstance(obj["event_id"], str) or not obj["event_id"].strip():
        errs.append("event_id must be non-empty string")
    if not isinstance(obj["summary"], str) or not obj["summary"].strip():
        errs.append("summary must be non-empty string")
    for key in ("observations", "assessments", "counter_evidence", "evidence_limitations"):
        if not isinstance(obj[key], list):
            errs.append(f"{key} must be an array")
    if isinstance(obj["observations"], list):
        for i, o in enumerate(obj["observations"]):
            if not isinstance(o, dict) or not isinstance(o.get("text"), str) or not o["text"].strip():
                errs.append(f"observations[{i}].text required")
            elif not isinstance(o.get("evidence_refs", []), list):
                errs.append(f"observations[{i}].evidence_refs must be array")
    if isinstance(obj["assessments"], list):
        if not obj["assessments"]:
            errs.append("assessments must have at least one item")
        for i, a in enumerate(obj["assessments"]):
            if not isinstance(a, dict):
                errs.append(f"assessments[{i}] must be object")
                continue
            for req in ("label", "explanation", "status", "evidence_refs"):
                if req not in a:
                    errs.append(f"assessments[{i}].{req} required")
            if a.get("status") not in ("confirmed", "probable", "uncertain", "artifact", "rejected"):
                errs.append(f"assessments[{i}].status invalid")
    if isinstance(obj["counter_evidence"], list):
        for i, c in enumerate(obj["counter_evidence"]):
            if not isinstance(c, dict) or not c.get("description"):
                errs.append(f"counter_evidence[{i}].description required")
    if not isinstance(obj.get("data_version"), dict) or not obj["data_version"].get("schema_version"):
        errs.append("data_version.schema_version required")
    return errs


def _all_result_refs(obj: dict[str, Any]) -> list[str]:
    refs = []
    for key in ("observations", "assessments", "counter_evidence"):
        for item in obj.get(key) or []:
            if isinstance(item, dict):
                refs.extend(str(x) for x in (item.get("evidence_refs") or []))
    return refs


def validate_codex_result(result: Any, task: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    # Schema validation with jsonschema when available, always supplement manual structural checks.
    try:
        import jsonschema
        validator = jsonschema.Draft202012Validator(CODEX_RESULT_SCHEMA)
        for e in sorted(validator.iter_errors(result), key=lambda x: list(x.path)):
            errors.append(f"schema:{'/'.join(str(x) for x in e.path) or '<root>'}: {e.message}")
    except ImportError:
        errors.extend(_manual_schema_errors(result))
    if not isinstance(result, dict):
        return errors or ["result must be JSON object"]
    if not errors:
        errors.extend(_manual_schema_errors(result))
    if errors:
        return sorted(set(errors))
    if result["task_id"] != task.get("task_id"):
        errors.append(f"task_id mismatch: {result['task_id']} != {task.get('task_id')}")
    if result["event_id"] != task.get("event_id"):
        errors.append(f"event_id mismatch: {result['event_id']} != {task.get('event_id')}")
    allowed = set(task.get("allowed_evidence_refs") or [])
    refs = _all_result_refs(result)
    bad = sorted({r for r in refs if allowed and r not in allowed})
    if bad:
        errors.append(f"unknown evidence_refs: {bad}")
    rv = result.get("data_version", {})
    tv = (task.get("data_version") or {})
    if tv.get("features") and rv.get("features") != tv["features"]:
        errors.append("feature version mismatch")
    if rv.get("schema_version") and tv.get("schema_version"):
        if str(rv["schema_version"]).split(".")[0] != str(tv["schema_version"]).split(".")[0]:
            errors.append(f"incompatible schema major version: {rv['schema_version']} vs {tv['schema_version']}")
    if not str(result.get("summary", "")).strip():
        errors.append("summary empty")
    if not result.get("observations") and not result.get("counter_evidence"):
        errors.append("result lacks substantive observations/counter_evidence")
    return errors
