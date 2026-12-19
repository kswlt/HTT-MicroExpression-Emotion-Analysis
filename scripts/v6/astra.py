"""GPT-6.3 Astra reasoning adapter: fixed prompt/schema, standard and Batch API, audit output."""
from __future__ import annotations

import base64
import json
import mimetypes
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import env_first, read_json, write_json

SYSTEM_PROMPT = """你是一个本地视频面部动作复核流水线的研判助手。你的任务是根据单个事件窗的结构化证据与 OAO（Onset/Apex/Offset）人脸特写图，判断该事件是否值得人工复核，并给出严格受证据约束的 JSON 结论。

固定规则：
1. 只依据输入事件 JSON、OAO 特写图（如附带 clip 视频则仅作动作连续性参考），不要臆测画面外信息、人物身份、私人关系、真实情绪、说谎或心理状态。
2. 证据中的 delta_* 与 vel_* 是相对同镜头平静帧中位数的动作系数变化及一阶差分速度，不是 FACS 强度或情绪概率；HSEmotion 七分类只作宏表情外观基调参考。
3. 重点检查宏-微反差：宏表情偏 Neutral/Happiness 时是否出现眉部下压、压唇、眼周收紧等瞬时尖峰；同时考虑说话状态下下半脸动作可能是口型噪声。
4. 如果尖峰可由单帧噪声、说话口型、宏表情持续、切镜、遮挡或质量门控不足解释，应设置 is_false_positive=true。
5. 必须严格输出固定 Schema 的 JSON，不要输出 Markdown 代码块或额外文字。
6. 结论是辅助人工复核的候选，不是心理或事实断言；需在 evidence_limitations 中写明不确定性。"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "event_id": {"type": "string"},
        "is_false_positive": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "trigger_interpretation": {"type": "string"},
        "macro_micro_consistency": {"type": "string", "enum": ["consistent", "contrast", "uncertain"]},
        "mismatch_assessment": {"type": "string"},
        "alternative_explanations": {"type": "array", "items": {"type": "string"}},
        "conclusion": {"type": "string"},
        "evidence_limitations": {"type": "array", "items": {"type": "string"}},
        "review_notes": {"type": "string"},
    },
    "required": [
        "event_id", "is_false_positive", "confidence", "trigger_interpretation",
        "macro_micro_consistency", "mismatch_assessment", "alternative_explanations",
        "conclusion", "evidence_limitations", "review_notes",
    ],
    "additionalProperties": False,
}

REQUIRED_FIELDS = RESPONSE_SCHEMA["required"]


def validate_astra_result(obj: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["result must be a JSON object"]
    for key in REQUIRED_FIELDS:
        if key not in obj:
            errors.append(f"missing field: {key}")
    if errors:
        return errors
    if not isinstance(obj["event_id"], str):
        errors.append("event_id must be string")
    if not isinstance(obj["is_false_positive"], bool):
        errors.append("is_false_positive must be boolean")
    if not isinstance(obj["confidence"], (int, float)) or not (0 <= float(obj["confidence"]) <= 1):
        errors.append("confidence must be number in [0,1]")
    for key in ("trigger_interpretation", "mismatch_assessment", "conclusion", "review_notes"):
        if not isinstance(obj[key], str):
            errors.append(f"{key} must be string")
    if obj["macro_micro_consistency"] not in ("consistent", "contrast", "uncertain"):
        errors.append("macro_micro_consistency must be consistent|contrast|uncertain")
    for key in ("alternative_explanations", "evidence_limitations"):
        if not isinstance(obj[key], list) or not all(isinstance(x, str) for x in obj[key]):
            errors.append(f"{key} must be array[string]")
    return errors


def _data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _event_public_dict(event: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in event.items() if not str(k).startswith("_") and k not in ("source_video",)}
    # Keep the prompt compact while retaining every review-relevant field.
    out.pop("files", None)
    return out


def estimate_input_tokens(event: dict[str, Any], cfg: dict[str, Any], clip_attached: bool = False) -> dict[str, int]:
    astra = cfg.get("astra", {})
    event_json = json.dumps(_event_public_dict(event), ensure_ascii=False, separators=(",", ":"))
    system_tokens = int(len(SYSTEM_PROMPT) * 1.1) + 120
    event_tokens = int(len(event_json) * 0.8) + 200
    image_tokens = 1000 if astra.get("image_detail", "low") == "low" else 4000
    schema_tokens = 500
    video_tokens = 0
    if clip_attached:
        # Conservative guard for a 5-10s clip; the default config keeps clip attachments off.
        video_tokens = 12000
    total = system_tokens + event_tokens + image_tokens + schema_tokens + video_tokens
    return {"system": system_tokens, "event_json": event_tokens, "oao_image": image_tokens,
            "schema": schema_tokens, "clip_video": video_tokens, "estimated_total": total,
            "budget": int(astra.get("max_input_tokens", 24000))}


def build_messages(event: dict[str, Any], event_path: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    astra = cfg.get("astra", {})
    files = event.get("files", {})
    out_dir = event_path.parent.parent
    strip_rel = files.get("oao_strip")
    clip_rel = files.get("clip")
    strip_path = (out_dir / strip_rel) if strip_rel else (event_path.parent / f"oao_strip_{event.get('index', 0):03d}.jpg")
    clip_path = (out_dir / clip_rel) if clip_rel else None
    attach_clip = bool(astra.get("attach_video_clip", False))
    if not strip_path.is_file():
        raise FileNotFoundError(f"OAO strip missing: {strip_path}")
    event_text = json.dumps(_event_public_dict(event), ensure_ascii=False, indent=1)
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "请研判以下单个事件窗证据，并返回固定 Schema 的 JSON：\n" + event_text},
        {"type": "image_url", "image_url": {"url": _data_uri(strip_path),
                                             "detail": astra.get("image_detail", "low")}},
    ]
    if attach_clip and clip_path and clip_path.is_file():
        content.append({"type": "video_url", "video_url": {"url": _data_uri(clip_path)}})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    video_read_call = {
        "count": 1,
        "type": "oao_strip+clip_video" if (attach_clip and clip_path and clip_path.is_file()) else "oao_strip_image",
        "oao_strip": str(strip_path),
        "clip": str(clip_path) if (attach_clip and clip_path and clip_path.is_file()) else None,
        "clip_attached": bool(attach_clip and clip_path and clip_path.is_file()),
    }
    return messages, video_read_call


def _response_format(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": "astra_event_review", "strict": True, "schema": RESPONSE_SCHEMA},
    }


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        d = usage.model_dump()
    elif isinstance(usage, dict):
        d = dict(usage)
    else:
        d = {k: getattr(usage, k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
             if hasattr(usage, k)}
    prompt_details = d.get("prompt_tokens_details") or {}
    if hasattr(prompt_details, "model_dump"):
        prompt_details = prompt_details.model_dump()
    cached = None
    if isinstance(prompt_details, dict):
        cached = prompt_details.get("cached_tokens")
    return {
        "prompt_tokens": d.get("prompt_tokens"),
        "completion_tokens": d.get("completion_tokens"),
        "total_tokens": d.get("total_tokens"),
        "cached_tokens": cached,
        "raw": d,
    }


def _resolve_api(cfg: dict[str, Any]) -> tuple[str | None, str | None]:
    astra = cfg.get("astra", {})
    key_names = [astra.get("api_key_env", "ASTRA_API_KEY"), astra.get("fallback_api_key_env", "OPENAI_API_KEY")]
    base_names = [astra.get("api_base_env", "ASTRA_API_BASE"), astra.get("fallback_api_base_env", "OPENAI_BASE_URL")]
    return env_first(*[x for x in key_names if x]), env_first(*[x for x in base_names if x])


def _client(cfg: dict[str, Any]):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required for real Astra API calls (pip install openai)") from exc
    key, base = _resolve_api(cfg)
    if not key:
        raise RuntimeError(
            "Astra API key not found. Set ASTRA_API_KEY or OPENAI_API_KEY, or use --dry-run for offline validation."
        )
    kwargs: dict[str, Any] = {"api_key": key, "timeout": float(cfg.get("astra", {}).get("timeout_sec", 120))}
    if base:
        kwargs["base_url"] = base
    return OpenAI(**kwargs)


def _chat_create(client: Any, body: dict[str, Any]):
    try:
        return client.chat.completions.create(**body)
    except TypeError:
        if "max_completion_tokens" in body:
            b = dict(body)
            b["max_tokens"] = b.pop("max_completion_tokens")
            return client.chat.completions.create(**b)
        raise


def _extract_chat_content(resp: Any) -> str:
    try:
        content = resp.choices[0].message.content
    except Exception:
        return ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(item["text"])
            elif hasattr(item, "text"):
                parts.append(item.text)
        return "".join(parts)
    return content or ""


def _parse_json_content(content: str) -> tuple[Any, list[str]]:
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        obj = json.loads(text)
    except Exception as exc:
        return None, [f"invalid JSON: {exc}"]
    return obj, validate_astra_result(obj)


def _result_filename(event_path: Path) -> str:
    stem = event_path.stem
    if stem.startswith("event_"):
        return "result_" + stem[len("event_"):] + ".json"
    return f"result_{stem}.json"


def _audit_base(cfg: dict[str, Any], event: dict[str, Any], event_path: Path,
                body: dict[str, Any], video_read_call: dict[str, Any]) -> dict[str, Any]:
    est = estimate_input_tokens(event, cfg, clip_attached=bool(video_read_call.get("clip_attached")))
    return {
        "model": body.get("model"),
        "mode": None,
        "token_budget": est,
        "video_read_call": video_read_call,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _dry_run_result(event: dict[str, Any], event_path: Path, cfg: dict[str, Any],
                    video_read_call: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    result = {
        "event_id": event["event_id"],
        "is_false_positive": False,
        "confidence": 0.0,
        "trigger_interpretation": "dry_run: no API call was made",
        "macro_micro_consistency": "contrast" if event.get("mismatch_flag") else "uncertain",
        "mismatch_assessment": "dry_run placeholder",
        "alternative_explanations": ["dry_run"],
        "conclusion": "offline dry-run placeholder; replace with real Astra reasoning",
        "evidence_limitations": ["dry_run placeholder, not model output"],
        "review_notes": "generated by --dry-run",
    }
    audit = _audit_base(cfg, event, event_path, body, video_read_call)
    audit.update({"mode": "dry_run", "request_id": None, "batch_id": None, "latency_ms": 0})
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": None, "raw": {}}
    return {
        "event_id": event["event_id"],
        "status": "dry_run",
        "model": cfg.get("astra", {}).get("model", "gpt-6.3-astra"),
        "result": result,
        "validation_errors": [],
        "usage": usage,
        "video_read_call": video_read_call,
        "audit": audit,
    }


def _result_from_chat_response(event: dict[str, Any], event_path: Path, cfg: dict[str, Any],
                               request_body: dict[str, Any], video_read_call: dict[str, Any],
                               resp: Any, mode: str, batch_id: str | None,
                               latency_ms: float) -> dict[str, Any]:
    content = _extract_chat_content(resp)
    obj, errors = _parse_json_content(content)
    usage = _usage_dict(getattr(resp, "usage", None))
    req_id = getattr(resp, "id", None)
    audit = _audit_base(cfg, event, event_path, request_body, video_read_call)
    audit.update({
        "mode": mode,
        "request_id": req_id,
        "batch_id": batch_id,
        "latency_ms": round(latency_ms, 1),
        "response_model": getattr(resp, "model", None),
        "finish_reason": (resp.choices[0].finish_reason if getattr(resp, "choices", None) else None),
    })
    return {
        "event_id": event["event_id"],
        "status": "ok" if not errors else "invalid_result",
        "model": request_body.get("model"),
        "result": obj,
        "validation_errors": errors,
        "raw_content": content,
        "usage": usage,
        "video_read_call": video_read_call,
        "audit": audit,
    }


def _write_error_result(path: Path, event: dict[str, Any], cfg: dict[str, Any],
                        message: str, mode: str, video_read_call: dict[str, Any] | None = None,
                        extra: dict[str, Any] | None = None) -> dict[str, Any]:
    obj = {
        "event_id": event["event_id"],
        "status": "error",
        "model": cfg.get("astra", {}).get("model", "gpt-6.3-astra"),
        "result": None,
        "validation_errors": [message],
        "usage": {},
        "video_read_call": video_read_call or {},
        "audit": {"mode": mode, "created_at": datetime.now(timezone.utc).isoformat(), **(extra or {})},
    }
    write_json(path, obj)
    return obj


def _event_paths(out: Path) -> list[Path]:
    return sorted((out / "events").glob("event_*.json"))


def _prepare_one(cfg: dict[str, Any], event_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any], Path]:
    event = read_json(event_path)
    messages, video_read_call = build_messages(event, event_path, cfg)
    astra = cfg.get("astra", {})
    body: dict[str, Any] = {
        "model": astra.get("model", "gpt-6.3-astra"),
        "messages": messages,
        "response_format": _response_format(cfg),
        "temperature": float(astra.get("temperature", 0.0)),
        "max_completion_tokens": int(astra.get("max_output_tokens", 1600)),
    }
    est = estimate_input_tokens(event, cfg, clip_attached=bool(video_read_call.get("clip_attached")))
    if est["estimated_total"] > est["budget"]:
        raise ValueError(f"event {event.get('event_id')} estimated input tokens {est['estimated_total']} exceeds budget {est['budget']}")
    out = event_path.parent.parent  # outputs/<video>/events/event_*.json -> outputs/<video>/
    out_path = out / "astra_results" / _result_filename(event_path)
    return event, messages, video_read_call, body, out_path


def run_standard(out: Path, cfg: dict[str, Any], *, dry_run: bool = False,
                 force: bool = False, skip_existing: bool = False) -> list[dict[str, Any]]:
    res_dir = out / "astra_results"
    res_dir.mkdir(parents=True, exist_ok=True)
    event_paths = _event_paths(out)
    if not event_paths:
        print("[stage3] no event_*.json found; nothing to reason", flush=True)
        return []
    client = None if dry_run else _client(cfg)
    results = []
    for event_path in event_paths:
        try:
            event, _messages, video_read_call, body, out_path = _prepare_one(cfg, event_path)
        except Exception as exc:
            event = read_json(event_path)
            out_path = res_dir / _result_filename(event_path)
            results.append(_write_error_result(out_path, event, cfg, str(exc), "standard"))
            continue
        if out_path.exists() and (skip_existing or not force):
            if skip_existing:
                continue
        if dry_run:
            res = _dry_run_result(event, event_path, cfg, video_read_call, body)
            write_json(out_path, res)
            results.append(res)
            continue
        t0 = time.time()
        try:
            resp = _chat_create(client, body)
            res = _result_from_chat_response(event, event_path, cfg, body, video_read_call,
                                             resp, "standard", None, (time.time() - t0) * 1000.0)
        except Exception as exc:
            res = _write_error_result(out_path, event, cfg, f"API error: {exc}", "standard", video_read_call)
            results.append(res)
            continue
        write_json(out_path, res)
        results.append(res)
        print(f"[stage3] standard {event['event_id']} -> {res['status']}", flush=True)
    return results


def run_batch(out: Path, cfg: dict[str, Any], *, dry_run: bool = False, force: bool = False,
              skip_existing: bool = False, wait: bool = True) -> list[dict[str, Any]]:
    res_dir = out / "astra_results"
    res_dir.mkdir(parents=True, exist_ok=True)
    event_paths = _event_paths(out)
    if not event_paths:
        print("[stage3] no event_*.json found; nothing to reason", flush=True)
        return []
    prepared = []
    errors = []
    for event_path in event_paths:
        out_path = res_dir / _result_filename(event_path)
        if out_path.exists() and (skip_existing or not force):
            if skip_existing:
                continue
        try:
            prepared.append((event_path, _prepare_one(cfg, event_path)))
        except Exception as exc:
            event = read_json(event_path)
            out_path = res_dir / _result_filename(event_path)
            res = _write_error_result(out_path, event, cfg, str(exc), "batch")
            errors.append(res)
    if not prepared:
        return errors

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    manifest_path = res_dir / f"requests_batch_{timestamp}.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for event_path, (event, _messages, _vrc, body, _out_path) in prepared:
            line = {"custom_id": _result_filename(event_path)[:-5], "method": "POST",
                    "url": "/v1/chat/completions", "body": body}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"[stage3] wrote batch request manifest: {manifest_path} ({len(prepared)} requests)", flush=True)

    if dry_run:
        results = []
        for event_path, (event, _messages, video_read_call, body, out_path) in prepared:
            res = _dry_run_result(event, event_path, cfg, video_read_call, body)
            res["audit"]["mode"] = "batch_dry_run"
            write_json(out_path, res)
            results.append(res)
        return errors + results

    client = _client(cfg)
    astra = cfg.get("astra", {})
    try:
        with manifest_path.open("rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window=astra.get("batch_completion_window", "24h"),
            metadata={"pipeline": "stage3_astra_reason", "video": out.name},
        )
    except Exception as exc:
        return errors + [
            _write_error_result(prepared[0][1][4], prepared[0][1][0], cfg, f"batch submit error: {exc}", "batch")
        ]
    batch_id = batch.id
    batch_record = {
        "batch_id": batch_id,
        "input_file_id": uploaded.id,
        "endpoint": "/v1/chat/completions",
        "completion_window": astra.get("batch_completion_window", "24h"),
        "manifest": manifest_path.name,
        "events": [p[0].stem for p in prepared],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": getattr(batch, "status", "submitted"),
        "video_read_call": {"calls": len(prepared), "type": "batch_chat_completions"},
    }
    batch_path = res_dir / f"batch_{batch_id}.json"
    write_json(batch_path, batch_record)
    if not wait:
        print(f"[stage3] batch submitted: {batch_id} (not waiting)", flush=True)
        return errors

    timeout = float(astra.get("batch_timeout_sec", 7200))
    interval = float(astra.get("batch_poll_interval_sec", 10))
    t0 = time.time()
    status = getattr(batch, "status", "submitted")
    while status not in ("completed", "failed", "expired", "cancelled"):
        if time.time() - t0 > timeout:
            batch_record["status"] = "timeout"
            write_json(batch_path, batch_record)
            return errors + [_write_error_result(prepared[0][1][4], prepared[0][1][0], cfg,
                                                 f"batch timeout: {batch_id}", "batch")]
        time.sleep(max(0.1, interval))
        batch = client.batches.retrieve(batch_id)
        status = getattr(batch, "status", status)
        batch_record["status"] = status
        write_json(batch_path, batch_record)
    print(f"[stage3] batch {batch_id} finished: {status}", flush=True)
    if status != "completed":
        return errors + [_write_error_result(prepared[0][1][4], prepared[0][1][0], cfg,
                                             f"batch ended with status={status}", "batch")]
    by_custom = {_result_filename(p[0])[:-5]: p for p in prepared}
    results: list[dict[str, Any]] = []
    output_file_id = getattr(batch, "output_file_id", None)
    if not output_file_id:
        return errors
    raw = client.files.content(output_file_id)
    content = raw.read() if hasattr(raw, "read") else getattr(raw, "content", b"")
    if isinstance(content, str):
        lines = content.splitlines()
    else:
        lines = content.decode("utf-8", errors="replace").splitlines()
    seen = set()
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line)
        custom_id = item.get("custom_id")
        if custom_id not in by_custom:
            continue
        event_path, (event, _messages, video_read_call, body, out_path) = by_custom[custom_id]
        if item.get("error"):
            results.append(_write_error_result(out_path, event, cfg, json.dumps(item["error"], ensure_ascii=False),
                                               "batch", video_read_call, {"batch_id": batch_id}))
            seen.add(custom_id)
            continue
        resp_body = item.get("response", {})
        if resp_body.get("status_code") not in (200, None):
            results.append(_write_error_result(out_path, event, cfg, f"batch status_code={resp_body.get('status_code')}",
                                               "batch", video_read_call, {"batch_id": batch_id}))
            seen.add(custom_id)
            continue
        payload = resp_body.get("body", {})
        # Convert the wire dict into an attribute-like object for shared extraction.
        class _Resp:
            pass
        r = _Resp()
        r.id = payload.get("id") or item.get("id")
        r.model = payload.get("model") or body.get("model")
        r.usage = payload.get("usage")
        choices = payload.get("choices") or []
        r.choices = []
        for ch in choices:
            msg = _Resp()
            msg.content = (ch.get("message") or {}).get("content")
            c = _Resp()
            c.message = msg
            c.finish_reason = ch.get("finish_reason")
            r.choices.append(c)
        res = _result_from_chat_response(event, event_path, cfg, body, video_read_call, r,
                                         "batch", batch_id, 0.0)
        write_json(out_path, res)
        results.append(res)
        seen.add(custom_id)
    for custom_id, (event_path, (event, _m, video_read_call, body, out_path)) in by_custom.items():
        if custom_id not in seen:
            results.append(_write_error_result(out_path, event, cfg, "missing from batch output", "batch",
                                               video_read_call, {"batch_id": batch_id}))
    return errors + results


def run_stage3(video_or_name: str | Path, cfg: dict[str, Any], *,
               out_root: str | Path | None = None, use_batch: bool | None = None,
               dry_run: bool = False, force: bool = False, skip_existing: bool = False,
               wait: bool = True) -> list[dict[str, Any]]:
    from .config import output_dir
    p = Path(video_or_name)
    video_name = p.stem if p.is_file() else p.name
    out = output_dir(cfg, video_name, out_root)
    if not (out / "events").is_dir():
        raise FileNotFoundError(f"events directory missing under {out}; run stage2 first")
    if use_batch is None:
        use_batch = bool(cfg.get("astra", {}).get("use_batch_api", True))
    if use_batch:
        return run_batch(out, cfg, dry_run=dry_run, force=force, skip_existing=skip_existing, wait=wait)
    return run_standard(out, cfg, dry_run=dry_run, force=force, skip_existing=skip_existing)
