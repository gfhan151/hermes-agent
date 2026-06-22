"""Knowledge base tools for Hermes gateway sessions."""

from __future__ import annotations

import json
import os
import re
import hashlib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlencode

from tools.registry import registry, tool_error, tool_result


def _base_url() -> str:
    return (os.environ.get("KNOWLEDGE_BASE_URL") or "").strip().rstrip("/")


def check_knowledge_requirements() -> bool:
    return bool(_base_url())


def _admin_users() -> set[str]:
    raw = os.environ.get("KNOWLEDGE_ADMIN_USERS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _is_admin(user_id: str) -> bool:
    admins = _admin_users()
    return bool(admins) and user_id.strip() in admins


def _current_user_id() -> str:
    try:
        from gateway.session_context import get_session_env

        return get_session_env("HERMES_SESSION_USER_ID", "").strip()
    except Exception:
        return os.environ.get("HERMES_SESSION_USER_ID", "").strip()


def _actor_id(explicit: str) -> str:
    return (explicit or "").strip() or _current_user_id()


def _current_media_urls() -> list[str]:
    try:
        from gateway.session_context import get_session_env

        raw = get_session_env("HERMES_SESSION_MEDIA_URLS", "")
    except Exception:
        raw = os.environ.get("HERMES_SESSION_MEDIA_URLS", "")
    return [item.strip() for item in raw.splitlines() if item.strip()]


def _image_path(explicit: str) -> str:
    explicit = (explicit or "").strip()
    if explicit:
        return explicit
    for path in _current_media_urls():
        suffix = Path(path).suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff"}:
            return path
    return ""


def _image_analysis_prompt() -> str:
    return (
        "请用中文分析这张图片，重点提取适合进入团队知识库的内容。"
        "如果图片是保险、理财、产品海报、一页通、速查表、截图、合同、条款、利益演示或资料页，必须优先逐字提取："
        "产品全称、产品代码、保险公司/机构、产品系列、缴费方式、最低保费、保险期间、"
        "投保年龄、出单规则、收益/利益演示、责任、免责条款。"
        "请判断资料类型，例如一页通、速查表、海报、合同、条款、利益演示、截图、产品资料；"
        "如果能判断，请给出“资料类型：...”。"
        "请给出适合团队后续查询的“建议保存名称：...”，名称应包含公司/产品简称/产品代码/资料类型，"
        "例如“中信保诚弘盈私享版455一页通”；不要默认把图片叫速查表。"
        "请单独给出别名/检索关键词，例如产品简称、系列名、代码款号、常见口语简称。"
        "图片上的产品全称、产品代码、年龄、金额、百分比和大于/小于/不低于等条件不要擅自改写。"
        "如果看不清或不能确定，请标注“未识别/不确定”，不要猜测。"
        "最后总结适用场景、核心信息、可复用话术、注意事项和风险提示。"
    )


def _analyze_image(image_path: str) -> str:
    from model_tools import _run_async
    from tools.vision_tools import vision_analyze_tool

    prompt = _image_analysis_prompt()
    raw = _run_async(vision_analyze_tool(image_url=image_path, user_prompt=prompt))
    data = json.loads(raw)
    if not data.get("success"):
        raise RuntimeError(data.get("error") or "image analysis failed")
    return str(data.get("analysis") or "").strip()


def _extract_labeled_value(text: str, labels: tuple[str, ...]) -> str:
    for line in (text or "").splitlines():
        stripped = line.strip().lstrip("-*#0123456789.、 ")
        for label in labels:
            match = re.match(rf"^{re.escape(label)}\s*[:：]\s*(.+)$", stripped)
            if match:
                return match.group(1).strip()
    return ""


def _split_aliases(raw: str) -> list[str]:
    aliases: list[str] = []
    for item in re.split(r"[；;、,，\n]+", raw or ""):
        item = item.strip()
        if item and item not in aliases:
            aliases.append(item)
    return aliases


def _image_metadata_from_analysis(analysis: str) -> dict[str, Any]:
    product_name = _extract_labeled_value(analysis, ("产品全称", "产品名称", "产品名"))
    product_code = _extract_labeled_value(analysis, ("产品代码", "代码", "产品编号"))
    company = _extract_labeled_value(analysis, ("保险公司", "公司", "机构", "保险公司/机构"))
    document_type = _extract_labeled_value(analysis, ("资料类型", "文档类型", "图片类型"))
    suggested_title = _extract_labeled_value(
        analysis,
        ("建议保存名称", "建议名称", "保存名称", "资料名称"),
    )
    aliases = _split_aliases(
        _extract_labeled_value(analysis, ("别名/检索关键词", "别名", "检索关键词"))
    )

    if not product_code:
        code_match = re.search(r"(?<!\d)(\d{3})(?!\d)", analysis or "")
        if code_match:
            product_code = code_match.group(1)

    if not document_type:
        for candidate in ("一页通", "速查表", "海报", "合同", "条款", "利益演示", "截图", "产品资料"):
            if candidate in (analysis or ""):
                document_type = candidate
                break

    if not suggested_title:
        title_parts: list[str] = []
        if company and company not in product_name:
            title_parts.append(company)
        if product_name:
            title_parts.append(product_name)
        if product_code and product_code not in "".join(title_parts):
            title_parts.append(product_code)
        if document_type:
            title_parts.append(document_type)
        suggested_title = "".join(title_parts).strip() or "图片资料"

    tags: list[str] = []
    for item in (company, product_name, product_code, document_type, *aliases):
        if item and item not in tags:
            tags.append(item)

    return {
        "company": company,
        "product_name": product_name,
        "product_code": product_code,
        "document_type": document_type,
        "suggested_title": suggested_title,
        "aliases": aliases,
        "tags": tags,
    }


def _media_hashes(path: str) -> dict[str, str]:
    media_path = Path(path or "")
    if not media_path.is_file():
        return {"content_hash": "", "perceptual_hash": ""}

    content_hash = ""
    try:
        digest = hashlib.sha256()
        with media_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        content_hash = digest.hexdigest()
    except Exception:
        content_hash = ""

    perceptual_hash = ""
    try:
        from PIL import Image

        image = Image.open(media_path).convert("L").resize((9, 8))
        if hasattr(image, "get_flattened_data"):
            pixels = list(image.get_flattened_data())
        else:
            pixels = list(image.getdata())
        bits = []
        for row in range(8):
            offset = row * 9
            for col in range(8):
                bits.append(1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
        value = 0
        for bit in bits:
            value = (value << 1) | bit
        perceptual_hash = f"{value:016x}"
    except Exception:
        perceptual_hash = ""

    return {"content_hash": content_hash, "perceptual_hash": perceptual_hash}


def _hash_duplicate_candidates(hashes: dict[str, str], limit: int = 3) -> list[dict[str, Any]]:
    if not (hashes.get("content_hash") or hashes.get("perceptual_hash")):
        return []
    try:
        data = _post(
            "/duplicates",
            {
                "content_hash": hashes.get("content_hash", ""),
                "perceptual_hash": hashes.get("perceptual_hash", ""),
                "hamming_threshold": 8,
                "limit": limit,
            },
        )
    except Exception:
        return []

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source, reason in (
        (data.get("exact") or [], "完全相同文件"),
        (data.get("similar") or [], "高度相似图片"),
    ):
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            source_id = str(item.get("source_id") or "")
            if source_id and source_id in seen:
                continue
            if source_id:
                seen.add(source_id)
            candidate = {
                "source_id": source_id,
                "title": item.get("title", ""),
                "source_type": item.get("source_type", ""),
                "storage_path": item.get("storage_path", ""),
                "score": item.get("score"),
                "tags": item.get("tags") or [],
                "duplicate_reason": reason,
                "match_type": item.get("match_type", ""),
                "distance": item.get("distance"),
            }
            candidates.append(candidate)
            if len(candidates) >= limit:
                return candidates
    return candidates


def _duplicate_search_query(metadata: dict[str, Any], title: str = "") -> str:
    parts = [
        title,
        metadata.get("suggested_title", ""),
        metadata.get("product_name", ""),
        metadata.get("product_code", ""),
        metadata.get("document_type", ""),
    ]
    parts.extend(metadata.get("aliases") or [])
    return " ".join(str(part).strip() for part in parts if str(part).strip())


def _candidate_identity_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "source_type", "source_id"):
        value = item.get(key)
        if value:
            parts.append(str(value))
    tags = item.get("tags") or []
    if isinstance(tags, list):
        parts.extend(str(tag) for tag in tags)
    return " ".join(parts)


def _duplicate_candidate_matches(item: dict[str, Any], metadata: dict[str, Any]) -> bool:
    identity = _candidate_identity_text(item)
    product_code = metadata.get("product_code") or ""
    document_type = metadata.get("document_type") or ""
    aliases = metadata.get("aliases") or []
    product_name = metadata.get("product_name") or ""

    if product_code and product_code not in identity:
        return False
    if document_type and document_type not in identity:
        return False
    if product_code or document_type:
        return True

    for term in [product_name, *aliases]:
        if term and term in identity:
            return True
    return False


def _find_duplicate_candidates(metadata: dict[str, Any], title: str = "", limit: int = 3) -> list[dict[str, Any]]:
    query = _duplicate_search_query(metadata, title=title)
    if not query:
        return []
    try:
        data = _post("/search", {"query": query, "top_k": max(limit, 5)})
    except Exception:
        return []

    results = data.get("results") or []
    if not isinstance(results, list):
        return []

    candidates: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        if not _duplicate_candidate_matches(item, metadata):
            continue
        candidates.append({
            "source_id": item.get("source_id", ""),
            "title": item.get("title", ""),
            "source_type": item.get("source_type", ""),
            "storage_path": item.get("storage_path", ""),
            "score": item.get("score"),
            "tags": item.get("tags") or [],
        })
        if len(candidates) >= limit:
            break
    return candidates


def _duplicate_resolution_message(candidates: list[dict[str, Any]], suggested_title: str) -> str:
    first_title = candidates[0].get("title") if candidates else ""
    suffix = f" 已有类似资料：{first_title}。" if first_title else ""
    return (
        f"我识别到这份资料建议保存为：{suggested_title}。"
        f"知识库里可能已有类似资料。{suffix}"
        "请确认：取消 / 新增版本 / 继续入库。"
    )


def _post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    base = _base_url()
    if not base:
        raise RuntimeError("KNOWLEDGE_BASE_URL is not configured")

    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"knowledge service returned HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"knowledge service unavailable: {exc}") from exc


def _get(path: str) -> Dict[str, Any]:
    base = _base_url()
    if not base:
        raise RuntimeError("KNOWLEDGE_BASE_URL is not configured")

    req = urllib.request.Request(
        f"{base}{path}",
        headers={"Content-Type": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"knowledge service returned HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"knowledge service unavailable: {exc}") from exc


def _delete(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    base = _base_url()
    if not base:
        raise RuntimeError("KNOWLEDGE_BASE_URL is not configured")

    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"knowledge service returned HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"knowledge service unavailable: {exc}") from exc


def create_knowledge_draft_tool(
    raw_text: str,
    title: str,
    scenario: str = "",
    summary: str = "",
    recommended_script: str = "",
    dos: Optional[List[str]] = None,
    donts: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    created_by: str = "hermes",
) -> str:
    """Create a pending knowledge draft from a summarized WeChat conversation."""
    if not raw_text.strip():
        return tool_error("raw_text is required")
    if not title.strip():
        return tool_error("title is required")

    payload = {
        "raw_text": raw_text,
        "summary": {
            "title": title,
            "scenario": scenario,
            "summary": summary,
            "recommended_script": recommended_script,
            "dos": dos or [],
            "donts": donts or [],
        },
        "tags": tags or [],
        "created_by": created_by or "hermes",
    }
    try:
        data = _post("/ingest/chat-draft", payload)
    except Exception as exc:
        return tool_error(str(exc))

    return tool_result({
        "status": "pending",
        "draft_id": data.get("draft_id"),
        "message": "知识草稿已创建。请管理员确认后入库。",
    })


def create_image_knowledge_draft_tool(
    image_path: str = "",
    title: str = "",
    tags: Optional[List[str]] = None,
    created_by: str = "",
    duplicate_action: str = "",
) -> str:
    """Analyze an image and create a pending knowledge draft from the analysis."""
    image_path = _image_path(image_path)
    created_by = _actor_id(created_by) or "hermes"
    if not image_path:
        return tool_error("未找到可用于生成草稿的图片，请先发送图片，或提供 image_path")

    hashes = _media_hashes(image_path)
    try:
        analysis = _analyze_image(image_path)
    except Exception as exc:
        return tool_error(str(exc))

    metadata = _image_metadata_from_analysis(analysis)
    title = (title or "").strip()
    duplicate_action = (duplicate_action or "").strip().lower()
    hash_duplicate_candidates = _hash_duplicate_candidates(hashes)
    duplicate_candidates = hash_duplicate_candidates or _find_duplicate_candidates(metadata, title=title)
    if not title:
        suggested_title = metadata["suggested_title"] or "图片资料"
        message = (
            f"我已识别图片内容，建议保存名称：{suggested_title}。"
            "请确认这个名字，或直接回复新的名字。确认后我再生成知识草稿。"
        )
        if duplicate_candidates:
            reason = duplicate_candidates[0].get("duplicate_reason") or "可能已有类似资料"
            message += f" 另外，知识库里检测到{reason}；如果确实要保存，请说明是新增版本还是继续入库。"
        return tool_result({
            "status": "needs_title_confirmation",
            "image_path": image_path,
            "analysis": analysis,
            "content_hash": hashes["content_hash"],
            "perceptual_hash": hashes["perceptual_hash"],
            "suggested_title": suggested_title,
            "company": metadata["company"],
            "product_name": metadata["product_name"],
            "product_code": metadata["product_code"],
            "document_type": metadata["document_type"],
            "aliases": metadata["aliases"],
            "suggested_tags": metadata["tags"] or ["图片"],
            "duplicate_candidates": duplicate_candidates,
            "message": message,
        })

    if duplicate_action in {"cancel", "取消"}:
        return tool_result({
            "status": "canceled",
            "image_path": image_path,
            "content_hash": hashes["content_hash"],
            "perceptual_hash": hashes["perceptual_hash"],
            "duplicate_candidates": duplicate_candidates,
            "message": "已取消保存这份图片资料。",
        })

    if duplicate_candidates and duplicate_action not in {"new_version", "新增版本", "force", "继续入库"}:
        return tool_result({
            "status": "needs_duplicate_resolution",
            "image_path": image_path,
            "analysis": analysis,
            "content_hash": hashes["content_hash"],
            "perceptual_hash": hashes["perceptual_hash"],
            "suggested_title": title,
            "company": metadata["company"],
            "product_name": metadata["product_name"],
            "product_code": metadata["product_code"],
            "document_type": metadata["document_type"],
            "aliases": metadata["aliases"],
            "duplicate_candidates": duplicate_candidates,
            "message": _duplicate_resolution_message(duplicate_candidates, title),
        })

    draft_tags = tags or metadata["tags"] or ["图片"]
    if duplicate_action in {"new_version", "新增版本"} and "可能重复/新增版本" not in draft_tags:
        draft_tags = [*draft_tags, "可能重复/新增版本"]
    payload = {
        "raw_text": f"图片路径：{image_path}\n\n图片识别结果：\n{analysis}",
        "source_type": "image_document",
        "storage_path": image_path,
        "content_hash": hashes["content_hash"],
        "perceptual_hash": hashes["perceptual_hash"],
        "summary": {
            "title": title,
            "product_name": metadata["product_name"],
            "product_code": metadata["product_code"],
            "aliases": metadata["aliases"],
            "document_type": metadata["document_type"],
            "scenario": f"从微信图片生成的{metadata['document_type'] or '知识草稿'}",
            "summary": analysis,
            "recommended_script": "",
            "dos": [],
            "donts": [],
        },
        "tags": draft_tags,
        "created_by": created_by,
    }
    try:
        data = _post("/ingest/chat-draft", payload)
    except Exception as exc:
        return tool_error(str(exc))

    return tool_result({
        "status": "pending",
        "draft_id": data.get("draft_id"),
        "image_path": image_path,
        "content_hash": hashes["content_hash"],
        "perceptual_hash": hashes["perceptual_hash"],
        "analysis": analysis,
        "message": "图片知识草稿已创建。请管理员确认后入库。",
    })


def confirm_knowledge_draft_tool(
    draft_id: str,
    confirmed_by: str = "",
) -> str:
    """Confirm a pending knowledge draft and ingest it into the knowledge base."""
    draft_id = draft_id.strip()
    confirmed_by = _actor_id(confirmed_by)
    if not draft_id:
        return tool_error("draft_id is required")
    if not confirmed_by:
        return tool_error("无法识别请求人身份")
    if not _is_admin(confirmed_by):
        return tool_error("只有管理员可以批准知识入库")

    try:
        data = _post(
            "/ingest/confirm-draft",
            {"draft_id": draft_id, "confirmed_by": confirmed_by},
        )
    except Exception as exc:
        return tool_error(str(exc))

    return tool_result({
        "status": "ingested",
        "source_id": data.get("source_id"),
        "message": "知识已确认入库。",
    })


def delete_knowledge_source_tool(
    source_id: str,
    deleted_by: str,
) -> str:
    """Delete a knowledge source after verifying the requester is an admin."""
    source_id = source_id.strip()
    deleted_by = _actor_id(deleted_by)
    if not source_id:
        return tool_error("source_id is required")
    if not deleted_by:
        return tool_error("无法识别请求人身份")
    if not _is_admin(deleted_by):
        return tool_error("只有管理员可以删除知识源")

    try:
        data = _delete(
            f"/sources/{quote(source_id, safe='')}",
            {"deleted_by": deleted_by},
        )
    except Exception as exc:
        return tool_error(str(exc))

    return tool_result({
        "status": data.get("status", "deleted"),
        "source_id": data.get("source_id", source_id),
        "message": "知识已删除。",
    })


def list_pending_knowledge_drafts_tool(
    requested_by: str,
    limit: int = 10,
) -> str:
    """List pending knowledge drafts after verifying the requester is an admin."""
    requested_by = _actor_id(requested_by)
    if not requested_by:
        return tool_error("无法识别请求人身份")
    if not _is_admin(requested_by):
        return tool_error("只有管理员可以查看待确认知识草稿")

    limit = max(1, min(int(limit or 10), 50))
    query = urlencode({"status": "pending", "limit": limit})
    try:
        data = _get(f"/drafts?{query}")
    except Exception as exc:
        return tool_error(str(exc))

    return tool_result({
        "status": "ok",
        "drafts": data.get("drafts", []),
        "message": "待确认知识草稿列表。",
    })


CREATE_KNOWLEDGE_DRAFT_SCHEMA = {
    "name": "create_knowledge_draft",
    "description": (
        "Create a pending team knowledge draft from a WeChat conversation. "
        "Use this when the user asks to summarize a conversation into the knowledge base. "
        "You must structure the draft into title, scenario, summary, recommended_script, dos, donts, and tags. "
        "The draft is not searchable until an admin confirms it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "raw_text": {
                "type": "string",
                "description": "Original WeChat conversation text or user-provided source text.",
            },
            "title": {
                "type": "string",
                "description": "Concise title for this knowledge item.",
            },
            "scenario": {
                "type": "string",
                "description": "When this knowledge applies.",
            },
            "summary": {
                "type": "string",
                "description": "Short summary of the conversation or knowledge.",
            },
            "recommended_script": {
                "type": "string",
                "description": "Reusable response/script extracted from the conversation.",
            },
            "dos": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Recommended actions or wording.",
            },
            "donts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Things to avoid.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Tags such as product, customer objection, workflow, script.",
            },
            "created_by": {
                "type": "string",
                "description": "Optional creator identifier.",
                "default": "hermes",
            },
        },
        "required": ["raw_text", "title"],
    },
}


CREATE_IMAGE_KNOWLEDGE_DRAFT_SCHEMA = {
    "name": "create_image_knowledge_draft",
    "description": (
        "Analyze an image with the vision model and create a pending team knowledge draft. "
        "Use when the user asks to turn the current or previous image into a knowledge draft. "
        "If title is omitted, analyze the image first and ask the sender to confirm a suggested save name; "
        "do not create the draft until the sender confirms or provides the name. "
        "If possible duplicates are found, ask whether to cancel, save as a new version, or continue ingesting. "
        "If image_path is omitted, the tool uses the image attached to the current message; "
        "for a previous image, pass the image_url/path shown in the conversation context."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Optional local image path/image_url from the conversation context.",
            },
            "title": {
                "type": "string",
                "description": "Confirmed save name/title for the draft. Leave empty only when asking the sender to confirm the suggested name first.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional tags for the image knowledge draft.",
            },
            "created_by": {
                "type": "string",
                "description": "Optional creator identifier. Defaults to the current message sender.",
            },
            "duplicate_action": {
                "type": "string",
                "description": "How to handle possible duplicates after the sender decides: cancel, new_version, or force.",
                "enum": ["", "cancel", "new_version", "force"],
                "default": "",
            },
        },
        "required": [],
    },
}


LIST_PENDING_KNOWLEDGE_DRAFTS_SCHEMA = {
    "name": "list_pending_knowledge_drafts",
    "description": (
        "List pending team knowledge drafts awaiting admin confirmation. "
        "Use when an admin asks to view pending drafts, 待确认草稿, or 待入库知识."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "requested_by": {
                "type": "string",
                "description": "Optional requester/admin identifier. Defaults to the current message sender.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of pending drafts to return.",
                "default": 10,
            },
        },
        "required": [],
    },
}


DELETE_KNOWLEDGE_SOURCE_SCHEMA = {
    "name": "delete_knowledge_source",
    "description": (
        "Delete an active team knowledge source by source_id. "
        "Use only when an admin/user explicitly asks to delete or remove a specific source_id. "
        "The requester is normally inferred from the current message sender."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {
                "type": "string",
                "description": "Knowledge source id to delete, e.g. src_xxx.",
            },
            "deleted_by": {
                "type": "string",
                "description": "Optional requester/admin identifier. Defaults to the current message sender.",
            },
        },
        "required": ["source_id"],
    },
}


CONFIRM_KNOWLEDGE_DRAFT_SCHEMA = {
    "name": "confirm_knowledge_draft",
    "description": (
        "Confirm a pending knowledge draft and ingest it into the team knowledge base. "
        "Use only when an admin/user explicitly says to confirm or 入库 a specific draft_id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "draft_id": {
                "type": "string",
                "description": "Draft id returned by create_knowledge_draft, e.g. draft_xxx.",
            },
            "confirmed_by": {
                "type": "string",
                "description": "Optional confirmer identifier. Defaults to the current message sender.",
            },
        },
        "required": ["draft_id"],
    },
}


registry.register(
    name="create_knowledge_draft",
    toolset="knowledge",
    schema=CREATE_KNOWLEDGE_DRAFT_SCHEMA,
    handler=lambda args, **kw: create_knowledge_draft_tool(
        raw_text=args.get("raw_text", ""),
        title=args.get("title", ""),
        scenario=args.get("scenario", ""),
        summary=args.get("summary", ""),
        recommended_script=args.get("recommended_script", ""),
        dos=args.get("dos") or [],
        donts=args.get("donts") or [],
        tags=args.get("tags") or [],
        created_by=args.get("created_by", "hermes"),
    ),
    check_fn=check_knowledge_requirements,
    requires_env=["KNOWLEDGE_BASE_URL"],
    emoji="📚",
)

registry.register(
    name="create_image_knowledge_draft",
    toolset="knowledge",
    schema=CREATE_IMAGE_KNOWLEDGE_DRAFT_SCHEMA,
    handler=lambda args, **kw: create_image_knowledge_draft_tool(
        image_path=args.get("image_path", ""),
        title=args.get("title", ""),
        tags=args.get("tags") or [],
        created_by=args.get("created_by", ""),
        duplicate_action=args.get("duplicate_action", ""),
    ),
    check_fn=check_knowledge_requirements,
    requires_env=["KNOWLEDGE_BASE_URL"],
    emoji="📚",
)

registry.register(
    name="confirm_knowledge_draft",
    toolset="knowledge",
    schema=CONFIRM_KNOWLEDGE_DRAFT_SCHEMA,
    handler=lambda args, **kw: confirm_knowledge_draft_tool(
        draft_id=args.get("draft_id", ""),
        confirmed_by=args.get("confirmed_by", ""),
    ),
    check_fn=check_knowledge_requirements,
    requires_env=["KNOWLEDGE_BASE_URL"],
    emoji="📚",
)

registry.register(
    name="list_pending_knowledge_drafts",
    toolset="knowledge",
    schema=LIST_PENDING_KNOWLEDGE_DRAFTS_SCHEMA,
    handler=lambda args, **kw: list_pending_knowledge_drafts_tool(
        requested_by=args.get("requested_by", ""),
        limit=args.get("limit", 10),
    ),
    check_fn=check_knowledge_requirements,
    requires_env=["KNOWLEDGE_BASE_URL", "KNOWLEDGE_ADMIN_USERS"],
    emoji="📚",
)

registry.register(
    name="delete_knowledge_source",
    toolset="knowledge",
    schema=DELETE_KNOWLEDGE_SOURCE_SCHEMA,
    handler=lambda args, **kw: delete_knowledge_source_tool(
        source_id=args.get("source_id", ""),
        deleted_by=args.get("deleted_by", ""),
    ),
    check_fn=check_knowledge_requirements,
    requires_env=["KNOWLEDGE_BASE_URL", "KNOWLEDGE_ADMIN_USERS"],
    emoji="📚",
)
