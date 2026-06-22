from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

_ENRICHED_MARKER = "[Hermes知识库路由]"

_INSURANCE_KEYWORDS = (
    "保险", "保单", "投保", "被保险人", "投保人", "受益人", "保费", "保额",
    "基本保额", "保险期间", "缴费", "交费", "趸交", "年交", "月交", "身故",
    "满期", "生存金", "年金", "红利", "分红", "万能账户", "累计生息",
    "现金价值", "退保", "减保", "保单贷款", "犹豫期", "宽限期", "免责",
    "保险责任", "责任免除", "投保年龄", "承保", "核保", "出单", "双录",
    "保全", "领取", "满期金", "祝寿金", "养老金", "万能险", "分红型",
    "两全险", "年金险", "增额险", "寿险", "重疾险", "医疗险", "意外险",
)

_INSURANCE_PRODUCT_HINTS = (
    "弘盈", "弘盈b3", "弘盈私享", "私享版", "至尊版", "隽享恒固",
    "中信保诚", "产品代码", "b3款",
)

_WEB_SEARCH_APPROVAL_HINTS = (
    "联网搜索", "网上搜索", "上网搜索", "网络搜索", "去网上搜", "帮我搜",
    "百度一下", "查一下网上", "查网上", "web search", "google", "baidu",
)

# 写入意图关键词：含这些词的消息不做搜索注入，直接透传给模型让其调工具
_KB_WRITE_HINTS = (
    "存入知识库", "录入知识库", "记录到知识库", "帮我存", "存一下",
    "存进知识库", "写入知识库", "保存到知识库",
)


def is_enabled() -> bool:
    return bool((os.environ.get("KNOWLEDGE_BASE_URL") or "").strip())


def is_explicit_web_search_request(text: str) -> bool:
    raw = (text or "").strip().lower()
    if not raw:
        return False
    return any(hint in raw for hint in _WEB_SEARCH_APPROVAL_HINTS)


def is_insurance_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False

    lowered = raw.lower()
    if any(keyword in raw for keyword in _INSURANCE_KEYWORDS):
        return True
    if any(hint in lowered for hint in _INSURANCE_PRODUCT_HINTS):
        return True

    # Product-code shorthand often appears as "455最低保费" or "454祖孙投保".
    if any(code in raw for code in ("454", "455", "432")):
        nearby_business_terms = (
            "最低", "保费", "收益", "年龄", "投保", "保险", "产品", "责任",
            "免责", "条款", "期间", "缴费", "交费", "私享", "弘盈",
        )
        if any(term in raw for term in nearby_business_terms):
            return True

    return False


def should_search(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False

    if _ENRICHED_MARKER in raw:
        return False

    lowered = raw.lower()
    if lowered.startswith(("/", "确认入库", "入库", "收录")):
        return False

    if is_insurance_question(raw):
        return True

    # 轻规则：业务/资料/话术/产品类问题查库；闲聊不查。
    keywords = (
        "怎么回复", "怎么说", "话术", "客户", "产品", "资料", "海报",
        "退保", "收益", "异议", "介绍", "说明", "流程", "规则",
    )
    return any(k in raw for k in keywords)


def format_insurance_kb_miss_guidance(query: str, *, unavailable: bool = False) -> str:
    reason = "团队知识库暂不可用" if unavailable else "团队知识库没有检索到可引用资料"
    return (
        f"{_ENRICHED_MARKER}\n"
        f"{reason}。这条消息看起来是保险/保险产品相关问题。\n"
        "回复用户时必须先说明当前内部知识库没有找到依据，并询问："
        "“是否需要我联网搜索公开资料？”\n"
        "在用户明确同意前，不要使用 web_search、浏览器、curl、百度/Google、"
        "shell 命令或任何联网搜索来回答这个保险问题。\n"
        f"原问题：{query.strip()}"
    )


def _item_identity_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "source_id", "source_type"):
        value = item.get(key)
        if value:
            parts.append(str(value))
    tags = item.get("tags") or []
    if isinstance(tags, list):
        parts.extend(str(tag) for tag in tags)
    return " ".join(parts).lower()


def _query_identity_terms(query: str) -> list[str]:
    raw = (query or "").strip()
    lowered = raw.lower()
    terms: list[str] = []

    terms.extend(re.findall(r"(?<!\d)(\d{3})(?!\d)", raw))
    for hint in _INSURANCE_PRODUCT_HINTS:
        if hint in raw or hint in lowered:
            terms.append(hint.lower())

    # Version words are stronger than family words: "弘盈私享" must not be
    # flattened into ordinary "弘盈B3".
    if "私享" in raw:
        terms.append("私享")
    if "至尊" in raw:
        terms.append("至尊")

    deduped: list[str] = []
    for term in terms:
        if term and term not in deduped:
            deduped.append(term)
    return deduped


def rank_knowledge_results_for_query(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not results:
        return []

    terms = _query_identity_terms(query)
    if not terms:
        return results

    def match_count(item: dict[str, Any]) -> int:
        identity = _item_identity_text(item)
        return sum(1 for term in terms if term in identity)

    ranked = sorted(results, key=lambda item: match_count(item), reverse=True)

    lowered_query = (query or "").lower()
    asks_private_version = any(term in query for term in ("私享", "至尊"))
    asks_plain_hongying_b3 = "弘盈" in query and "b3" in lowered_query and not asks_private_version
    if asks_private_version:
        version_matches = [
            item for item in ranked
            if any(term in _item_identity_text(item) for term in ("私享", "至尊"))
        ]
        if version_matches:
            return version_matches
    if asks_plain_hongying_b3:
        plain_matches = [
            item for item in ranked
            if "私享" not in _item_identity_text(item) and "至尊" not in _item_identity_text(item)
        ]
        if plain_matches:
            return plain_matches

    # If the query names an explicit product code/version and at least one
    # result matches it, drop non-matching results to avoid cross-product leaks.
    matched = [item for item in ranked if match_count(item) > 0]
    return matched or results


def search_knowledge(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    base_url = (os.environ.get("KNOWLEDGE_BASE_URL") or "").strip().rstrip("/")
    if not base_url:
        return []

    payload = json.dumps({"query": query, "top_k": top_k}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        logger.warning("knowledge search failed: HTTP %s %s", exc.code, detail)
        return []
    except Exception as exc:
        logger.warning("knowledge search unavailable: %s", exc)
        return []

    results = body.get("results") or []
    if not isinstance(results, list):
        return []
    return rank_knowledge_results_for_query(query, results)


def format_knowledge_context(results: list[dict[str, Any]]) -> str:
    if not results:
        return ""

    blocks = []
    for idx, item in enumerate(results[:3], 1):
        title = item.get("title") or "未命名资料"
        content = (item.get("content") or "").strip()
        updated_at = item.get("updated_at") or ""
        tags = item.get("tags") or []
        source_id = item.get("source_id") or ""
        if not content:
            continue

        tag_text = "、".join(str(t) for t in tags) if tags else ""
        meta = f"{title}"
        if updated_at:
            meta += f" / {updated_at}"
        if tag_text:
            meta += f" / 标签：{tag_text}"
        if source_id:
            meta += f" / source_id：{source_id}"

        blocks.append(f"[资料{idx}] {meta}\n{content}")

    if not blocks:
        return ""

    return (
        f"{_ENRICHED_MARKER}\n"
        "以下是团队知识库检索到的参考资料。回答时优先依据这些资料；"
        "只回答用户当前问题，不主动扩展对比、销售话术或额外提醒；"
        "如果用户问最低保费，只回答最低保费等直接相关事实；"
        "如果资料不足，请明确说明知识库未找到充分依据；"
        "保险/保险产品问题在资料不足时，必须先询问用户是否需要联网搜索，"
        "不要自行使用 web_search、浏览器、curl、百度/Google 或 shell 联网搜索；"
        "给微信用户的第一条回复必须是可直接转发给客户经理/客户的纯答案，不要包含来源、source_id 或内部说明；"
        "如需列来源，请单独再发一条简短来源消息，格式为“来源：资料标题”。\n\n"
        + "\n\n".join(blocks)
    )


def enrich_text_with_knowledge(text: str) -> str:
    logger.debug(
        "knowledge enrichment called: enabled=%s should_search=%s text=%r",
        is_enabled(),
        should_search(text),
        text[:120],
    )
    if _ENRICHED_MARKER in (text or ""):
        return text

    # 写入意图：直接透传，不做搜索注入，让模型自己调工具写入
    if any(hint in (text or "") for hint in _KB_WRITE_HINTS):
        return text

    search_needed = should_search(text)
    insurance_question = is_insurance_question(text)
    explicit_web_request = is_explicit_web_search_request(text)
    if not search_needed:
        return text

    if not is_enabled():
        if insurance_question and not explicit_web_request:
            return f"{text}\n\n---\n{format_insurance_kb_miss_guidance(text, unavailable=True)}"
        return text

    results = search_knowledge(text, top_k=3)
    logger.debug("knowledge search returned %d result(s)", len(results))
    context = format_knowledge_context(results)
    if not context:
        logger.debug("knowledge context empty")
        if insurance_question and not explicit_web_request:
            return f"{text}\n\n---\n{format_insurance_kb_miss_guidance(text)}"
        return text

    logger.debug("knowledge context appended")
    return f"{text}\n\n---\n{context}"
