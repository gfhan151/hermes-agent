from unittest.mock import patch

from gateway import knowledge


def test_insurance_question_detection_matches_product_and_policy_terms():
    assert knowledge.is_insurance_question("弘盈B3最低保费是多少")
    assert knowledge.is_insurance_question("455祖孙投保条件")
    assert knowledge.is_insurance_question("这个年金险的万能账户怎么进")
    assert not knowledge.is_insurance_question("明天天气怎么样")


def test_insurance_question_searches_knowledge_before_any_web_lookup():
    assert knowledge.should_search("弘盈私享版投保年龄是多少")


def test_insurance_kb_miss_asks_for_web_permission_without_searching_web():
    with patch.dict(knowledge.os.environ, {"KNOWLEDGE_BASE_URL": "http://kb.local"}, clear=True):
        with patch.object(knowledge, "search_knowledge", return_value=[]) as search:
            enriched = knowledge.enrich_text_with_knowledge("弘盈B3最低保费是多少")

    search.assert_called_once_with("弘盈B3最低保费是多少", top_k=3)
    assert "团队知识库没有检索到可引用资料" in enriched
    assert "是否需要我联网搜索公开资料" in enriched
    assert "不要使用 web_search" in enriched
    assert "curl" in enriched


def test_explicit_web_search_request_does_not_add_permission_gate_after_kb_miss():
    with patch.dict(knowledge.os.environ, {"KNOWLEDGE_BASE_URL": "http://kb.local"}, clear=True):
        with patch.object(knowledge, "search_knowledge", return_value=[]):
            enriched = knowledge.enrich_text_with_knowledge("请联网搜索弘盈B3最低保费")

    assert enriched == "请联网搜索弘盈B3最低保费"


def test_enrichment_marker_prevents_duplicate_context_blocks():
    text = "弘盈B3最低保费是多少"
    with patch.dict(knowledge.os.environ, {"KNOWLEDGE_BASE_URL": "http://kb.local"}, clear=True):
        with patch.object(knowledge, "search_knowledge", return_value=[]):
            enriched = knowledge.enrich_text_with_knowledge(text)
            enriched_again = knowledge.enrich_text_with_knowledge(enriched)

    assert enriched_again == enriched
    assert enriched_again.count("[Hermes知识库路由]") == 1


def test_product_code_ranking_filters_cross_product_results():
    results = [
        {"title": "中信保诚弘盈两全保险B3款（产品代码454）速查表", "tags": ["454"]},
        {"title": "中信保诚弘盈私享版两全保险B3款（产品代码455）速查表", "tags": ["455", "私享版"]},
    ]

    ranked = knowledge.rank_knowledge_results_for_query("455最低保费是多少", results)

    assert len(ranked) == 1
    assert "455" in ranked[0]["title"]


def test_version_name_ranking_keeps_private_version_first():
    results = [
        {"title": "中信保诚弘盈两全保险B3款（产品代码454）速查表", "tags": ["弘盈", "454"]},
        {"title": "中信保诚弘盈私享版两全保险B3款（产品代码455）速查表", "tags": ["弘盈私享", "私享版", "455"]},
    ]

    ranked = knowledge.rank_knowledge_results_for_query("弘盈私享最低保费是多少", results)

    assert "私享版" in ranked[0]["title"]
