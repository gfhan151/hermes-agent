import json
import tempfile
from unittest.mock import patch

from PIL import Image

from tools import knowledge_tool


def test_image_analysis_prompt_requires_product_identity_fields():
    prompt = knowledge_tool._image_analysis_prompt()

    assert "产品全称" in prompt
    assert "产品代码" in prompt
    assert "别名" in prompt
    assert "资料类型" in prompt
    assert "建议保存名称" in prompt
    assert "不要擅自改写" in prompt


def test_create_image_knowledge_draft_without_title_asks_sender_to_confirm_name():
    analysis = (
        "产品全称：中信保诚弘盈私享版两全保险B3款\n"
        "产品代码：455\n"
        "资料类型：一页通\n"
        "建议保存名称：中信保诚弘盈私享版455一页通\n"
        "别名/检索关键词：弘盈私享；455款；一页通\n"
        "总结：趸交20万元起，保险期间5年或6年。"
    )
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
            "HERMES_SESSION_MEDIA_URLS": "/tmp/product-455.jpg",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_media_hashes",
        return_value={"content_hash": "sha256-new", "perceptual_hash": "ff00ff00ff00ff99"},
    ), patch.object(
        knowledge_tool,
        "_analyze_image",
        return_value=analysis,
    ), patch.object(
        knowledge_tool,
        "_post",
        side_effect=[{"exact": [], "similar": []}, {"results": []}],
    ) as mock_post:
        result = json.loads(
            knowledge_tool.create_image_knowledge_draft_tool(
                image_path="",
                title="",
                tags=[],
                created_by="",
            )
        )

    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].args[0] == "/duplicates"
    assert mock_post.call_args_list[1].args[0] == "/search"
    assert result["status"] == "needs_title_confirmation"
    assert result["suggested_title"] == "中信保诚弘盈私享版455一页通"
    assert result["product_code"] == "455"
    assert result["document_type"] == "一页通"
    assert "请确认这个名字" in result["message"]
    assert "趸交20万元起" in result["analysis"]


def test_create_image_knowledge_draft_reports_duplicate_candidates_before_title_confirmation():
    analysis = (
        "产品全称：中信保诚弘盈私享版两全保险B3款\n"
        "产品代码：455\n"
        "资料类型：一页通\n"
        "建议保存名称：中信保诚弘盈私享版455一页通\n"
        "别名/检索关键词：弘盈私享；455款；一页通\n"
        "总结：趸交20万元起。"
    )
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
            "HERMES_SESSION_MEDIA_URLS": "/tmp/product-455.jpg",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_media_hashes",
        return_value={"content_hash": "sha256-new", "perceptual_hash": "ff00ff00ff00ff99"},
    ), patch.object(
        knowledge_tool,
        "_analyze_image",
        return_value=analysis,
    ), patch.object(
        knowledge_tool,
        "_post",
        side_effect=[
            {"exact": [], "similar": []},
            {
                "results": [
                    {
                        "source_id": "src_455",
                        "title": "中信保诚弘盈私享版455一页通",
                        "source_type": "image_document",
                        "storage_path": "/storage/455-onepage.jpg",
                        "score": 0.82,
                        "tags": ["455", "弘盈私享", "一页通"],
                    }
                ]
            },
        ],
    ) as mock_post:
        result = json.loads(knowledge_tool.create_image_knowledge_draft_tool())

    assert mock_post.call_count == 2
    assert result["status"] == "needs_title_confirmation"
    assert result["duplicate_candidates"][0]["source_id"] == "src_455"
    assert "可能已有类似资料" in result["message"]
    assert "新增版本" in result["message"]


def test_create_image_knowledge_draft_with_title_blocks_possible_duplicate_until_user_decides():
    analysis = (
        "产品全称：中信保诚弘盈私享版两全保险B3款\n"
        "产品代码：455\n"
        "资料类型：一页通\n"
        "建议保存名称：中信保诚弘盈私享版455一页通\n"
        "总结：趸交20万元起。"
    )
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
            "HERMES_SESSION_MEDIA_URLS": "/tmp/product-455.jpg",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_media_hashes",
        return_value={"content_hash": "sha256-new", "perceptual_hash": "ff00ff00ff00ff99"},
    ), patch.object(
        knowledge_tool,
        "_analyze_image",
        return_value=analysis,
    ), patch.object(
        knowledge_tool,
        "_post",
        side_effect=[
            {"exact": [], "similar": []},
            {
                "results": [
                    {
                        "source_id": "src_455",
                        "title": "中信保诚弘盈私享版455一页通",
                        "source_type": "image_document",
                        "score": 0.8,
                        "tags": ["455", "一页通"],
                    }
                ]
            },
        ],
    ) as mock_post:
        result = json.loads(
            knowledge_tool.create_image_knowledge_draft_tool(
                title="中信保诚弘盈私享版455一页通",
            )
        )

    assert mock_post.call_count == 2
    assert result["status"] == "needs_duplicate_resolution"
    assert result["duplicate_candidates"][0]["source_id"] == "src_455"
    assert "取消" in result["message"]
    assert "新增版本" in result["message"]


def test_create_image_knowledge_draft_allows_new_version_duplicate_action():
    analysis = (
        "产品全称：中信保诚弘盈私享版两全保险B3款\n"
        "产品代码：455\n"
        "资料类型：一页通\n"
        "建议保存名称：中信保诚弘盈私享版455一页通\n"
        "总结：趸交20万元起。"
    )
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
            "HERMES_SESSION_MEDIA_URLS": "/tmp/product-455.jpg",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_media_hashes",
        return_value={"content_hash": "sha256-new", "perceptual_hash": "ff00ff00ff00ff99"},
    ), patch.object(
        knowledge_tool,
        "_analyze_image",
        return_value=analysis,
    ), patch.object(
        knowledge_tool,
        "_post",
        side_effect=[
            {"exact": [], "similar": []},
            {"results": [{"source_id": "src_455", "title": "旧版455一页通", "tags": ["455", "一页通"]}]},
            {"draft_id": "draft_new", "status": "pending"},
        ],
    ) as mock_post:
        result = json.loads(
            knowledge_tool.create_image_knowledge_draft_tool(
                title="中信保诚弘盈私享版455一页通新版",
                duplicate_action="new_version",
            )
        )

    assert mock_post.call_args_list[0].args[0] == "/duplicates"
    assert mock_post.call_args_list[1].args[0] == "/search"
    assert mock_post.call_args_list[2].args[0] == "/ingest/chat-draft"
    payload = mock_post.call_args_list[2].args[1]
    assert "可能重复/新增版本" in payload["tags"]
    assert result["draft_id"] == "draft_new"


def test_media_hashes_compute_sha256_and_perceptual_hash_for_local_image():
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        Image.new("RGB", (16, 16), color=(255, 255, 255)).save(tmp.name)

        hashes = knowledge_tool._media_hashes(tmp.name)

    assert len(hashes["content_hash"]) == 64
    assert len(hashes["perceptual_hash"]) == 16


def test_hash_duplicates_are_reported_before_semantic_duplicates():
    analysis = (
        "产品全称：中信保诚弘盈私享版两全保险B3款\n"
        "产品代码：455\n"
        "资料类型：一页通\n"
        "建议保存名称：中信保诚弘盈私享版455一页通\n"
        "总结：趸交20万元起。"
    )
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
            "HERMES_SESSION_MEDIA_URLS": "/tmp/product-455.jpg",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_media_hashes",
        return_value={"content_hash": "sha256-exact", "perceptual_hash": "ff00ff00ff00ff00"},
    ), patch.object(
        knowledge_tool,
        "_analyze_image",
        return_value=analysis,
    ), patch.object(
        knowledge_tool,
        "_post",
        return_value={
            "exact": [
                {
                    "source_id": "src_exact",
                    "title": "中信保诚弘盈私享版455一页通",
                    "source_type": "image_document",
                    "match_type": "exact",
                    "distance": 0,
                    "tags": ["455", "一页通"],
                }
            ],
            "similar": [],
        },
    ) as mock_post:
        result = json.loads(
            knowledge_tool.create_image_knowledge_draft_tool(
                title="中信保诚弘盈私享版455一页通",
            )
        )

    mock_post.assert_called_once()
    assert mock_post.call_args.args[0] == "/duplicates"
    assert result["status"] == "needs_duplicate_resolution"
    assert result["duplicate_candidates"][0]["source_id"] == "src_exact"
    assert result["duplicate_candidates"][0]["duplicate_reason"] == "完全相同文件"


def test_create_image_knowledge_draft_uses_current_session_image():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
            "HERMES_SESSION_MEDIA_URLS": "/tmp/poster.jpg",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_media_hashes",
        return_value={"content_hash": "sha256-new", "perceptual_hash": "ff00ff00ff00ff99"},
    ), patch.object(
        knowledge_tool,
        "_analyze_image",
        return_value="图片展示产品A宣传内容，提示收益可能波动，不能承诺固定收益。",
    ) as mock_analyze, patch.object(
        knowledge_tool,
        "_post",
        side_effect=[{"exact": [], "similar": []}, {"results": []}, {"draft_id": "draft_123", "status": "pending"}],
    ) as mock_post:
        result = json.loads(
            knowledge_tool.create_image_knowledge_draft_tool(
                image_path="",
                title="产品A海报",
                tags=["产品A", "海报"],
                created_by="",
            )
        )

    mock_analyze.assert_called_once()
    assert mock_analyze.call_args.args[0] == "/tmp/poster.jpg"
    assert mock_post.call_count == 3
    assert mock_post.call_args_list[0].args[0] == "/duplicates"
    assert mock_post.call_args_list[1].args[0] == "/search"
    path, payload = mock_post.call_args_list[2].args
    assert path == "/ingest/chat-draft"
    assert payload["source_type"] == "image_document"
    assert payload["storage_path"] == "/tmp/poster.jpg"
    assert payload["created_by"] == "member-user"
    assert payload["summary"]["title"] == "产品A海报"
    assert "收益可能波动" in payload["summary"]["summary"]
    assert result["draft_id"] == "draft_123"
    assert result["status"] == "pending"


def test_create_image_knowledge_draft_requires_image_path_when_no_session_image():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "HERMES_SESSION_USER_ID": "member-user",
        },
        clear=True,
    ):
        result = json.loads(
            knowledge_tool.create_image_knowledge_draft_tool(
                image_path="",
                title="产品A海报",
                tags=[],
                created_by="",
            )
        )

    assert "未找到可用于生成草稿的图片" in result["error"]


def test_list_pending_knowledge_drafts_rejects_non_admin():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user,other-admin",
        },
        clear=True,
    ):
        result = json.loads(
            knowledge_tool.list_pending_knowledge_drafts_tool(
                requested_by="member-user",
                limit=10,
            )
        )

    assert "只有管理员可以查看待确认知识草稿" in result["error"]


def test_list_pending_knowledge_drafts_calls_get_for_admin():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user,other-admin",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_get",
        return_value={"drafts": [{"draft_id": "draft_123", "title": "待确认知识"}]},
    ) as mock_get:
        result = json.loads(
            knowledge_tool.list_pending_knowledge_drafts_tool(
                requested_by="admin-user",
                limit=10,
            )
        )

    mock_get.assert_called_once_with("/drafts?status=pending&limit=10")
    assert result["status"] == "ok"
    assert result["drafts"] == [{"draft_id": "draft_123", "title": "待确认知识"}]


def test_list_pending_knowledge_drafts_uses_current_session_user_when_requester_omitted():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user",
            "HERMES_SESSION_USER_ID": "admin-user",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_get",
        return_value={"drafts": []},
    ) as mock_get:
        result = json.loads(
            knowledge_tool.list_pending_knowledge_drafts_tool(
                requested_by="",
                limit=10,
            )
        )

    mock_get.assert_called_once_with("/drafts?status=pending&limit=10")
    assert result["status"] == "ok"


def test_confirm_knowledge_draft_rejects_non_admin():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user,other-admin",
        },
        clear=True,
    ):
        result = json.loads(
            knowledge_tool.confirm_knowledge_draft_tool(
                draft_id="draft_123",
                confirmed_by="member-user",
            )
        )

    assert "只有管理员可以批准知识入库" in result["error"]


def test_confirm_knowledge_draft_calls_post_for_admin():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user,other-admin",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_post",
        return_value={"source_id": "src_123", "status": "ingested"},
    ) as mock_post:
        result = json.loads(
            knowledge_tool.confirm_knowledge_draft_tool(
                draft_id="draft_123",
                confirmed_by="admin-user",
            )
        )

    mock_post.assert_called_once_with(
        "/ingest/confirm-draft",
        {"draft_id": "draft_123", "confirmed_by": "admin-user"},
    )
    assert result["status"] == "ingested"
    assert result["source_id"] == "src_123"


def test_confirm_knowledge_draft_uses_current_session_user_when_confirmer_omitted():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user",
            "HERMES_SESSION_USER_ID": "admin-user",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_post",
        return_value={"source_id": "src_123", "status": "ingested"},
    ) as mock_post:
        result = json.loads(
            knowledge_tool.confirm_knowledge_draft_tool(
                draft_id="draft_123",
                confirmed_by="",
            )
        )

    mock_post.assert_called_once_with(
        "/ingest/confirm-draft",
        {"draft_id": "draft_123", "confirmed_by": "admin-user"},
    )
    assert result["status"] == "ingested"


def test_delete_knowledge_source_requires_configured_admin():
    with patch.dict(knowledge_tool.os.environ, {"KNOWLEDGE_BASE_URL": "http://kb.local"}, clear=True):
        result = json.loads(
            knowledge_tool.delete_knowledge_source_tool(
                source_id="src_123",
                deleted_by="admin-user",
            )
        )

    assert "只有管理员可以删除知识源" in result["error"]


def test_delete_knowledge_source_rejects_non_admin():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user,other-admin",
        },
        clear=True,
    ):
        result = json.loads(
            knowledge_tool.delete_knowledge_source_tool(
                source_id="src_123",
                deleted_by="member-user",
            )
        )

    assert "只有管理员可以删除知识源" in result["error"]


def test_delete_knowledge_source_calls_delete_for_admin():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user,other-admin",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_delete",
        return_value={"source_id": "src_123", "status": "deleted"},
    ) as mock_delete:
        result = json.loads(
            knowledge_tool.delete_knowledge_source_tool(
                source_id="src_123",
                deleted_by="admin-user",
            )
        )

    mock_delete.assert_called_once_with(
        "/sources/src_123",
        {"deleted_by": "admin-user"},
    )
    assert result["status"] == "deleted"
    assert result["source_id"] == "src_123"


def test_delete_knowledge_source_uses_current_session_user_when_deleter_omitted():
    with patch.dict(
        knowledge_tool.os.environ,
        {
            "KNOWLEDGE_BASE_URL": "http://kb.local",
            "KNOWLEDGE_ADMIN_USERS": "admin-user",
            "HERMES_SESSION_USER_ID": "admin-user",
        },
        clear=True,
    ), patch.object(
        knowledge_tool,
        "_delete",
        return_value={"source_id": "src_123", "status": "deleted"},
    ) as mock_delete:
        result = json.loads(
            knowledge_tool.delete_knowledge_source_tool(
                source_id="src_123",
                deleted_by="",
            )
        )

    mock_delete.assert_called_once_with(
        "/sources/src_123",
        {"deleted_by": "admin-user"},
    )
    assert result["status"] == "deleted"
