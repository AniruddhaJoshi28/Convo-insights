"""Tests for Pydantic request/response model validation."""

import pytest
from pydantic import ValidationError

from inforag.models.common import PaginationParams
from inforag.models.documents import TextInsertRequest
from inforag.models.queries import (
    ConversationMessage,
    MultimodalContentItem,
    QueryMode,
    QueryRequest,
)


class TestQueryRequestValidation:
    def test_valid_request(self):
        req = QueryRequest(query="What is AI?")
        assert req.query == "What is AI?"
        assert req.mode == QueryMode.MIX
        assert req.top_k == 60

    def test_empty_query_rejected(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="")

    def test_invalid_mode_rejected(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="test", mode="invalid_mode")

    def test_top_k_bounds(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="test", top_k=0)
        with pytest.raises(ValidationError):
            QueryRequest(query="test", top_k=501)

    def test_conversation_history(self):
        req = QueryRequest(
            query="Follow up",
            conversation_history=[
                ConversationMessage(role="user", content="Hi"),
                ConversationMessage(role="assistant", content="Hello"),
            ],
        )
        assert len(req.conversation_history) == 2

    def test_invalid_conversation_role(self):
        with pytest.raises(ValidationError):
            ConversationMessage(role="admin", content="test")


class TestMultimodalContentValidation:
    def test_valid_image(self):
        item = MultimodalContentItem(type="image", img_path="/path/to/img.png")
        assert item.type == "image"

    def test_valid_table(self):
        item = MultimodalContentItem(type="table", table_data="| A | B |")
        assert item.type == "table"

    def test_valid_equation(self):
        item = MultimodalContentItem(type="equation", latex="E=mc^2")
        assert item.type == "equation"

    def test_invalid_type_rejected(self):
        with pytest.raises(ValidationError):
            MultimodalContentItem(type="video", text="test")


class TestTextInsertValidation:
    def test_valid_insert(self):
        req = TextInsertRequest(text="Some content")
        assert req.source == "manual_entry"

    def test_empty_text_rejected(self):
        with pytest.raises(ValidationError):
            TextInsertRequest(text="")

    def test_custom_source(self):
        req = TextInsertRequest(text="content", source="api_import")
        assert req.source == "api_import"


class TestPaginationParams:
    def test_defaults(self):
        p = PaginationParams()
        assert p.page == 1
        assert p.page_size == 20

    def test_page_must_be_positive(self):
        with pytest.raises(ValidationError):
            PaginationParams(page=0)

    def test_page_size_max(self):
        with pytest.raises(ValidationError):
            PaginationParams(page_size=101)
