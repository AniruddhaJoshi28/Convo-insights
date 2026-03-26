"""Integration tests for metadata-filtered queries.

Tests the end-to-end metadata filtering flow: create field → set values →
query with filters → verify response includes filter metadata.
"""

import pytest

pytestmark = pytest.mark.integration


class TestMetadataFilteredQueries:
    """Metadata filtering through real query flow."""

    async def test_query_with_metadata_filter_matching_docs(self, integration_kb_manager):
        """Query with metadata filter returns filtered response + filter_metadata."""
        kb = await integration_kb_manager.create_kb("Meta Filter KB")

        # Create metadata field
        field = await integration_kb_manager.create_metadata_field(
            kb, "department", "string"
        )
        field_id = field["id"]

        # Insert documents
        doc_id_1 = await integration_kb_manager.insert_text(
            kb, "Engineering best practices for Python development."
        )
        doc_id_2 = await integration_kb_manager.insert_text(
            kb, "Marketing strategy for Q4 product launch."
        )

        # Set metadata
        await integration_kb_manager.set_document_metadata(
            kb, doc_id_1, [{"field_id": field_id, "value": "engineering"}]
        )
        await integration_kb_manager.set_document_metadata(
            kb, doc_id_2, [{"field_id": field_id, "value": "marketing"}]
        )

        # Query with filter — should restrict to engineering docs
        result = await integration_kb_manager.query(
            kb,
            "What are the best practices?",
            mode="naive",
            metadata_filters=[
                {"field_id": field_id, "operator": "eq", "value": "engineering"}
            ],
        )

        assert "response" in result
        assert "filter_metadata" in result
        assert result["filter_metadata"]["metadata_filters_applied"] == 1
        assert result["filter_metadata"]["matching_documents"] >= 1

    async def test_query_with_metadata_filter_no_match(self, integration_kb_manager):
        """Query with filter that matches no docs returns 'no match' response."""
        kb = await integration_kb_manager.create_kb("No Match KB")

        # Create metadata field
        field = await integration_kb_manager.create_metadata_field(
            kb, "status", "string"
        )
        field_id = field["id"]

        # Insert doc without setting metadata for this field
        await integration_kb_manager.insert_text(
            kb, "Some content that has no status metadata."
        )

        # Query with filter — should match zero docs
        result = await integration_kb_manager.query(
            kb,
            "Tell me something",
            mode="naive",
            metadata_filters=[
                {"field_id": field_id, "operator": "eq", "value": "nonexistent"}
            ],
        )

        assert "No documents match" in result["response"]
        assert result["filter_metadata"]["matching_documents"] == 0
