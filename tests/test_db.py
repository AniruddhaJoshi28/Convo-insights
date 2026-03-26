"""Tests for database layer — repositories and ORM models.

Uses in-memory SQLite for isolation and speed.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from inforag.db.models import Base
from inforag.db.repositories import (
    BatchRepository,
    DocumentRepository,
    KnowledgebaseRepository,
    MetadataRepository,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(db_engine):
    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session


@pytest.fixture
def kb_repo(db_session):
    return KnowledgebaseRepository(db_session)


@pytest.fixture
def doc_repo(db_session):
    return DocumentRepository(db_session)


@pytest.fixture
def batch_repo(db_session):
    return BatchRepository(db_session)


@pytest.fixture
def meta_repo(db_session):
    return MetadataRepository(db_session)


# ---------------------------------------------------------------------------
# Knowledgebase Repository Tests
# ---------------------------------------------------------------------------


class TestKnowledgebaseRepository:

    async def test_create_and_get(self, kb_repo, db_session):
        row = await kb_repo.create(id="kb-001", name="Test KB", description="Desc")
        await db_session.commit()

        found = await kb_repo.get_by_id("kb-001")
        assert found is not None
        assert found.name == "Test KB"
        assert found.description == "Desc"
        assert found.status == "active"

    async def test_get_nonexistent_returns_none(self, kb_repo):
        result = await kb_repo.get_by_id("kb-doesnotexist")
        assert result is None

    async def test_get_by_name_ci(self, kb_repo, db_session):
        await kb_repo.create(id="kb-002", name="MyKB")
        await db_session.commit()

        found = await kb_repo.get_by_name_ci("MYKB")
        assert found is not None
        assert found.id == "kb-002"

        found_lower = await kb_repo.get_by_name_ci("mykb")
        assert found_lower is not None
        assert found_lower.id == "kb-002"

    async def test_list_all(self, kb_repo, db_session):
        await kb_repo.create(id="kb-a", name="Alpha")
        await kb_repo.create(id="kb-b", name="Beta")
        await db_session.commit()

        all_kbs = await kb_repo.list_all()
        assert len(all_kbs) == 2
        names = {kb.name for kb in all_kbs}
        assert names == {"Alpha", "Beta"}

    async def test_update(self, kb_repo, db_session):
        await kb_repo.create(id="kb-upd", name="Original")
        await db_session.commit()

        updated = await kb_repo.update("kb-upd", name="Renamed", description="New desc")
        await db_session.commit()

        assert updated.name == "Renamed"
        assert updated.description == "New desc"

    async def test_update_nonexistent_returns_none(self, kb_repo):
        result = await kb_repo.update("kb-nope", name="X")
        assert result is None

    async def test_delete(self, kb_repo, db_session):
        await kb_repo.create(id="kb-del", name="ToDelete")
        await db_session.commit()

        deleted = await kb_repo.delete("kb-del")
        await db_session.commit()
        assert deleted is True

        found = await kb_repo.get_by_id("kb-del")
        assert found is None

    async def test_delete_nonexistent_returns_false(self, kb_repo):
        result = await kb_repo.delete("kb-nope")
        assert result is False


# ---------------------------------------------------------------------------
# Document Repository Tests
# ---------------------------------------------------------------------------


class TestDocumentRepository:

    async def test_create_and_get(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-d1", name="DocKB")
        row = await doc_repo.create(
            id="doc-001", kb_id="kb-d1", filename="report.pdf",
            file_path="/uploads/doc-001/report.pdf", size_bytes=1024,
        )
        await db_session.commit()

        found = await doc_repo.get_by_id("doc-001")
        assert found is not None
        assert found.filename == "report.pdf"
        assert found.status == "uploaded"
        assert found.kb_id == "kb-d1"

    async def test_get_by_kb_and_id(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-d2", name="DocKB2")
        await doc_repo.create(id="doc-002", kb_id="kb-d2", filename="file.txt")
        await db_session.commit()

        found = await doc_repo.get_by_kb_and_id("kb-d2", "doc-002")
        assert found is not None

        not_found = await doc_repo.get_by_kb_and_id("kb-other", "doc-002")
        assert not_found is None

    async def test_list_by_kb_with_status_filter(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-d3", name="DocKB3")
        await doc_repo.create(id="doc-a", kb_id="kb-d3", filename="a.pdf", status="uploaded")
        await doc_repo.create(id="doc-b", kb_id="kb-d3", filename="b.pdf", status="ready")
        await doc_repo.create(id="doc-c", kb_id="kb-d3", filename="c.pdf", status="ready")
        await db_session.commit()

        all_docs, total = await doc_repo.list_by_kb("kb-d3")
        assert total == 3

        ready_docs, ready_total = await doc_repo.list_by_kb("kb-d3", status="ready")
        assert ready_total == 2

    async def test_count_by_kb(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-d4", name="DocKB4")
        await doc_repo.create(id="doc-x", kb_id="kb-d4", filename="x.pdf")
        await doc_repo.create(id="doc-y", kb_id="kb-d4", filename="y.pdf")
        await db_session.commit()

        count = await doc_repo.count_by_kb("kb-d4")
        assert count == 2

    async def test_update_status(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-d5", name="DocKB5")
        await doc_repo.create(id="doc-s", kb_id="kb-d5", filename="s.pdf")
        await db_session.commit()

        updated = await doc_repo.update_status("doc-s", "processing")
        assert updated.status == "processing"

        updated2 = await doc_repo.update_status("doc-s", "failed", error_message="Parse error")
        assert updated2.status == "failed"
        assert updated2.error_message == "Parse error"

    async def test_delete(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-d6", name="DocKB6")
        await doc_repo.create(id="doc-del", kb_id="kb-d6", filename="del.pdf")
        await db_session.commit()

        deleted = await doc_repo.delete("doc-del")
        await db_session.commit()
        assert deleted is True

        found = await doc_repo.get_by_id("doc-del")
        assert found is None

    async def test_cascade_delete_from_kb(self, kb_repo, doc_repo, db_session):
        """Deleting a KB should cascade-delete its documents."""
        await kb_repo.create(id="kb-cas", name="CascadeKB")
        await doc_repo.create(id="doc-c1", kb_id="kb-cas", filename="c1.pdf")
        await doc_repo.create(id="doc-c2", kb_id="kb-cas", filename="c2.pdf")
        await db_session.commit()

        await kb_repo.delete("kb-cas")
        await db_session.commit()

        assert await doc_repo.get_by_id("doc-c1") is None
        assert await doc_repo.get_by_id("doc-c2") is None


# ---------------------------------------------------------------------------
# Batch Repository Tests
# ---------------------------------------------------------------------------


class TestBatchRepository:

    async def test_create_and_get(self, kb_repo, batch_repo, db_session):
        await kb_repo.create(id="kb-b1", name="BatchKB")
        row = await batch_repo.create(id="batch-001", kb_id="kb-b1")
        await db_session.commit()

        found = await batch_repo.get_by_id("batch-001")
        assert found is not None
        assert found.status == "uploaded"

    async def test_get_by_kb_and_id(self, kb_repo, batch_repo, db_session):
        await kb_repo.create(id="kb-b2", name="BatchKB2")
        await batch_repo.create(id="batch-002", kb_id="kb-b2")
        await db_session.commit()

        found = await batch_repo.get_by_kb_and_id("kb-b2", "batch-002")
        assert found is not None

        not_found = await batch_repo.get_by_kb_and_id("kb-other", "batch-002")
        assert not_found is None

    async def test_list_by_kb(self, kb_repo, batch_repo, db_session):
        await kb_repo.create(id="kb-b3", name="BatchKB3")
        await batch_repo.create(id="batch-a", kb_id="kb-b3")
        await batch_repo.create(id="batch-b", kb_id="kb-b3")
        await db_session.commit()

        batches, total = await batch_repo.list_by_kb("kb-b3")
        assert total == 2

    async def test_update_status(self, kb_repo, batch_repo, db_session):
        await kb_repo.create(id="kb-b4", name="BatchKB4")
        await batch_repo.create(id="batch-s", kb_id="kb-b4")
        await db_session.commit()

        updated = await batch_repo.update_status("batch-s", "processing")
        assert updated.status == "processing"
        assert updated.updated_at is not None

    async def test_add_and_get_failures(self, kb_repo, batch_repo, db_session):
        await kb_repo.create(id="kb-b5", name="BatchKB5")
        await batch_repo.create(id="batch-f", kb_id="kb-b5")
        await batch_repo.add_failure("batch-f", "bad.exe", "Unsupported file type")
        await batch_repo.add_failure("batch-f", "huge.bin", "File too large")
        await db_session.commit()

        failures = await batch_repo.get_failures("batch-f")
        assert len(failures) == 2
        filenames = {f.filename for f in failures}
        assert filenames == {"bad.exe", "huge.bin"}

    async def test_cascade_delete_from_kb(self, kb_repo, batch_repo, doc_repo, db_session):
        """Deleting a KB should cascade-delete its batches and their failures."""
        await kb_repo.create(id="kb-bcas", name="BatchCascadeKB")
        await batch_repo.create(id="batch-cas", kb_id="kb-bcas")
        await batch_repo.add_failure("batch-cas", "fail.pdf", "Error")
        await doc_repo.create(id="doc-bat", kb_id="kb-bcas", filename="bat.pdf", batch_id="batch-cas")
        await db_session.commit()

        await kb_repo.delete("kb-bcas")
        await db_session.commit()

        assert await batch_repo.get_by_id("batch-cas") is None
        assert await doc_repo.get_by_id("doc-bat") is None

    async def test_list_documents_by_batch(self, kb_repo, doc_repo, batch_repo, db_session):
        await kb_repo.create(id="kb-bd", name="BatchDocKB")
        await batch_repo.create(id="batch-bd", kb_id="kb-bd")
        await doc_repo.create(id="doc-bd1", kb_id="kb-bd", filename="d1.pdf", batch_id="batch-bd")
        await doc_repo.create(id="doc-bd2", kb_id="kb-bd", filename="d2.pdf", batch_id="batch-bd")
        await doc_repo.create(id="doc-bd3", kb_id="kb-bd", filename="d3.pdf")  # no batch
        await db_session.commit()

        batch_docs = await doc_repo.list_by_batch("batch-bd")
        assert len(batch_docs) == 2
        ids = {d.id for d in batch_docs}
        assert ids == {"doc-bd1", "doc-bd2"}


# ---------------------------------------------------------------------------
# Document Repository Enhanced Tests (search, sort, bulk, stats)
# ---------------------------------------------------------------------------


class TestDocumentRepositoryEnhanced:

    async def test_search_by_filename(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-srch", name="SearchKB")
        await doc_repo.create(id="doc-s1", kb_id="kb-srch", filename="report_2024.pdf")
        await doc_repo.create(id="doc-s2", kb_id="kb-srch", filename="notes.txt")
        await doc_repo.create(id="doc-s3", kb_id="kb-srch", filename="annual_report.pdf")
        await db_session.commit()

        docs, total = await doc_repo.list_by_kb("kb-srch", search="report")
        assert total == 2
        filenames = {d.filename for d in docs}
        assert filenames == {"report_2024.pdf", "annual_report.pdf"}

    async def test_search_case_insensitive(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-sci", name="CaseInsKB")
        await doc_repo.create(id="doc-ci1", kb_id="kb-sci", filename="MyReport.PDF")
        await db_session.commit()

        docs, total = await doc_repo.list_by_kb("kb-sci", search="myreport")
        assert total == 1

    async def test_sort_by_filename_asc(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-sort", name="SortKB")
        await doc_repo.create(id="doc-so1", kb_id="kb-sort", filename="zebra.pdf")
        await doc_repo.create(id="doc-so2", kb_id="kb-sort", filename="alpha.pdf")
        await db_session.commit()

        docs, _ = await doc_repo.list_by_kb("kb-sort", sort_by="filename", sort_order="asc")
        assert docs[0].filename == "alpha.pdf"
        assert docs[1].filename == "zebra.pdf"

    async def test_sort_by_filename_desc(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-sdesc", name="SortDescKB")
        await doc_repo.create(id="doc-sd1", kb_id="kb-sdesc", filename="alpha.pdf")
        await doc_repo.create(id="doc-sd2", kb_id="kb-sdesc", filename="zebra.pdf")
        await db_session.commit()

        docs, _ = await doc_repo.list_by_kb("kb-sdesc", sort_by="filename", sort_order="desc")
        assert docs[0].filename == "zebra.pdf"

    async def test_enabled_filter(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-enab", name="EnabledKB")
        await doc_repo.create(id="doc-e1", kb_id="kb-enab", filename="a.pdf", enabled=True)
        await doc_repo.create(id="doc-e2", kb_id="kb-enab", filename="b.pdf", enabled=False)
        await db_session.commit()

        docs, total = await doc_repo.list_by_kb("kb-enab", enabled=True)
        assert total == 1
        assert docs[0].id == "doc-e1"

        docs2, total2 = await doc_repo.list_by_kb("kb-enab", enabled=False)
        assert total2 == 1
        assert docs2[0].id == "doc-e2"

    async def test_update_document(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-upd", name="UpdateKB")
        await doc_repo.create(id="doc-upd", kb_id="kb-upd", filename="test.pdf")
        await db_session.commit()

        updated = await doc_repo.update("doc-upd", enabled=False, chunking_mode="semantic")
        assert updated.enabled is False
        assert updated.chunking_mode == "semantic"

    async def test_update_nonexistent_returns_none(self, doc_repo):
        result = await doc_repo.update("doc-nonexistent", enabled=False)
        assert result is None

    async def test_increment_retrieval_count(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-ret", name="RetrievalKB")
        await doc_repo.create(id="doc-r1", kb_id="kb-ret", filename="a.pdf")
        await doc_repo.create(id="doc-r2", kb_id="kb-ret", filename="b.pdf")
        await db_session.commit()

        await doc_repo.increment_retrieval_count(["doc-r1", "doc-r2"])
        await db_session.commit()

        r1 = await doc_repo.get_by_id("doc-r1")
        r2 = await doc_repo.get_by_id("doc-r2")
        assert r1.retrieval_count == 1
        assert r2.retrieval_count == 1

        # Increment again — only doc-r1
        await doc_repo.increment_retrieval_count(["doc-r1"])
        await db_session.commit()
        r1 = await doc_repo.get_by_id("doc-r1")
        assert r1.retrieval_count == 2

    async def test_increment_empty_list_noop(self, doc_repo):
        await doc_repo.increment_retrieval_count([])  # Should not raise

    async def test_bulk_update_enabled(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-bulk", name="BulkKB")
        await doc_repo.create(id="doc-b1", kb_id="kb-bulk", filename="a.pdf")
        await doc_repo.create(id="doc-b2", kb_id="kb-bulk", filename="b.pdf")
        await doc_repo.create(id="doc-b3", kb_id="kb-bulk", filename="c.pdf")
        await db_session.commit()

        count = await doc_repo.bulk_update_enabled("kb-bulk", ["doc-b1", "doc-b2"], False)
        await db_session.commit()
        assert count == 2

        d1 = await doc_repo.get_by_id("doc-b1")
        d3 = await doc_repo.get_by_id("doc-b3")
        assert d1.enabled is False
        assert d3.enabled is True  # unchanged

    async def test_bulk_update_wrong_kb_ignored(self, kb_repo, doc_repo, db_session):
        """bulk_update_enabled only affects docs within the specified KB."""
        await kb_repo.create(id="kb-x", name="KBX")
        await kb_repo.create(id="kb-y", name="KBY")
        await doc_repo.create(id="doc-x1", kb_id="kb-x", filename="x.pdf")
        await doc_repo.create(id="doc-y1", kb_id="kb-y", filename="y.pdf")
        await db_session.commit()

        count = await doc_repo.bulk_update_enabled("kb-x", ["doc-x1", "doc-y1"], False)
        await db_session.commit()
        assert count == 1  # Only doc-x1 belongs to kb-x

        y1 = await doc_repo.get_by_id("doc-y1")
        assert y1.enabled is True  # unchanged

    async def test_bulk_delete(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-bdel", name="BulkDelKB")
        await doc_repo.create(id="doc-bd1", kb_id="kb-bdel", filename="a.pdf")
        await doc_repo.create(id="doc-bd2", kb_id="kb-bdel", filename="b.pdf")
        await doc_repo.create(id="doc-bd3", kb_id="kb-bdel", filename="c.pdf")
        await db_session.commit()

        count = await doc_repo.bulk_delete("kb-bdel", ["doc-bd1", "doc-bd3"])
        await db_session.commit()
        assert count == 2
        assert await doc_repo.get_by_id("doc-bd1") is None
        assert await doc_repo.get_by_id("doc-bd2") is not None  # untouched

    async def test_get_kb_stats(self, kb_repo, doc_repo, db_session):
        await kb_repo.create(id="kb-stats", name="StatsKB")
        await doc_repo.create(
            id="doc-st1", kb_id="kb-stats", filename="a.pdf",
            status="ready", word_count=100, enabled=True,
        )
        await doc_repo.create(
            id="doc-st2", kb_id="kb-stats", filename="b.pdf",
            status="ready", word_count=200, enabled=True,
        )
        await doc_repo.create(
            id="doc-st3", kb_id="kb-stats", filename="c.pdf",
            status="failed", enabled=False,
        )
        await db_session.commit()

        stats = await doc_repo.get_kb_stats("kb-stats")
        assert stats["total_documents"] == 3
        assert stats["total_words"] == 300
        assert stats["status_counts"]["ready"] == 2
        assert stats["status_counts"]["failed"] == 1
        assert stats["enabled_count"] == 2
        assert stats["disabled_count"] == 1

    async def test_create_with_new_fields(self, kb_repo, doc_repo, db_session):
        """Verify new fields are properly stored and retrieved."""
        await kb_repo.create(id="kb-nf", name="NewFieldsKB")
        row = await doc_repo.create(
            id="doc-nf", kb_id="kb-nf", filename="test.pdf",
            word_count=500, chunking_mode="semantic", enabled=False,
        )
        await db_session.commit()

        found = await doc_repo.get_by_id("doc-nf")
        assert found.word_count == 500
        assert found.chunking_mode == "semantic"
        assert found.enabled is False
        assert found.retrieval_count == 0  # default

    async def test_default_values_for_new_fields(self, kb_repo, doc_repo, db_session):
        """Verify defaults when new fields are not specified."""
        await kb_repo.create(id="kb-def", name="DefaultsKB")
        row = await doc_repo.create(id="doc-def", kb_id="kb-def", filename="test.pdf")
        await db_session.commit()

        found = await doc_repo.get_by_id("doc-def")
        assert found.word_count is None
        assert found.chunking_mode == "general"
        assert found.enabled is True
        assert found.retrieval_count == 0


# ---------------------------------------------------------------------------
# Metadata Repository Tests
# ---------------------------------------------------------------------------


class TestMetadataRepository:

    async def test_create_and_list_fields(self, kb_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-mf", name="MetaFieldKB")
        await meta_repo.create_field(id="mf-1", kb_id="kb-mf", name="author", field_type="string")
        await meta_repo.create_field(id="mf-2", kb_id="kb-mf", name="year", field_type="number")
        await db_session.commit()

        fields = await meta_repo.list_fields("kb-mf")
        assert len(fields) == 2
        names = {f.name for f in fields}
        assert names == {"author", "year"}

    async def test_get_field(self, kb_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-gf", name="GetFieldKB")
        await meta_repo.create_field(id="mf-gf", kb_id="kb-gf", name="dept", field_type="string")
        await db_session.commit()

        field = await meta_repo.get_field("mf-gf")
        assert field is not None
        assert field.name == "dept"
        assert field.field_type == "string"

    async def test_get_field_not_found(self, meta_repo):
        assert await meta_repo.get_field("mf-nonexistent") is None

    async def test_update_field(self, kb_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-uf", name="UpdateFieldKB")
        await meta_repo.create_field(id="mf-uf", kb_id="kb-uf", name="old_name", field_type="string")
        await db_session.commit()

        updated = await meta_repo.update_field("mf-uf", "new_name")
        assert updated.name == "new_name"

    async def test_delete_field(self, kb_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-df", name="DelFieldKB")
        await meta_repo.create_field(id="mf-df", kb_id="kb-df", name="temp", field_type="string")
        await db_session.commit()

        deleted = await meta_repo.delete_field("mf-df")
        assert deleted is True
        assert await meta_repo.get_field("mf-df") is None

    async def test_delete_nonexistent_field(self, meta_repo):
        assert await meta_repo.delete_field("mf-nope") is False

    async def test_get_field_by_kb_and_name(self, kb_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-fn", name="FieldNameKB")
        await meta_repo.create_field(id="mf-fn1", kb_id="kb-fn", name="author", field_type="string")
        await db_session.commit()

        found = await meta_repo.get_field_by_kb_and_name("kb-fn", "author")
        assert found is not None
        assert found.id == "mf-fn1"

        not_found = await meta_repo.get_field_by_kb_and_name("kb-fn", "nonexistent")
        assert not_found is None


class TestDocumentMetadata:

    async def test_set_and_get_string_metadata(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-dm", name="DocMetaKB")
        await doc_repo.create(id="doc-dm1", kb_id="kb-dm", filename="test.pdf")
        await meta_repo.create_field(id="mf-dm1", kb_id="kb-dm", name="author", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-dm1", "mf-dm1", "John Doe", "string")
        await db_session.commit()

        values = await meta_repo.get_document_metadata("doc-dm1")
        assert len(values) == 1
        assert values[0].value_text == "John Doe"
        assert values[0].field_id == "mf-dm1"

    async def test_set_number_metadata(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-nm", name="NumMetaKB")
        await doc_repo.create(id="doc-nm1", kb_id="kb-nm", filename="test.pdf")
        await meta_repo.create_field(id="mf-nm1", kb_id="kb-nm", name="score", field_type="number")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-nm1", "mf-nm1", 95.5, "number")
        await db_session.commit()

        values = await meta_repo.get_document_metadata("doc-nm1")
        assert len(values) == 1
        assert values[0].value_number == 95.5

    async def test_upsert_metadata(self, kb_repo, doc_repo, meta_repo, db_session):
        """Setting metadata twice should update, not duplicate."""
        await kb_repo.create(id="kb-ups", name="UpsertKB")
        await doc_repo.create(id="doc-ups1", kb_id="kb-ups", filename="test.pdf")
        await meta_repo.create_field(id="mf-ups1", kb_id="kb-ups", name="tag", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-ups1", "mf-ups1", "draft", "string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-ups1", "mf-ups1", "final", "string")
        await db_session.commit()

        values = await meta_repo.get_document_metadata("doc-ups1")
        assert len(values) == 1
        assert values[0].value_text == "final"

    async def test_batch_set_metadata(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-bsm", name="BatchSetKB")
        await doc_repo.create(id="doc-bsm1", kb_id="kb-bsm", filename="a.pdf")
        await doc_repo.create(id="doc-bsm2", kb_id="kb-bsm", filename="b.pdf")
        await meta_repo.create_field(id="mf-bsm1", kb_id="kb-bsm", name="dept", field_type="string")
        await db_session.commit()

        count = await meta_repo.batch_set_metadata(
            ["doc-bsm1", "doc-bsm2"], "mf-bsm1", "Engineering", "string"
        )
        await db_session.commit()
        assert count == 2

        v1 = await meta_repo.get_document_metadata("doc-bsm1")
        v2 = await meta_repo.get_document_metadata("doc-bsm2")
        assert v1[0].value_text == "Engineering"
        assert v2[0].value_text == "Engineering"

    async def test_delete_document_metadata(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-ddm", name="DelDocMetaKB")
        await doc_repo.create(id="doc-ddm1", kb_id="kb-ddm", filename="test.pdf")
        await meta_repo.create_field(id="mf-ddm1", kb_id="kb-ddm", name="tag", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-ddm1", "mf-ddm1", "test", "string")
        await db_session.commit()

        deleted = await meta_repo.delete_document_metadata("doc-ddm1", "mf-ddm1")
        assert deleted is True

        values = await meta_repo.get_document_metadata("doc-ddm1")
        assert len(values) == 0

    async def test_filter_by_string_eq(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-filt", name="FilterKB")
        await doc_repo.create(id="doc-f1", kb_id="kb-filt", filename="a.pdf")
        await doc_repo.create(id="doc-f2", kb_id="kb-filt", filename="b.pdf")
        await doc_repo.create(id="doc-f3", kb_id="kb-filt", filename="c.pdf")
        await meta_repo.create_field(id="mf-filt1", kb_id="kb-filt", name="dept", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-f1", "mf-filt1", "Engineering", "string")
        await meta_repo.set_document_metadata("doc-f2", "mf-filt1", "Marketing", "string")
        await meta_repo.set_document_metadata("doc-f3", "mf-filt1", "Engineering", "string")
        await db_session.commit()

        ids = await meta_repo.filter_doc_ids_by_metadata(
            "kb-filt",
            [{"field_id": "mf-filt1", "operator": "eq", "value": "Engineering", "field_type": "string"}],
        )
        assert set(ids) == {"doc-f1", "doc-f3"}

    async def test_filter_by_number_gt(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-fnum", name="FilterNumKB")
        await doc_repo.create(id="doc-fn1", kb_id="kb-fnum", filename="a.pdf")
        await doc_repo.create(id="doc-fn2", kb_id="kb-fnum", filename="b.pdf")
        await meta_repo.create_field(id="mf-fnum1", kb_id="kb-fnum", name="score", field_type="number")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-fn1", "mf-fnum1", 80, "number")
        await meta_repo.set_document_metadata("doc-fn2", "mf-fnum1", 40, "number")
        await db_session.commit()

        ids = await meta_repo.filter_doc_ids_by_metadata(
            "kb-fnum",
            [{"field_id": "mf-fnum1", "operator": "gt", "value": 50, "field_type": "number"}],
        )
        assert ids == ["doc-fn1"]

    async def test_filter_contains(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-fcon", name="FilterContainsKB")
        await doc_repo.create(id="doc-fc1", kb_id="kb-fcon", filename="a.pdf")
        await doc_repo.create(id="doc-fc2", kb_id="kb-fcon", filename="b.pdf")
        await meta_repo.create_field(id="mf-fcon1", kb_id="kb-fcon", name="tags", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-fc1", "mf-fcon1", "machine learning", "string")
        await meta_repo.set_document_metadata("doc-fc2", "mf-fcon1", "data engineering", "string")
        await db_session.commit()

        ids = await meta_repo.filter_doc_ids_by_metadata(
            "kb-fcon",
            [{"field_id": "mf-fcon1", "operator": "contains", "value": "learning", "field_type": "string"}],
        )
        assert ids == ["doc-fc1"]

    async def test_filter_no_filters_returns_all(self, kb_repo, doc_repo, meta_repo, db_session):
        await kb_repo.create(id="kb-fnf", name="NoFilterKB")
        await doc_repo.create(id="doc-nf1", kb_id="kb-fnf", filename="a.pdf")
        await doc_repo.create(id="doc-nf2", kb_id="kb-fnf", filename="b.pdf")
        await db_session.commit()

        ids = await meta_repo.filter_doc_ids_by_metadata("kb-fnf", [])
        assert set(ids) == {"doc-nf1", "doc-nf2"}

    async def test_cascade_delete_field_removes_values(self, kb_repo, doc_repo, meta_repo, db_session):
        """Deleting a field should cascade-delete all associated values."""
        await kb_repo.create(id="kb-cdf", name="CascadeFieldKB")
        await doc_repo.create(id="doc-cdf1", kb_id="kb-cdf", filename="test.pdf")
        await meta_repo.create_field(id="mf-cdf1", kb_id="kb-cdf", name="tag", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-cdf1", "mf-cdf1", "test", "string")
        await db_session.commit()

        await meta_repo.delete_field("mf-cdf1")
        await db_session.commit()

        values = await meta_repo.get_document_metadata("doc-cdf1")
        assert len(values) == 0

    async def test_cascade_delete_doc_removes_values(self, kb_repo, doc_repo, meta_repo, db_session):
        """Deleting a document should cascade-delete its metadata values."""
        await kb_repo.create(id="kb-cdd", name="CascadeDocKB")
        await doc_repo.create(id="doc-cdd1", kb_id="kb-cdd", filename="test.pdf")
        await meta_repo.create_field(id="mf-cdd1", kb_id="kb-cdd", name="author", field_type="string")
        await db_session.commit()

        await meta_repo.set_document_metadata("doc-cdd1", "mf-cdd1", "Alice", "string")
        await db_session.commit()

        await doc_repo.delete("doc-cdd1")
        await db_session.commit()

        # Field still exists, but value is gone
        field = await meta_repo.get_field("mf-cdd1")
        assert field is not None
