"""SQLAlchemy ORM models for InfoRAG metadata.

All enums are stored as VARCHAR strings (no native_enum) for cross-DB portability.
"""

from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    JSON
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""

    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgebaseRow(Base):
    """A knowledgebase — InfoRAG's top-level organizational unit."""

    __tablename__ = "knowledgebases"

    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(String(2000), default="", server_default="")
    storage_type: Mapped[str] = mapped_column(String(20))   
    status: Mapped[str] = mapped_column(String(20), default="active", server_default="active")
    graph_enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=sa.text("1")
    )

    # Per-KB model overrides (NULL = use global env defaults)
    llm_model: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)
    llm_api_base: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    llm_api_key: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    embedding_model: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)
    embedding_api_base: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    embedding_api_key: Mapped[str | None] = mapped_column(String(500), nullable=True, default=None)
    embedding_dimensions: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    embedding_max_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Relationships
    documents: Mapped[list["DocumentRow"]] = relationship(
        back_populates="knowledgebase", cascade="all, delete-orphan"
    )
    batches: Mapped[list["BatchRow"]] = relationship(
        back_populates="knowledgebase", cascade="all, delete-orphan"
    )
    metadata_fields: Mapped[list["MetadataFieldRow"]] = relationship(
        back_populates="knowledgebase", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<KnowledgebaseRow id={self.id!r} name={self.name!r}>"


class DocumentRow(Base):
    """A document within a knowledgebase."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_kb_status", "kb_id", "status"),
        Index("ix_documents_kb_enabled", "kb_id", "enabled"),
    )

    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    kb_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("knowledgebases.id", ondelete="CASCADE"), nullable=False
    )
    batch_id: Mapped[str | None] = mapped_column(
        String(50), ForeignKey("batches.id", ondelete="SET NULL"), nullable=True
    )
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    storage_type: Mapped[str] = mapped_column(String(20), nullable=False, default="local")
    file_path: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    status: Mapped[str] = mapped_column(String(20), default="uploaded", server_default="uploaded")
    parser: Mapped[str] = mapped_column(String(50), default="text", server_default="text")
    content_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunks_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    word_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    retrieval_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=sa.text("1")
    )
    chunking_mode: Mapped[str] = mapped_column(
        String(50), default="general", server_default="general"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    # Relationships
    knowledgebase: Mapped["KnowledgebaseRow"] = relationship(back_populates="documents")
    metadata_values: Mapped[list["DocumentMetadataRow"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<DocumentRow id={self.id!r} kb_id={self.kb_id!r} status={self.status!r}>"


class BatchRow(Base):
    """A batch upload job within a knowledgebase."""

    __tablename__ = "batches"
    __table_args__ = (
        Index("ix_batches_kb_id", "kb_id"),
    )

    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    kb_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("knowledgebases.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), default="uploaded", server_default="uploaded")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Relationships
    knowledgebase: Mapped["KnowledgebaseRow"] = relationship(back_populates="batches")
    documents: Mapped[list["DocumentRow"]] = relationship(
        foreign_keys=[DocumentRow.batch_id], backref="batch"
    )
    failures: Mapped[list["BatchFailureRow"]] = relationship(
        back_populates="batch_rel", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<BatchRow id={self.id!r} kb_id={self.kb_id!r} status={self.status!r}>"


class BatchFailureRow(Base):
    """A file that failed during batch upload (before processing)."""

    __tablename__ = "batch_failures"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("batches.id", ondelete="CASCADE"), nullable=False
    )
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    error: Mapped[str] = mapped_column(Text, nullable=False)

    # Relationships
    batch_rel: Mapped["BatchRow"] = relationship(back_populates="failures")

    def __repr__(self) -> str:
        return f"<BatchFailureRow batch_id={self.batch_id!r} filename={self.filename!r}>"


class MetadataFieldRow(Base):
    """A custom metadata field definition scoped to a knowledgebase."""

    __tablename__ = "metadata_fields"
    __table_args__ = (
        Index("ix_metadata_fields_kb_id", "kb_id"),
        UniqueConstraint("kb_id", "name", name="uq_metadata_fields_kb_name"),
    )

    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    kb_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("knowledgebases.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    field_type: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    # Relationships
    knowledgebase: Mapped["KnowledgebaseRow"] = relationship(back_populates="metadata_fields")
    values: Mapped[list["DocumentMetadataRow"]] = relationship(
        back_populates="field", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<MetadataFieldRow id={self.id!r} name={self.name!r} type={self.field_type!r}>"


class DocumentMetadataRow(Base):
    """A metadata value assigned to a document for a specific field."""

    __tablename__ = "document_metadata"
    __table_args__ = (
        UniqueConstraint("doc_id", "field_id", name="uq_doc_metadata_doc_field"),
        Index("ix_doc_metadata_field_text", "field_id", "value_text"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    field_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("metadata_fields.id", ondelete="CASCADE"), nullable=False
    )
    value_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    value_number: Mapped[float | None] = mapped_column(Float, nullable=True)
    value_date: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Relationships
    document: Mapped["DocumentRow"] = relationship(back_populates="metadata_values")
    field: Mapped["MetadataFieldRow"] = relationship(back_populates="values")

    def __repr__(self) -> str:
        return f"<DocumentMetadataRow doc={self.doc_id!r} field={self.field_id!r}>"
