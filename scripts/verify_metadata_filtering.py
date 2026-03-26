
import asyncio
import os
import shutil
from pathlib import Path
from inforag.config import settings
from inforag.services.kb_manager import KnowledgebaseManager
from inforag.models.metadata import MetadataFieldCreateRequest

async def verify_metadata():
    # Setup
    test_kb_id = "test_meta_filter"
    working_dir = Path("./test_meta_filter_storage")
    if working_dir.exists():
        shutil.rmtree(working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)
    
    settings.working_dir = str(working_dir)
    settings.kb_storage_dir = str(working_dir / "kbs")
    settings.upload_dir = str(working_dir / "uploads")
    
    mgr = KnowledgebaseManager(settings)
    await mgr.initialize()
    
    # 1. Create KB
    kb = await mgr.create_kb(test_kb_id, "Test Meta Filter")
    
    # 2. Define allowed metadata field
    await mgr._metadata.create_metadata_field(kb, MetadataFieldCreateRequest(
        name="Finance",
        field_type="text",
        description="Test finance field"
    ))
    
    # 3. Create a document with a table (which triggered auto-extraction previously)
    content = """
# Financial Document
This is a test document.

| Finance | Author | Date |
|---------|--------|------|
| Approved| Admin  | 2024 |

Some other text here.
"""
    doc_path = Path("test_doc.md")
    doc_path.write_text(content)
    
    # 4. Upload and process
    print("Uploading document...")
    with open(doc_path, "rb") as f:
        upload_res = await mgr._docs.save_upload(kb, "test_doc.md", f.read())
    
    doc_id = upload_res["id"]
    print(f"Processing document {doc_id}...")
    await mgr._docs.process_document(kb, doc_id, upload_res["file_path"])
    
    # 5. Verify metadata in Qdrant (via internal access since we don't have a direct API for it easily)
    # Actually, we can check the _doc_metadata_map in the rag instance if it wasn't cleared, 
    # but it IS cleared after insert. 
    # So we check the Qdrant payload directly.
    
    print("Checking Qdrant payload...")
    # Get the Qdrant collection name
    collection_name = f"{test_kb_id}_chunks"
    
    # Use the internal rag instance's vector store client
    vdb = kb.rag.lightrag.chunks_vdb
    client = vdb._client
    
    # Scroll through points to find one
    res = client.scroll(collection_name=collection_name, limit=1)
    if not res[0]:
        print("Error: No chunks found in Qdrant!")
        return

    payload = res[0][0].payload
    metadata = payload.get("metadata")
    
    print(f"Extraction result in Qdrant: {metadata}")
    
    # Verification assertions
    assert isinstance(metadata, list), "Metadata should be a list"
    assert len(metadata) > 0, "Metadata list should not be empty"
    
    # Check if only "Finance" is present
    field_names = [m["field_name"] for m in metadata]
    print(f"Fields found: {field_names}")
    
    assert "Finance" in field_names, "'Finance' should be in metadata"
    assert "Author" not in field_names, "'Author' should have been filtered out"
    assert "Date" not in field_names, "'Date' should have been filtered out"
    
    print("SUCCESS: Metadata filtered and formatted correctly!")
    
    # Cleanup
    if doc_path.exists():
        os.remove(doc_path)
    # shutil.rmtree(working_dir)

if __name__ == "__main__":
    asyncio.run(verify_metadata())
