import pytest
import io
import zipfile
import tarfile
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport
from datetime import datetime, timezone
from pathlib import Path
from fastapi import HTTPException

from inforag.main import app
from inforag.dependencies import get_kb_manager, verify_api_key
from inforag.middleware.s3 import process_s3_fetch
from inforag.models.knowledgebases import S3ConfigRequest

@pytest.mark.asyncio
async def test_ingestion_features():
    mock_mgr = MagicMock()
    mock_mgr.save_upload = AsyncMock(return_value={
        "id": "doc_123",
        "filename": "test.txt",
        "size_bytes": 100,
        "created_at": "2026-03-25T00:00:00Z"
    })
    mock_kb = MagicMock()
    mock_mgr.get_kb.return_value = mock_kb
    mock_mgr._generate_doc_id.return_value = "s3_doc_456"
    mock_session = AsyncMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_session.get.return_value = MagicMock()

    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-secret-key"

    kb_id = "test-kb"
    base_route = f"/api/v1/knowledgebases/{kb_id}"

    with patch("inforag.middleware.s3.S3Connector") as mock_s3_class, \
         patch("inforag.middleware.s3.DocumentRepository") as mock_repo_class:
        mock_instance = mock_s3_class.return_value
        mock_instance.fetch_file_urls = AsyncMock(return_value=[
            {"key": "cloud_file.pdf", "url": "https://s3.amazonaws.com/bucket/cloud_file.pdf"}
        ])
        mock_repo_class.return_value.create = AsyncMock(return_value={
                    "id": "s3_doc_456",
                    "filename": "cloud_file.pdf",
                    "content_type": "application/pdf",
                    "status": "fetched",
                    "parser": "default",
                    "metadata": {},
                    "size_bytes": 1024,
                    "created_at": "2026-03-25T00:00:00Z"
                })

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            res_upload = await ac.post(
                f"{base_route}/documents",
                files={"file": ("hello.txt", b"plain text content", "text/plain")}
            )
            assert res_upload.status_code == 201

            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w") as zf:
                zf.writestr("extracted_inner.txt", b"content inside zip")
            
            res_zip = await ac.post(
                f"{base_route}/documents/zip",
                files={"file": ("archive.zip", zip_buffer.getvalue(), "application/zip")}
            )
            assert res_zip.status_code == 201

            s3_payload = {
                "aws_access_key_id": "fake_id",
                "aws_secret_access_key": "fake_secret",
                "aws_region_name": "us-east-1",
                "aws_bucket_name": "my-test-bucket"
            }
            res_fetch = await ac.post(f"{base_route}/Fetch_files", json=s3_payload)
            assert res_fetch.status_code == 201
            assert res_fetch.json()[0]["filename"] == "cloud_file.pdf"

    app.dependency_overrides.clear()
    # Tests standard file upload, zip extraction, and S3 file fetching via the API endpoints.

@pytest.mark.asyncio
async def test_zip_upload_sad_path():
    mock_mgr = MagicMock()
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/documents/zip"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        corrupt_data = b"this is not a zip file at all"
        res = await ac.post(
            url,
            files={"file": ("bad_archive.zip", corrupt_data, "application/zip")}
        )
        assert res.status_code == 400
        assert res.json()["detail"] == "Failed to extract compressed file."

    app.dependency_overrides.clear()
    # Verifies that uploading a non-zip file to the zip endpoint returns a 400 error.

@pytest.mark.asyncio
async def test_zip_upload_empty_archive():
    mock_mgr = MagicMock()
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/documents/zip"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zf:
            pass 
        
        res = await ac.post(
            url,
            files={"file": ("empty.zip", zip_buffer.getvalue(), "application/zip")}
        )
        assert res.status_code == 400
        # Check either detail or the expected logic
        assert "No valid files found" in res.json()["detail"]

    app.dependency_overrides.clear()
    # Ensures that an empty zip archive triggers a 400 error indicating no files were found.

@pytest.mark.asyncio
async def test_zip_upload_nested_folders():
    mock_mgr = MagicMock()
    mock_mgr.save_upload = AsyncMock(return_value={
        "id": "doc-123",
        "filename": "nested_file.txt",
        "size_bytes": 100,
        "created_at": datetime.now(timezone.utc)
    })
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/documents/zip"

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        zf.writestr("documents/", "") 
        zf.writestr("documents/nested_file.txt", b"content of nested file")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        res = await ac.post(
            url,
            files={"file": ("nested.zip", zip_buffer.getvalue(), "application/zip")}
        )

    assert res.status_code == 201
    data = res.json()
    assert len(data) == 1
    assert "nested_file.txt" in data[0]["filename"]
    mock_mgr.save_upload.assert_called_once()
    app.dependency_overrides.clear()
    # Validates that files inside nested folders within a zip are correctly identified and processed.

@pytest.mark.asyncio
async def test_tar_upload_with_hidden_files():
    mock_mgr = MagicMock()
    mock_mgr.save_upload = AsyncMock(return_value={
        "id": "tar-doc-1",
        "filename": "valid_data.txt",
        "size_bytes": 50,
        "created_at": datetime.now(timezone.utc)
    })
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/documents/zip"

    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
        content = b"This is valid content."
        info = tarfile.TarInfo(name="valid_data.txt")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))

        hidden_content = b"garbage"
        hidden_info = tarfile.TarInfo(name=".DS_Store")
        hidden_info.size = len(hidden_content)
        tar.addfile(hidden_info, io.BytesIO(hidden_content))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        res = await ac.post(
            url,
            files={"file": ("archive.tar.gz", tar_buffer.getvalue(), "application/gzip")}
        )

    assert res.status_code == 201
    data = res.json()
    assert len(data) == 1
    assert data[0]["filename"] == "valid_data.txt"
    app.dependency_overrides.clear()
    # Checks that tar.gz uploads work and that hidden system files like .DS_Store are ignored.

@pytest.mark.asyncio
async def test_zip_upload_format_mismatch():
    mock_mgr = MagicMock()
    mock_kb = MagicMock()
    mock_mgr.get_kb.return_value = mock_kb
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/documents/zip"

    fake_zip_content = b"This is just a text string, not a valid PK-header ZIP."
    files = {"file": ("fake.zip", fake_zip_content, "application/zip")}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post(url, files=files)

    assert response.status_code == 400
    assert response.json()["detail"] == "Failed to extract compressed file."
    app.dependency_overrides.clear()
    # Verifies that files with a .zip extension but invalid internal headers are rejected.

@pytest.mark.asyncio
async def test_s3_fetch_access_denied():
    mock_mgr = MagicMock()
    mock_session = AsyncMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_session.get.return_value = MagicMock()
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/Fetch_files"

    with patch("inforag.middleware.s3.S3Connector") as mock_s3_class:
        mock_instance = mock_s3_class.return_value
        from botocore.exceptions import ClientError
        error_response = {'Error': {'Code': 'AccessDenied', 'Message': 'Access Denied'}}
        mock_instance.fetch_file_urls = AsyncMock(side_effect=ClientError(error_response, 'ListObjectsV2'))

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            s3_payload = {
                "aws_access_key_id": "bad",
                "aws_secret_access_key": "bad",
                "aws_region_name": "us-east-1",
                "aws_bucket_name": "private"
            }
            res = await ac.post(url, json=s3_payload)
            assert res.status_code == 400
            assert "Access Denied" in res.json()["detail"]

    app.dependency_overrides.clear()
    # Tests that S3 AccessDenied errors are caught and returned as 400 Bad Request to the user.

@pytest.mark.asyncio
async def test_s3_fetch_no_files_found():
    mock_mgr = MagicMock()
    mock_session = AsyncMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_session.get.return_value = MagicMock()
    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/Fetch_files"

    with patch("inforag.middleware.s3.S3Connector") as mock_s3_class:
        mock_instance = mock_s3_class.return_value
        mock_instance.fetch_file_urls = AsyncMock(return_value=[]) 

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            s3_payload = {
                "aws_access_key_id": "id",
                "aws_secret_access_key": "secret",
                "aws_region_name": "us-east-1",
                "aws_bucket_name": "empty-bucket"
            }
            res = await ac.post(url, json=s3_payload)
            assert res.status_code == 201
            assert res.json() == []

    app.dependency_overrides.clear()
    # Confirms that fetching from an empty S3 bucket returns an empty list without error.

@pytest.mark.asyncio
async def test_s3_fetch_atomic_rollback():
    mock_mgr = MagicMock()
    mock_session = AsyncMock()
    mock_session.get.return_value = MagicMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_mgr._generate_doc_id.return_value = "test-doc-id"

    app.dependency_overrides[get_kb_manager] = lambda: mock_mgr
    app.dependency_overrides[verify_api_key] = lambda: "test-token"

    async def async_success(*args, **kwargs):
        return {"id": "1"}

    kb_id = "test-kb"
    url = f"/api/v1/knowledgebases/{kb_id}/Fetch_files"

    with patch("inforag.middleware.s3.S3Connector") as mock_s3_class, \
         patch("inforag.middleware.s3.DocumentRepository") as mock_repo_class:

        mock_instance = mock_s3_class.return_value
        mock_instance.fetch_file_urls = AsyncMock(return_value=[
            {"key": "file1.txt", "url": "http://s3/file1.txt"},
            {"key": "fail_here.txt", "url": "http://s3/fail.txt"}
        ])

        mock_repo = mock_repo_class.return_value
        mock_repo.create.side_effect = [async_success(), Exception("Database Crash!")]

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            s3_payload = {"aws_access_key_id": "t", "aws_secret_access_key": "t", "aws_region_name": "u", "aws_bucket_name": "b"}
            
            with pytest.raises(Exception, match="Database Crash!"):
                await ac.post(url, json=s3_payload)

    # Verification: If the exception bubbles up, commit should not have been called.
    assert not mock_session.commit.called
    app.dependency_overrides.clear()
    # Ensures that if a database error occurs during document creation, the transaction is not committed.

@pytest.mark.asyncio
async def test_process_s3_fetch_success():
    kb_id = "test_kb_123"
    mock_config = MagicMock()
    mock_config.model_dump.return_value = {"bucket": "test-bucket", "prefix": "docs/"}
    mock_urls = [{"key": "file1.txt", "url": "https://s3.link/file1.txt"}]
    mock_mgr = MagicMock()
    mock_session = AsyncMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_kb_row = MagicMock()
    mock_session.get.return_value = mock_kb_row
    mock_mgr._generate_doc_id.side_effect = lambda filename: f"id_{filename}"

    with patch("inforag.middleware.s3.S3Connector") as MockConnector, \
         patch("inforag.middleware.s3.DocumentRepository") as MockRepo:
        MockConnector.return_value.fetch_file_urls = AsyncMock(return_value=mock_urls)
        repo_instance = MockRepo.return_value
        repo_instance.create = AsyncMock(return_value={"filename": "file1.txt"})

        responses = await process_s3_fetch(kb_id, mock_config, mock_mgr)

        assert len(responses) == 1
        fname = responses[0].filename if hasattr(responses[0], 'filename') else responses[0]["filename"]
        assert fname == "file1.txt"
        assert mock_session.commit.call_count == 1
        assert mock_kb_row.storage_type == "s3"
    # Unit test for the s3 middleware function to verify successful configuration update and document mapping.

@pytest.mark.asyncio
async def test_process_s3_fetch_not_found():
    kb_id = "invalid_id"
    mock_config = MagicMock()
    mock_mgr = MagicMock()
    mock_session = AsyncMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_session.get.return_value = None 

    with pytest.raises(HTTPException) as excinfo:
        await process_s3_fetch(kb_id, mock_config, mock_mgr)
    
    assert excinfo.value.status_code == 404
    # Unit test for the s3 middleware to ensure it raises a 404 if the requested knowledgebase does not exist.

@pytest.mark.asyncio
async def test_process_s3_fetch_internal_logic():
    mock_mgr = MagicMock()
    mock_session = AsyncMock()
    mock_mgr._get_session.return_value.__aenter__.return_value = mock_session
    mock_mgr._generate_doc_id.return_value = "test-doc-id-123"
    
    mock_session.get = AsyncMock(return_value=MagicMock(kb_id="kb_123"))
    
    with patch("inforag.middleware.s3.S3Connector") as MockS3Class, \
         patch("inforag.middleware.s3.DocumentRepository") as MockRepoClass:
        
        mock_s3_inst = MockS3Class.return_value
        mock_s3_inst.fetch_file_urls = AsyncMock(return_value=[
            {"key": "test_file.txt", "url": "http://s3/test_file.txt"}
        ])
        
        mock_repo_inst = MockRepoClass.return_value
        mock_repo_inst.create = AsyncMock(return_value={"filename": "test_file.txt"})

        config = S3ConfigRequest(
            aws_access_key_id="access",
            aws_secret_access_key="secret",
            aws_region_name="us-east-1",
            aws_bucket_name="my-bucket"
        )

        results = await process_s3_fetch("kb_123", config, mock_mgr)

        assert len(results) == 1
        fname = results[0].filename if hasattr(results[0], 'filename') else results[0]["filename"]
        assert fname == "test_file.txt"
        mock_repo_inst.create.assert_called_once()
    # Internal logic test verifying that S3 documents are correctly mapped to repository creation calls.