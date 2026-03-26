"""Tests for image serving endpoint."""

from pathlib import Path


class TestImageServing:
    def test_serve_existing_image(self, client, test_settings):
        """Create a fake image file and verify it can be served."""
        img_dir = Path(test_settings.parser_output_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        img_path = img_dir / "chart.png"
        img_path.write_bytes(b"\x89PNG fake image data")

        resp = client.get("/api/v1/images/doc-test/chart.png")
        assert resp.status_code == 200

    def test_serve_nonexistent_image_returns_404(self, client):
        resp = client.get("/api/v1/images/doc-test/nonexistent.png")
        assert resp.status_code == 404
        data = resp.json()
        assert data["error"]["code"] == "IMAGE_NOT_FOUND"

    def test_serve_invalid_extension_returns_400(self, client):
        resp = client.get("/api/v1/images/doc-test/malware.exe")
        assert resp.status_code == 400
        data = resp.json()
        assert data["error"]["code"] == "INVALID_IMAGE_TYPE"

    def test_serve_image_from_upload_dir(self, client, test_settings):
        """Image found in upload directory."""
        doc_id = "doc-imgtest"
        img_dir = Path(test_settings.upload_dir) / doc_id
        img_dir.mkdir(parents=True, exist_ok=True)
        (img_dir / "photo.jpg").write_bytes(b"\xff\xd8\xff fake jpeg")

        resp = client.get(f"/api/v1/images/{doc_id}/photo.jpg")
        assert resp.status_code == 200
