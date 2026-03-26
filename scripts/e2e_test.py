"""End-to-end API test for InfoRAG — runs against a live server on localhost:8000."""

import json
import sys
import time

import requests

BASE = "http://localhost:8000/api/v1"
PASS = 0
FAIL = 0
TOTAL = 0


def check(desc: str, expected_code: int, resp: requests.Response):
    global PASS, FAIL, TOTAL
    TOTAL += 1
    if resp.status_code == expected_code:
        PASS += 1
        print(f"  PASS: {desc} (HTTP {resp.status_code})")
    else:
        FAIL += 1
        print(f"  FAIL: {desc} (expected {expected_code}, got {resp.status_code})")
        print(f"    Body: {resp.text[:200]}")


def jget(resp, key=None):
    """Extract a value from JSON response."""
    data = resp.json()
    if key:
        return data[key]
    return data


def main():
    global PASS, FAIL, TOTAL

    print("=" * 50)
    print("  InfoRAG E2E API Test Suite")
    print("=" * 50)

    # ---- Health & Config ----
    print("\n--- Health & Config ---")

    r = requests.get(f"{BASE}/health")
    check("GET /health", 200, r)

    r = requests.get(f"{BASE}/health/ready")
    check("GET /health/ready", 200, r)

    r = requests.get(f"{BASE}/config")
    check("GET /config", 200, r)

    r = requests.get(f"{BASE}/config/parsers")
    check("GET /config/parsers", 200, r)

    r = requests.get(f"{BASE}/config/vector-backends")
    check("GET /config/vector-backends", 200, r)

    # ---- KB CRUD ----
    print("\n--- KB CRUD ---")

    r = requests.post(f"{BASE}/knowledgebases", json={"name": "e2e-test-kb", "description": "E2E test"})
    check("POST /knowledgebases (create)", 201, r)
    KB_ID = jget(r, "id")
    print(f"    KB_ID={KB_ID}")

    r = requests.get(f"{BASE}/knowledgebases")
    check("GET /knowledgebases (list)", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}")
    check("GET /knowledgebases/{{id}}", 200, r)

    r = requests.patch(f"{BASE}/knowledgebases/{KB_ID}", json={"name": "e2e-test-kb-updated"})
    check("PATCH /knowledgebases/{{id}} (rename)", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/stats")
    check("GET /knowledgebases/{{id}}/stats", 200, r)

    r = requests.post(f"{BASE}/knowledgebases", json={"name": "e2e-test-kb-updated"})
    check("POST /knowledgebases (dup name 409)", 409, r)

    r = requests.get(f"{BASE}/knowledgebases/kb-nonexistent")
    check("GET /knowledgebases/nonexistent 404", 404, r)

    # ---- Metadata Fields ----
    print("\n--- Metadata Fields ---")

    r = requests.post(f"{BASE}/knowledgebases/{KB_ID}/metadata", json={"name": "author", "field_type": "string"})
    check("POST metadata field (string)", 201, r)
    FIELD_ID = jget(r, "id")
    print(f"    FIELD_ID={FIELD_ID}")

    r = requests.post(f"{BASE}/knowledgebases/{KB_ID}/metadata", json={"name": "year", "field_type": "number"})
    check("POST metadata field (number)", 201, r)
    FIELD_ID2 = jget(r, "id")

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/metadata")
    check("GET metadata fields (list)", 200, r)
    print(f"    Fields count: {len(r.json().get('fields', r.json()))}")

    r = requests.patch(f"{BASE}/knowledgebases/{KB_ID}/metadata/{FIELD_ID}", json={"name": "writer"})
    check("PATCH metadata field (rename)", 200, r)

    r = requests.post(f"{BASE}/knowledgebases/{KB_ID}/metadata", json={"name": "writer", "field_type": "string"})
    check("POST metadata field (dup 409)", 409, r)

    # ---- Document Upload ----
    print("\n--- Document Upload & Management ---")

    with open("test_sample2.pdf", "rb") as f:
        r = requests.post(f"{BASE}/knowledgebases/{KB_ID}/documents", files={"file": ("test_sample2.pdf", f)})
    check("POST upload PDF", 201, r)
    DOC_ID = jget(r, "id")
    print(f"    DOC_ID={DOC_ID}")

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/documents")
    check("GET documents (list)", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}")
    check("GET document detail", 200, r)

    # Set document metadata
    r = requests.put(
        f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}/metadata",
        json={"metadata": [
            {"field_id": FIELD_ID, "value": "John Doe"},
            {"field_id": FIELD_ID2, "value": 2024},
        ]},
    )
    check("PUT document metadata", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}/metadata")
    check("GET document metadata", 200, r)
    meta = r.json().get("metadata", [])
    print(f"    Metadata: {[(m['field_name'], m['value']) for m in meta]}")

    # Update document
    r = requests.patch(f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}", json={"enabled": False})
    check("PATCH document (disable)", 200, r)

    # ---- Batch Upload ----
    print("\n--- Batch Upload ---")

    r = requests.post(
        f"{BASE}/knowledgebases/{KB_ID}/batches",
        files=[
            ("files", ("batch_test1.txt", b"Batch test doc 1 content.", "text/plain")),
            ("files", ("batch_test2.txt", b"Batch test doc 2 content.", "text/plain")),
        ],
    )
    check("POST batch upload", 201, r)
    BATCH_ID = jget(r, "batch_id")
    print(f"    BATCH_ID={BATCH_ID}")

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/batches")
    check("GET batches (list)", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/batches/{BATCH_ID}")
    check("GET batch detail", 200, r)

    # ---- Bulk Actions ----
    print("\n--- Bulk Actions ---")

    r = requests.post(
        f"{BASE}/knowledgebases/{KB_ID}/documents/bulk",
        json={"document_ids": [DOC_ID], "action": "enable"},
    )
    check("POST bulk enable", 200, r)

    # ---- Batch Metadata ----
    print("\n--- Batch Metadata ---")

    r = requests.post(
        f"{BASE}/knowledgebases/{KB_ID}/documents/metadata",
        json={"document_ids": [DOC_ID], "metadata": [{"field_id": FIELD_ID, "value": "Jane Doe"}]},
    )
    check("POST batch set metadata", 200, r)

    # ---- Document Processing ----
    print("\n--- Document Processing (HybridParser + RAG) ---")

    r = requests.post(f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}/process")
    check("POST process document (202)", 202, r)

    print("    Polling status (max 300s)...")
    final_status = "processing"
    for i in range(1, 101):
        time.sleep(3)
        r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}")
        data = r.json()
        status = data.get("status", "unknown")
        if status in ("ready", "failed"):
            final_status = status
            error = data.get("error_message", "")
            print(f"    Final status after {i * 3}s: {status}")
            if error:
                print(f"    Error: {str(error)[:300]}")
            break
        if i % 10 == 0:
            print(f"    Still processing after {i * 3}s...")

    TOTAL += 1
    if final_status == "ready":
        PASS += 1
        print("  PASS: Document processed to ready")
    elif final_status == "failed":
        FAIL += 1
        print("  FAIL: Document processing failed (expected if no LLM_API_KEY)")
    else:
        FAIL += 1
        print("  FAIL: Document still processing (timeout)")

    # ---- KB Knowledge Graph ----
    print("\n--- KB Knowledge Graph ---")

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/graph/stats")
    check("GET /knowledgebases/{{id}}/graph/stats", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/graph")
    check("GET /knowledgebases/{{id}}/graph (full)", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/graph/labels")
    check("GET /knowledgebases/{{id}}/graph/labels", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{KB_ID}/graph/labels/popular")
    check("GET /knowledgebases/{{id}}/graph/labels/popular", 200, r)

    # ---- Cleanup ----
    print("\n--- Cleanup ---")

    # Test delete KB
    r = requests.post(f"{BASE}/knowledgebases", json={"name": "delete-me", "description": "temp"})
    check("POST create temp KB", 201, r)
    DEL_KB = jget(r, "id")

    r = requests.delete(f"{BASE}/knowledgebases/{DEL_KB}")
    check("DELETE KB", 200, r)

    r = requests.get(f"{BASE}/knowledgebases/{DEL_KB}")
    check("GET deleted KB 404", 404, r)

    # Delete metadata field
    r = requests.delete(f"{BASE}/knowledgebases/{KB_ID}/metadata/{FIELD_ID2}")
    check("DELETE metadata field", 200, r)

    # Delete document
    r = requests.delete(f"{BASE}/knowledgebases/{KB_ID}/documents/{DOC_ID}")
    check("DELETE document", 200, r)

    # Delete main KB
    r = requests.delete(f"{BASE}/knowledgebases/{KB_ID}")
    check("DELETE main KB", 200, r)

    # ---- Summary ----
    print()
    print("=" * 50)
    if FAIL == 0:
        print(f"  ALL PASSED: {PASS}/{TOTAL} tests")
    else:
        print(f"  RESULTS: {PASS}/{TOTAL} passed, {FAIL} failed")
    print("=" * 50)

    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
