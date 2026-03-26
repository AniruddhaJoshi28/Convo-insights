import io
import os
import zipfile
import tarfile
import gzip
from fastapi import HTTPException
from typing import List, Tuple

def extract_archive_contents(filename: str, content: bytes) -> List[Tuple[str, bytes]]:
    """
    Business logic to handle decompression and filtering of archive members.
    """
    filename_lower = filename.lower()
    extracted_files: List[Tuple[str, bytes]] = []

    try:
        # ---------------- ZIP ----------------
        if filename_lower.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                for name in z.namelist():
                    if name.endswith("/") or os.path.basename(name).startswith("."):
                        continue
                    extracted_files.append((name, z.read(name)))

        # ---------------- TAR / TAR.GZ ----------------
        elif filename_lower.endswith(".tar") or filename_lower.endswith(".tar.gz"):
            mode = "r:gz" if filename_lower.endswith(".tar.gz") else "r:"
            with tarfile.open(fileobj=io.BytesIO(content), mode=mode) as t:
                for member in t.getmembers():
                    if member.isfile() and not os.path.basename(member.name).startswith("."):
                        extracted = t.extractfile(member)
                        if extracted:
                            extracted_files.append((member.name, extracted.read()))

        # ---------------- GZ ----------------
        elif filename_lower.endswith(".gz"):
            decompressed = gzip.decompress(content)
            original_name = os.path.splitext(filename)[0]
            if not os.path.basename(original_name).startswith("."):
                extracted_files.append((original_name, decompressed))
        else:
            raise HTTPException(status_code=400, detail="Unsupported compressed file type.")

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to extract compressed file.")

    if not extracted_files:
        raise HTTPException(status_code=400, detail="No valid files found in archive.")
        
    return extracted_files