import os
import boto3
from pathlib import Path
from typing import Protocol

class BlobStorageProvider(Protocol):
    async def save(self, key: str, data: bytes) -> str: ...
    async def get_path(self, key: str) -> str: ...
    async def delete(self, key: str): ...

class S3StorageProvider:
    def __init__(self, bucket: str, region: str):
        self.s3 = boto3.client("s3", region_name=region)
        self.bucket = bucket

    async def save(self, key: str, data: bytes) -> str:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        return f"s3://{self.bucket}/{key}"

    async def get_path(self, key: str) -> str:
        # For parsers that need a local file, we download to /tmp
        local_tmp = Path(f"/tmp/{key.replace('/', '_')}")
        local_tmp.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, key, str(local_tmp))
        return str(local_tmp)

class LocalStorageProvider:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir

    async def save(self, key: str, data: bytes) -> str:
        path = self.root_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)