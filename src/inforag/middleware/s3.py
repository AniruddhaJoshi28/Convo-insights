import boto3
import json
import asyncio
from datetime import datetime, timezone
from fastapi import HTTPException
from botocore.exceptions import ClientError 
from inforag.db.models import KnowledgebaseRow 
from inforag.db.repositories.document_repo import DocumentRepository
from inforag.models.knowledgebases import S3ConfigRequest
from inforag.models.documents import DocumentUploadResponse, DocumentStatus


class S3Connector:
 
    def __init__(self, config):
 
        if isinstance(config, str):
            config = json.loads(config)
 
        config = config or {}
 
        self.aws_access_key_id = config.get("aws_access_key_id")
        self.aws_secret_access_key = config.get("aws_secret_access_key")
        self.aws_region_name = config.get("aws_region_name")
        self.aws_session_token = config.get("aws_session_token")
        self.aws_bucket_name = config.get("aws_bucket_name")
        self.aws_bucket_name = config.get("aws_bucket_name")
        if not self.aws_bucket_name:
            raise ValueError("aws_bucket_name is missing in config")
 
        self.s3 = boto3.client(
            "s3",
            aws_access_key_id=self.aws_access_key_id,
            aws_secret_access_key=self.aws_secret_access_key,
            region_name=self.aws_region_name,
            aws_session_token=self.aws_session_token
        )
 
    def fetch_file_urls(self):
 
        urls = []
 
        paginator = self.s3.get_paginator("list_objects_v2")
 
        pages = paginator.paginate(
            Bucket=self.aws_bucket_name
        )
 
        for page in pages:
 
            for obj in page.get("Contents", []):
 
                key = obj["Key"]
 
                url = self.s3.generate_presigned_url(
                    "get_object",
                    Params={
                        "Bucket": self.aws_bucket_name,
                        "Key": key
                    },
                    ExpiresIn=3600
                )
 
                urls.append({
                    "key": key,
                    "url": url
                })
 
        return urls
 
    def get(self, key):
 
        response = self.s3.get_object(
            Bucket=self.aws_bucket_name,
            Key=key
        )
 
        return response["Body"].read()
    


async def process_s3_fetch(kb_id: str, config: S3ConfigRequest, mgr):
    
    async with mgr._get_session() as session:
      
        kb_row = await session.get(KnowledgebaseRow, kb_id)
        if not kb_row:
            raise HTTPException(status_code=404, detail=f"KB {kb_id} not found")

     
        kb_row.storage_type = "s3"
        kb_row.s3_config = config.model_dump()

       
        connector = S3Connector(
            config.aws_access_key_id,
            config.aws_secret_access_key,
            config.aws_region_name
        )
        
        try:
            file_data = await connector.fetch_file_urls(config.aws_bucket_name, config.prefix)
        except Exception as e:
           
            raise HTTPException(status_code=400, detail=f"S3 Fetch Failed: {str(e)}")

        
        repo = DocumentRepository(session)
        responses = []
        
        for file_info in file_data:
            doc_id = mgr._generate_doc_id(file_info["key"])
            new_doc = await repo.create(
                id=doc_id,
                kb_id=kb_id,
                filename=file_info["key"],
                file_path=file_info["url"],
                status="fetched" 
            )
            responses.append(new_doc)

       
        await session.commit()
        
        return responses