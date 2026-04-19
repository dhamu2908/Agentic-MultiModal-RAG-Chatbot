from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime, timezone
from enum import Enum
import uuid

class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class DocumentCreate(BaseModel):
    filename: str
    
class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    filename: str
    original_filename: str
    file_path: str
    file_size: int
    status: DocumentStatus = DocumentStatus.PENDING
    page_count: int = 0
    chunk_count: int = 0
    text_chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    caption_chunks: int = 0
    layout_chunks: int = 0
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class DocumentResponse(BaseModel):
    id: str
    filename: str
    original_filename: str
    file_size: int
    status: DocumentStatus
    page_count: int
    chunk_count: int
    text_chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    caption_chunks: int = 0
    layout_chunks: int = 0
    error_message: Optional[str] = None
    created_at: datetime
