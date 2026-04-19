from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime, timezone
import uuid

class MessageCreate(BaseModel):
    content: str
    document_ids: Optional[List[str]] = []

class Message(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    chat_id: str
    role: str  # "user" or "assistant"
    content: str
    sources: Optional[List[dict]] = []  # Source citations
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    sources: Optional[List[dict]] = []
    created_at: datetime

class ChatCreate(BaseModel):
    title: Optional[str] = "New Chat"
    document_ids: Optional[List[str]] = []

class ChatUpdate(BaseModel):
    title: Optional[str] = None
    document_ids: Optional[List[str]] = None

class Chat(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    title: str = "New Chat"
    document_ids: List[str] = []
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class ChatResponse(BaseModel):
    id: str
    title: str
    document_ids: List[str]
    created_at: datetime
    updated_at: datetime
    message_count: int = 0
