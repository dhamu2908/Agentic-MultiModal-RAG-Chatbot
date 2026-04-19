from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, BackgroundTasks
from models.document import Document, DocumentResponse, DocumentStatus
from routes.auth import get_current_user
from services.pdf_processor import process_pdf_document
from datetime import datetime, timezone
from typing import List
import os
import uuid
import aiofiles
from pathlib import Path

router = APIRouter()

ROOT_DIR = Path(__file__).parent.parent
UPLOADS_DIR = ROOT_DIR / "uploads"

def get_db():
    from server import db
    return db

@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    db = get_db()
    
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    # Generate unique filename
    file_id = str(uuid.uuid4())
    safe_filename = f"{file_id}.pdf"
    user_dir = UPLOADS_DIR / current_user["id"]
    user_dir.mkdir(parents=True, exist_ok=True)
    file_path = user_dir / safe_filename
    
    # Save file
    content = await file.read()
    file_size = len(content)
    
    async with aiofiles.open(file_path, 'wb') as f:
        await f.write(content)
    
    # Create document record
    doc = Document(
        id=file_id,
        user_id=current_user["id"],
        filename=safe_filename,
        original_filename=file.filename,
        file_path=str(file_path),
        file_size=file_size,
        status=DocumentStatus.PENDING
    )
    
    doc_dict = doc.model_dump()
    doc_dict['created_at'] = doc_dict['created_at'].isoformat()
    doc_dict['updated_at'] = doc_dict['updated_at'].isoformat()
    
    await db.documents.insert_one(doc_dict)
    
    # Process document in background
    background_tasks.add_task(process_pdf_document, file_id, str(file_path), current_user["id"])
    
    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        original_filename=doc.original_filename,
        file_size=doc.file_size,
        status=doc.status,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at
    )

@router.get("/", response_model=List[DocumentResponse])
async def list_documents(current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    documents = await db.documents.find(
        {"user_id": current_user["id"]},
        {"_id": 0}
    ).sort("created_at", -1).to_list(100)
    
    result = []
    for doc in documents:
        created_at = doc.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        
        result.append(DocumentResponse(
            id=doc["id"],
            filename=doc["filename"],
            original_filename=doc["original_filename"],
            file_size=doc["file_size"],
            status=doc["status"],
            page_count=doc.get("page_count", 0),
            chunk_count=doc.get("chunk_count", 0),
            text_chunks=doc.get("text_chunks", 0),
            table_chunks=doc.get("table_chunks", 0),
            image_chunks=doc.get("image_chunks", 0),
            caption_chunks=doc.get("caption_chunks", 0),
            layout_chunks=doc.get("layout_chunks", 0),
            error_message=doc.get("error_message"),
            created_at=created_at
        ))
    
    return result

@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    doc = await db.documents.find_one(
        {"id": document_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    created_at = doc.get("created_at")
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    
    return DocumentResponse(
        id=doc["id"],
        filename=doc["filename"],
        original_filename=doc["original_filename"],
        file_size=doc["file_size"],
        status=doc["status"],
        page_count=doc.get("page_count", 0),
        chunk_count=doc.get("chunk_count", 0),
        text_chunks=doc.get("text_chunks", 0),
        table_chunks=doc.get("table_chunks", 0),
        image_chunks=doc.get("image_chunks", 0),
        caption_chunks=doc.get("caption_chunks", 0),
        layout_chunks=doc.get("layout_chunks", 0),
        error_message=doc.get("error_message"),
        created_at=created_at
    )

@router.delete("/{document_id}")
async def delete_document(document_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Find document
    doc = await db.documents.find_one(
        {"id": document_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete file
    file_path = Path(doc["file_path"])
    if file_path.exists():
        file_path.unlink()
    
    # Delete from database
    await db.documents.delete_one({"id": document_id})
    
    # Delete from vector store
    from services.vector_store import delete_document_vectors
    await delete_document_vectors(document_id, current_user["id"])
    
    # Remove document from all chats
    await db.chats.update_many(
        {"user_id": current_user["id"]},
        {"$pull": {"document_ids": document_id}}
    )
    
    return {"message": "Document deleted successfully"}
