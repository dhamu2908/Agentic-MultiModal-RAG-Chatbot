from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from models.chat import Message, MessageCreate, MessageResponse
from routes.auth import get_current_user
from services.rag_engine import RAGEngine
from services.llm_service import LLMService
from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel
import json
import asyncio

router = APIRouter()

# Initialize services
rag_engine = RAGEngine()
llm_service = LLMService()

def get_db():
    from server import db
    return db

class QueryRequest(BaseModel):
    chat_id: str
    query: str
    document_ids: Optional[List[str]] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    message_id: str

@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Verify chat belongs to user
    chat = await db.chats.find_one(
        {"id": request.chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    # Use document_ids from request or from chat
    document_ids = request.document_ids or chat.get("document_ids", [])
    
    if not document_ids:
        raise HTTPException(status_code=400, detail="No documents selected for this chat")
    
    # Verify documents belong to user
    user_docs = await db.documents.find(
        {"id": {"$in": document_ids}, "user_id": current_user["id"], "status": "completed"},
        {"_id": 0}
    ).to_list(100)
    
    valid_doc_ids = [doc["id"] for doc in user_docs]
    
    if not valid_doc_ids:
        raise HTTPException(status_code=400, detail="No valid processed documents found")
    
    # Save user message
    user_message = Message(
        chat_id=request.chat_id,
        role="user",
        content=request.query
    )
    user_msg_dict = user_message.model_dump()
    user_msg_dict['created_at'] = user_msg_dict['created_at'].isoformat()
    await db.messages.insert_one(user_msg_dict)
    
    # Get conversation history for context
    history = await db.messages.find(
        {"chat_id": request.chat_id},
        {"_id": 0}
    ).sort("created_at", -1).limit(10).to_list(10)
    history.reverse()
    
    conversation_history = []
    for msg in history[:-1]:  # Exclude the message we just added
        conversation_history.append({
            "role": msg["role"],
            "content": msg["content"]
        })
    
    # Perform RAG retrieval
    retrieved_contexts, sources = await rag_engine.retrieve(
        query=request.query,
        document_ids=valid_doc_ids,
        user_id=current_user["id"],
        conversation_history=conversation_history
    )
    
    # Generate answer
    answer = await llm_service.generate_answer(
        query=request.query,
        contexts=retrieved_contexts,
        conversation_history=conversation_history
    )
    
    # Save assistant message
    assistant_message = Message(
        chat_id=request.chat_id,
        role="assistant",
        content=answer,
        sources=sources
    )
    assistant_msg_dict = assistant_message.model_dump()
    assistant_msg_dict['created_at'] = assistant_msg_dict['created_at'].isoformat()
    await db.messages.insert_one(assistant_msg_dict)
    
    # Update chat timestamp
    await db.chats.update_one(
        {"id": request.chat_id},
        {"$set": {"updated_at": datetime.now(timezone.utc).isoformat()}}
    )
    
    return QueryResponse(
        answer=answer,
        sources=sources,
        message_id=assistant_message.id
    )

@router.post("/query/stream")
async def query_documents_stream(request: QueryRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Verify chat belongs to user
    chat = await db.chats.find_one(
        {"id": request.chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    # Use document_ids from request or from chat
    document_ids = request.document_ids or chat.get("document_ids", [])
    
    if not document_ids:
        raise HTTPException(status_code=400, detail="No documents selected for this chat")
    
    # Verify documents belong to user
    user_docs = await db.documents.find(
        {"id": {"$in": document_ids}, "user_id": current_user["id"], "status": "completed"},
        {"_id": 0}
    ).to_list(100)
    
    valid_doc_ids = [doc["id"] for doc in user_docs]
    
    if not valid_doc_ids:
        raise HTTPException(status_code=400, detail="No valid processed documents found")
    
    async def generate_stream():
        # Save user message
        user_message = Message(
            chat_id=request.chat_id,
            role="user",
            content=request.query
        )
        user_msg_dict = user_message.model_dump()
        user_msg_dict['created_at'] = user_msg_dict['created_at'].isoformat()
        await db.messages.insert_one(user_msg_dict)
        
        # Get conversation history
        history = await db.messages.find(
            {"chat_id": request.chat_id},
            {"_id": 0}
        ).sort("created_at", -1).limit(10).to_list(10)
        history.reverse()
        
        conversation_history = []
        for msg in history[:-1]:
            conversation_history.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        # Perform RAG retrieval
        retrieved_contexts, sources = await rag_engine.retrieve(
            query=request.query,
            document_ids=valid_doc_ids,
            user_id=current_user["id"],
            conversation_history=conversation_history
        )
        
        # Send sources first
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
        
        # Stream answer generation
        full_answer = ""
        async for chunk in llm_service.generate_answer_stream(
            query=request.query,
            contexts=retrieved_contexts,
            conversation_history=conversation_history
        ):
            full_answer += chunk
            yield f"data: {json.dumps({'type': 'content', 'content': chunk})}\n\n"
            await asyncio.sleep(0.01)
        
        # Save assistant message
        assistant_message = Message(
            chat_id=request.chat_id,
            role="assistant",
            content=full_answer,
            sources=sources
        )
        assistant_msg_dict = assistant_message.model_dump()
        assistant_msg_dict['created_at'] = assistant_msg_dict['created_at'].isoformat()
        await db.messages.insert_one(assistant_msg_dict)
        
        # Update chat timestamp
        await db.chats.update_one(
            {"id": request.chat_id},
            {"$set": {"updated_at": datetime.now(timezone.utc).isoformat()}}
        )
        
        # Send done signal
        yield f"data: {json.dumps({'type': 'done', 'message_id': assistant_message.id})}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"}
    )

@router.get("/status")
async def rag_status(current_user: dict = Depends(get_current_user)):
    """Check RAG system status"""
    ollama_status = await llm_service.check_status()
    return {
        "rag_engine": "ready",
        "ollama": ollama_status,
        "embedding_model": rag_engine.embedding_model_name
    }
