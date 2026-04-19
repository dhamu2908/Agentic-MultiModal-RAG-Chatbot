from fastapi import APIRouter, HTTPException, Depends
from models.chat import Chat, ChatCreate, ChatUpdate, ChatResponse, Message, MessageCreate, MessageResponse
from routes.auth import get_current_user
from datetime import datetime, timezone
from typing import List

router = APIRouter()

def get_db():
    from server import db
    return db

@router.post("/", response_model=ChatResponse)
async def create_chat(chat_data: ChatCreate, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    chat = Chat(
        user_id=current_user["id"],
        title=chat_data.title or "New Chat",
        document_ids=chat_data.document_ids or []
    )
    
    chat_dict = chat.model_dump()
    chat_dict['created_at'] = chat_dict['created_at'].isoformat()
    chat_dict['updated_at'] = chat_dict['updated_at'].isoformat()
    
    await db.chats.insert_one(chat_dict)
    
    return ChatResponse(
        id=chat.id,
        title=chat.title,
        document_ids=chat.document_ids,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
        message_count=0
    )

@router.get("/", response_model=List[ChatResponse])
async def list_chats(current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    chats = await db.chats.find(
        {"user_id": current_user["id"]},
        {"_id": 0}
    ).sort("updated_at", -1).to_list(100)
    
    result = []
    for chat in chats:
        # Count messages
        message_count = await db.messages.count_documents({"chat_id": chat["id"]})
        
        created_at = chat.get("created_at")
        updated_at = chat.get("updated_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        if isinstance(updated_at, str):
            updated_at = datetime.fromisoformat(updated_at)
        
        result.append(ChatResponse(
            id=chat["id"],
            title=chat["title"],
            document_ids=chat.get("document_ids", []),
            created_at=created_at,
            updated_at=updated_at,
            message_count=message_count
        ))
    
    return result

@router.get("/{chat_id}", response_model=ChatResponse)
async def get_chat(chat_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    chat = await db.chats.find_one(
        {"id": chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    message_count = await db.messages.count_documents({"chat_id": chat_id})
    
    created_at = chat.get("created_at")
    updated_at = chat.get("updated_at")
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    if isinstance(updated_at, str):
        updated_at = datetime.fromisoformat(updated_at)
    
    return ChatResponse(
        id=chat["id"],
        title=chat["title"],
        document_ids=chat.get("document_ids", []),
        created_at=created_at,
        updated_at=updated_at,
        message_count=message_count
    )

@router.put("/{chat_id}", response_model=ChatResponse)
async def update_chat(chat_id: str, chat_data: ChatUpdate, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Check if chat exists
    chat = await db.chats.find_one(
        {"id": chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    # Update fields
    update_data = {"updated_at": datetime.now(timezone.utc).isoformat()}
    if chat_data.title is not None:
        update_data["title"] = chat_data.title
    if chat_data.document_ids is not None:
        update_data["document_ids"] = chat_data.document_ids
    
    await db.chats.update_one({"id": chat_id}, {"$set": update_data})
    
    # Get updated chat
    updated_chat = await db.chats.find_one({"id": chat_id}, {"_id": 0})
    message_count = await db.messages.count_documents({"chat_id": chat_id})
    
    created_at = updated_chat.get("created_at")
    updated_at = updated_chat.get("updated_at")
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    if isinstance(updated_at, str):
        updated_at = datetime.fromisoformat(updated_at)
    
    return ChatResponse(
        id=updated_chat["id"],
        title=updated_chat["title"],
        document_ids=updated_chat.get("document_ids", []),
        created_at=created_at,
        updated_at=updated_at,
        message_count=message_count
    )

@router.delete("/{chat_id}")
async def delete_chat(chat_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Check if chat exists
    chat = await db.chats.find_one(
        {"id": chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    # Delete all messages
    await db.messages.delete_many({"chat_id": chat_id})
    
    # Delete chat
    await db.chats.delete_one({"id": chat_id})
    
    return {"message": "Chat deleted successfully"}

@router.get("/{chat_id}/messages", response_model=List[MessageResponse])
async def get_messages(chat_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Check if chat exists and belongs to user
    chat = await db.chats.find_one(
        {"id": chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    messages = await db.messages.find(
        {"chat_id": chat_id},
        {"_id": 0}
    ).sort("created_at", 1).to_list(1000)
    
    result = []
    for msg in messages:
        created_at = msg.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        
        result.append(MessageResponse(
            id=msg["id"],
            role=msg["role"],
            content=msg["content"],
            sources=msg.get("sources", []),
            created_at=created_at
        ))
    
    return result

@router.delete("/{chat_id}/messages")
async def clear_messages(chat_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    
    # Check if chat exists and belongs to user
    chat = await db.chats.find_one(
        {"id": chat_id, "user_id": current_user["id"]},
        {"_id": 0}
    )
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    await db.messages.delete_many({"chat_id": chat_id})
    
    return {"message": "Messages cleared successfully"}
