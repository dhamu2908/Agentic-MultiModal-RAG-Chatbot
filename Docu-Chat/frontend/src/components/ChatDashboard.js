import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import { useAuth } from '../contexts/AuthContext';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { ScrollArea } from './ui/scroll-area';
import { Separator } from './ui/separator';
import { Badge } from './ui/badge';
import { 
  DropdownMenu, 
  DropdownMenuContent, 
  DropdownMenuItem, 
  DropdownMenuTrigger,
  DropdownMenuSeparator
} from './ui/dropdown-menu';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from './ui/dialog';
import { 
  Plus, 
  MessageSquare, 
  FileText, 
  Upload, 
  Send, 
  Loader2,
  MoreVertical,
  Pencil,
  Trash2,
  LogOut,
  User,
  ChevronDown,
  FileUp,
  X,
  Check,
  AlertCircle,
  Menu,
  Sparkles,
  BookOpen
} from 'lucide-react';
import { toast } from 'sonner';
import { motion, AnimatePresence } from 'framer-motion';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

// Message Component
const ChatMessage = ({ message, isLast }) => {
  const isUser = message.role === 'user';
  
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-4`}
    >
      <div className={`max-w-[85%] ${isUser ? 'order-2' : 'order-1'}`}>
        <div
          className={`px-4 py-3 rounded-2xl ${
            isUser
              ? 'bg-[hsl(var(--brand-accent))] text-white rounded-tr-sm'
              : 'bg-muted text-foreground rounded-tl-sm border border-border/50'
          }`}
        >
          <div className="markdown-content whitespace-pre-wrap text-sm leading-relaxed">
            {message.content}
          </div>
        </div>
        
        {/* Source Citations */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {message.sources.map((source, idx) => (
              <span
                key={idx}
                className="source-citation cursor-pointer"
                title={source.snippet}
              >
                <BookOpen className="h-3 w-3" />
                <span>Page {source.page}</span>
              </span>
            ))}
          </div>
        )}
      </div>
    </motion.div>
  );
};

// Typing Indicator
const TypingIndicator = () => (
  <div className="flex justify-start mb-4">
    <div className="bg-muted rounded-2xl rounded-tl-sm px-4 py-3 border border-border/50">
      <div className="flex gap-1">
        <div className="w-2 h-2 bg-muted-foreground/60 rounded-full typing-dot" />
        <div className="w-2 h-2 bg-muted-foreground/60 rounded-full typing-dot" />
        <div className="w-2 h-2 bg-muted-foreground/60 rounded-full typing-dot" />
      </div>
    </div>
  </div>
);

// Document Selector
const DocumentSelector = ({ documents, selectedDocs, onSelect }) => {
  const toggleDocument = (docId) => {
    if (selectedDocs.includes(docId)) {
      onSelect(selectedDocs.filter(id => id !== docId));
    } else {
      onSelect([...selectedDocs, docId]);
    }
  };

  const completedDocs = documents.filter(d => d.status === 'completed');

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="outline" size="sm" className="gap-2" data-testid="document-selector">
          <FileText className="h-4 w-4" />
          <span>{selectedDocs.length} docs selected</span>
          <ChevronDown className="h-4 w-4" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-64">
        {completedDocs.length === 0 ? (
          <div className="p-3 text-sm text-muted-foreground text-center">
            No processed documents
          </div>
        ) : (
          completedDocs.map((doc) => (
            <DropdownMenuItem
              key={doc.id}
              onClick={() => toggleDocument(doc.id)}
              className="gap-2 cursor-pointer"
            >
              {selectedDocs.includes(doc.id) ? (
                <Check className="h-4 w-4 text-[hsl(var(--success))]" />
              ) : (
                <div className="w-4 h-4" />
              )}
              <span className="truncate flex-1">{doc.original_filename}</span>
            </DropdownMenuItem>
          ))
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
};

// Main Dashboard Component
export const ChatDashboard = () => {
  const { user, logout } = useAuth();
  const [chats, setChats] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [currentChat, setCurrentChat] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isTyping, setIsTyping] = useState(false);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [editingChatId, setEditingChatId] = useState(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [uploadDialogOpen, setUploadDialogOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  // Scroll to bottom of messages
  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping, scrollToBottom]);

  // Fetch chats and documents on mount
  // useEffect(() => {
  //   fetchChats();
  //   fetchDocuments();
  // }, []);
  useEffect(() => {
  fetchChats();
  fetchDocuments();

  const interval = setInterval(() => {
    fetchDocuments();
  }, 3000); // refresh every 3 seconds

  return () => clearInterval(interval);
}, []);

  // Fetch messages when current chat changes
  useEffect(() => {
    if (currentChat) {
      fetchMessages(currentChat.id);
      setSelectedDocIds(currentChat.document_ids || []);
    } else {
      setMessages([]);
      setSelectedDocIds([]);
    }
  }, [currentChat]);

  const fetchChats = async () => {
    try {
      const response = await axios.get(`${API}/chats/`);
      setChats(response.data);
    } catch (error) {
      console.error('Failed to fetch chats:', error);
    }
  };

  const fetchDocuments = async () => {
    try {
      const response = await axios.get(`${API}/documents/`);
      setDocuments(response.data);
    } catch (error) {
      console.error('Failed to fetch documents:', error);
    }
  };

  const fetchMessages = async (chatId) => {
    try {
      const response = await axios.get(`${API}/chats/${chatId}/messages`);
      setMessages(response.data);
    } catch (error) {
      console.error('Failed to fetch messages:', error);
    }
  };

  const createNewChat = async () => {
    try {
      const response = await axios.post(`${API}/chats/`, {
        title: 'New Chat',
        document_ids: selectedDocIds
      });
      setChats([response.data, ...chats]);
      setCurrentChat(response.data);
      toast.success('New chat created');
    } catch (error) {
      toast.error('Failed to create chat');
    }
  };

  const updateChatTitle = async (chatId, title) => {
    try {
      await axios.put(`${API}/chats/${chatId}`, { title });
      setChats(chats.map(c => c.id === chatId ? { ...c, title } : c));
      if (currentChat?.id === chatId) {
        setCurrentChat({ ...currentChat, title });
      }
      setEditingChatId(null);
      toast.success('Chat renamed');
    } catch (error) {
      toast.error('Failed to rename chat');
    }
  };

  const deleteChat = async (chatId) => {
    try {
      await axios.delete(`${API}/chats/${chatId}`);
      setChats(chats.filter(c => c.id !== chatId));
      if (currentChat?.id === chatId) {
        setCurrentChat(null);
      }
      toast.success('Chat deleted');
    } catch (error) {
      toast.error('Failed to delete chat');
    }
  };

  const handleFileUpload = async (event) => {
    const files = event.target.files;
    if (!files || files.length === 0) return;

    setUploading(true);
    const uploadPromises = [];

    for (const file of files) {
      const formData = new FormData();
      formData.append('file', file);
      uploadPromises.push(axios.post(`${API}/documents/upload`, formData));
    }

    try {
      await Promise.all(uploadPromises);
      toast.success(`${files.length} file(s) uploaded successfully`);
      fetchDocuments();
      setUploadDialogOpen(false);
    } catch (error) {
      toast.error('Failed to upload file(s)');
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const deleteDocument = async (docId) => {
    try {
      await axios.delete(`${API}/documents/${docId}`);
      setDocuments(documents.filter(d => d.id !== docId));
      setSelectedDocIds(selectedDocIds.filter(id => id !== docId));
      toast.success('Document deleted');
    } catch (error) {
      toast.error('Failed to delete document');
    }
  };

  const sendMessage = async () => {
    if (!inputMessage.trim() || !currentChat) return;
    
    if (selectedDocIds.length === 0) {
      toast.error('Please select at least one document');
      return;
    }

    const userMessage = inputMessage.trim();
    setInputMessage('');
    setIsTyping(true);

    // Add user message optimistically
    const tempUserMsg = {
      id: `temp-${Date.now()}`,
      role: 'user',
      content: userMessage,
      created_at: new Date().toISOString()
    };
    setMessages(prev => [...prev, tempUserMsg]);

    try {
      const response = await axios.post(`${API}/rag/query`, {
        chat_id: currentChat.id,
        query: userMessage,
        document_ids: selectedDocIds
      });

      // Add assistant message
      const assistantMsg = {
        id: response.data.message_id,
        role: 'assistant',
        content: response.data.answer,
        sources: response.data.sources,
        created_at: new Date().toISOString()
      };
      setMessages(prev => [...prev, assistantMsg]);

      // Update chat in list (for updated_at)
      fetchChats();
    } catch (error) {
      const errorMessage = error.response?.data?.detail || 'Failed to get response';
      toast.error(errorMessage);
      // Remove optimistic user message on error
      setMessages(prev => prev.filter(m => m.id !== tempUserMsg.id));
    } finally {
      setIsTyping(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const updateSelectedDocs = async (docIds) => {
    setSelectedDocIds(docIds);
    if (currentChat) {
      try {
        await axios.put(`${API}/chats/${currentChat.id}`, { document_ids: docIds });
      } catch (error) {
        console.error('Failed to update chat documents:', error);
      }
    }
  };

  return (
    <div className="h-screen flex bg-background dark">
      {/* Mobile sidebar toggle */}
      <Button
        variant="ghost"
        size="icon"
        className="fixed top-4 left-4 z-50 md:hidden"
        onClick={() => setSidebarOpen(!sidebarOpen)}
        data-testid="sidebar-toggle"
      >
        <Menu className="h-5 w-5" />
      </Button>

      {/* Sidebar */}
      <aside
        className={`${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        } fixed md:static inset-y-0 left-0 z-40 w-72 bg-muted/30 border-r border-border transition-transform duration-300 flex flex-col`}
      >
        {/* Logo & New Chat */}
        <div className="p-4 border-b border-border">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2 rounded-xl bg-[hsl(var(--brand-accent))] text-white">
              <FileText className="h-5 w-5" />
            </div>
            <span className="text-xl font-bold tracking-tight">DocuChat</span>
          </div>
          <Button
            onClick={createNewChat}
            className="w-full gap-2 bg-[hsl(var(--brand-accent))] hover:bg-[hsl(var(--brand-accent))]/90"
            data-testid="new-chat-btn"
          >
            <Plus className="h-4 w-4" />
            New Chat
          </Button>
        </div>

        {/* Chat List */}
        <ScrollArea className="flex-1 p-2">
          <div className="space-y-1">
            {chats.map((chat) => (
              <div
                key={chat.id}
                className={`group flex items-center gap-2 px-3 py-2 rounded-lg cursor-pointer transition-colors ${
                  currentChat?.id === chat.id
                    ? 'bg-accent text-accent-foreground'
                    : 'hover:bg-accent/50'
                }`}
                onClick={() => setCurrentChat(chat)}
                data-testid={`chat-item-${chat.id}`}
              >
                <MessageSquare className="h-4 w-4 shrink-0" />
                
                {editingChatId === chat.id ? (
                  <Input
                    value={editingTitle}
                    onChange={(e) => setEditingTitle(e.target.value)}
                    onBlur={() => updateChatTitle(chat.id, editingTitle)}
                    onKeyPress={(e) => {
                      if (e.key === 'Enter') {
                        updateChatTitle(chat.id, editingTitle);
                      }
                    }}
                    className="h-6 text-sm"
                    autoFocus
                    onClick={(e) => e.stopPropagation()}
                  />
                ) : (
                  <span className="truncate flex-1 text-sm">{chat.title}</span>
                )}

                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-6 w-6 opacity-100"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <MoreVertical className="h-4 w-4" />
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end">
                    <DropdownMenuItem
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingChatId(chat.id);
                        setEditingTitle(chat.title);
                      }}
                    >
                      <Pencil className="h-4 w-4 mr-2" />
                      Rename
                    </DropdownMenuItem>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteChat(chat.id);
                      }}
                    >
                      <Trash2 className="h-4 w-4 mr-2" />
                      Delete
                    </DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
              </div>
            ))}
          </div>
        </ScrollArea>

        {/* User Menu */}
        <div className="p-4 border-t border-border">
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" className="w-full justify-start gap-2">
                <div className="h-8 w-8 rounded-full bg-[hsl(var(--brand-accent))] flex items-center justify-center text-white text-sm font-medium">
                  {user?.name?.charAt(0).toUpperCase()}
                </div>
                <span className="truncate">{user?.name}</span>
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-48">
              <DropdownMenuItem disabled>
                <User className="h-4 w-4 mr-2" />
                {user?.email}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem onClick={logout} data-testid="logout-btn">
                <LogOut className="h-4 w-4 mr-2" />
                Sign out
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0">
        {/* Header */}
        <header className="h-14 border-b border-border flex items-center justify-between px-4 bg-background/80 backdrop-blur-sm">
          <div className="flex items-center gap-4">
            {currentChat && (
              <DocumentSelector
                documents={documents}
                selectedDocs={selectedDocIds}
                onSelect={updateSelectedDocs}
              />
            )}
          </div>
          
          <Button
            variant="outline"
            size="sm"
            className="gap-2"
            onClick={() => setUploadDialogOpen(true)}
            data-testid="upload-docs-btn"
          >
            <Upload className="h-4 w-4" />
            Upload PDF
          </Button>
        </header>

        {/* Chat Area */}
        <div className="flex-1 overflow-hidden">
          {currentChat ? (
            <div className="h-full flex flex-col">
              {/* Messages */}
              <ScrollArea className="flex-1 p-4">
                <div className="max-w-3xl mx-auto">
                  {messages.length === 0 && (
                    <div className="text-center py-12">
                      <Sparkles className="h-12 w-12 mx-auto mb-4 text-muted-foreground/30" />
                      <h3 className="text-lg font-medium mb-2">Start a conversation</h3>
                      <p className="text-muted-foreground text-sm">
                        Select documents and ask questions about your PDFs
                      </p>
                    </div>
                  )}
                  
                  <AnimatePresence>
                    {messages.map((msg, idx) => (
                      <ChatMessage
                        key={msg.id}
                        message={msg}
                        isLast={idx === messages.length - 1}
                      />
                    ))}
                  </AnimatePresence>
                  
                  {isTyping && <TypingIndicator />}
                  
                  <div ref={messagesEndRef} />
                </div>
              </ScrollArea>

              {/* Input Area */}
              <div className="border-t border-border p-4 glass">
                <div className="max-w-3xl mx-auto">
                  <div className="flex gap-2">
                    <Input
                      value={inputMessage}
                      onChange={(e) => setInputMessage(e.target.value)}
                      onKeyPress={handleKeyPress}
                      placeholder="Ask a question about your documents..."
                      className="flex-1"
                      disabled={isTyping}
                      data-testid="chat-input"
                    />
                    <Button
                      onClick={sendMessage}
                      disabled={!inputMessage.trim() || isTyping}
                      className="bg-[hsl(var(--brand-accent))] hover:bg-[hsl(var(--brand-accent))]/90"
                      data-testid="send-message-btn"
                    >
                      {isTyping ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Send className="h-4 w-4" />
                      )}
                    </Button>
                  </div>
                  
                  {selectedDocIds.length === 0 && (
                    <p className="text-xs text-muted-foreground mt-2 flex items-center gap-1">
                      <AlertCircle className="h-3 w-3" />
                      Select documents to start chatting
                    </p>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="h-full flex items-center justify-center">
              <div className="text-center max-w-md">
                <div className="p-4 rounded-2xl bg-muted/50 inline-block mb-4">
                  <MessageSquare className="h-12 w-12 text-muted-foreground/50" />
                </div>
                <h2 className="text-2xl font-bold mb-2">Welcome to DocuChat</h2>
                <p className="text-muted-foreground mb-6">
                  Upload PDFs and start chatting with your documents using AI
                </p>
                <div className="flex gap-3 justify-center">
                  <Button
                    onClick={() => setUploadDialogOpen(true)}
                    variant="outline"
                    className="gap-2"
                  >
                    <Upload className="h-4 w-4" />
                    Upload PDF
                  </Button>
                  <Button
                    onClick={createNewChat}
                    className="gap-2 bg-[hsl(var(--brand-accent))] hover:bg-[hsl(var(--brand-accent))]/90"
                  >
                    <Plus className="h-4 w-4" />
                    New Chat
                  </Button>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>

      {/* Upload Dialog */}
      <Dialog open={uploadDialogOpen} onOpenChange={setUploadDialogOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Upload Documents</DialogTitle>
            <DialogDescription>
              Upload PDF files to chat with your documents
            </DialogDescription>
          </DialogHeader>
          
          <div className="space-y-4">
            {/* Upload Area */}
            <div
              className="border-2 border-dashed border-border rounded-lg p-8 text-center hover:border-[hsl(var(--brand-accent))]/50 transition-colors cursor-pointer"
              onClick={() => fileInputRef.current?.click()}
            >
              <FileUp className="h-10 w-10 mx-auto mb-3 text-muted-foreground" />
              <p className="text-sm font-medium">Click to upload PDFs</p>
              <p className="text-xs text-muted-foreground mt-1">
                Multiple files supported
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf"
                multiple
                onChange={handleFileUpload}
                className="hidden"
                data-testid="file-input"
              />
            </div>

            {/* Document List */}
            {documents.length > 0 && (
              <div>
                <h4 className="text-sm font-medium mb-2">Your Documents</h4>
                <ScrollArea className="h-48">
                  <div className="space-y-2">
                    {documents.map((doc) => (
                      <div
                        key={doc.id}
                        className="flex items-center justify-between p-2 rounded-lg bg-muted/50"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
                          <span className="text-sm truncate">{doc.original_filename}</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <Badge
                            variant={doc.status === 'completed' ? 'default' : doc.status === 'failed' ? 'destructive' : 'secondary'}
                            className="text-xs"
                          >
                            {doc.status}
                          </Badge>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="h-6 w-6"
                            onClick={() => deleteDocument(doc.id)}
                          >
                            <X className="h-3 w-3" />
                          </Button>
                        </div>
                      </div>
                    ))}
                  </div>
                </ScrollArea>
              </div>
            )}
          </div>

          <DialogFooter>
            <Button variant="outline" onClick={() => setUploadDialogOpen(false)}>
              Close
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Loading Overlay */}
      {uploading && (
        <div className="fixed inset-0 bg-background/80 backdrop-blur-sm z-50 flex items-center justify-center">
          <div className="flex items-center gap-3">
            <Loader2 className="h-6 w-6 animate-spin" />
            <span>Uploading documents...</span>
          </div>
        </div>
      )}
    </div>
  );
};
