# DocuChat - Local Setup Guide

## Complete Project Folder Structure

```
docuchat/
├── backend/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── user.py
│   │   ├── document.py
│   │   └── chat.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── auth.py
│   │   ├── documents.py
│   │   ├── chats.py
│   │   └── rag.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py
│   │   ├── vector_store.py
│   │   ├── rag_engine.py
│   │   └── llm_service.py
│   ├── uploads/           # Created automatically (stores uploaded PDFs)
│   ├── chroma_db/         # Created automatically (vector database)
│   ├── server.py          # Main FastAPI entry point
│   ├── requirements.txt
│   └── .env
│
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── components/
│   │   │   ├── ui/        # All shadcn components (button.jsx, card.jsx, etc.)
│   │   │   ├── AuthPages.js
│   │   │   ├── ChatDashboard.js
│   │   │   └── ProtectedRoute.js
│   │   ├── contexts/
│   │   │   └── AuthContext.js
│   │   ├── hooks/
│   │   │   └── use-toast.js
│   │   ├── lib/
│   │   │   └── utils.js
│   │   ├── App.js
│   │   ├── App.css
│   │   ├── index.js
│   │   └── index.css
│   ├── package.json
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   ├── craco.config.js
│   ├── jsconfig.json
│   └── .env
│
└── README.md
```

---

## 1. Environment Variables

### Backend (`backend/.env`)
```env
MONGO_URL=mongodb://localhost:27017
DB_NAME=docuchat
CORS_ORIGINS=http://localhost:3000
JWT_SECRET=your-super-secret-jwt-key-change-this-in-production
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
```

### Frontend (`frontend/.env`)
```env
REACT_APP_BACKEND_URL=http://localhost:8001
```

---

## 2. Prerequisites Installation

### Install MongoDB
**macOS (Homebrew):**
```bash
brew tap mongodb/brew
brew install mongodb-community@7.0
brew services start mongodb-community@7.0
```

**Ubuntu/Debian:**
```bash
wget -qO - https://www.mongodb.org/static/pgp/server-7.0.asc | sudo apt-key add -
echo "deb [ arch=amd64,arm64 ] https://repo.mongodb.org/apt/ubuntu jammy/mongodb-org/7.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-7.0.list
sudo apt-get update
sudo apt-get install -y mongodb-org
sudo systemctl start mongod
sudo systemctl enable mongod
```

**Windows:**
Download and install from: https://www.mongodb.com/try/download/community

### Install Ollama
**macOS:**
```bash
brew install ollama
```

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download from: https://ollama.com/download/windows

### Pull LLM Model
```bash
# Start Ollama service first
ollama serve

# In another terminal, pull the model
ollama pull llama3.2:3b

# Alternative lighter model (faster, less RAM):
ollama pull mistral:7b-instruct
```

---

## 3. Backend Setup

### Create Virtual Environment
```bash
cd backend
python3 -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Backend Dependencies (requirements.txt) - Key packages:
```
fastapi==0.110.1
uvicorn==0.25.0
motor==3.3.1
pymongo==4.5.0
python-dotenv>=1.0.1
pydantic>=2.6.4
bcrypt==4.1.3
pyjwt>=2.10.1
python-jose>=3.3.0
python-multipart>=0.0.9
aiofiles==25.1.0
chromadb==1.5.0
sentence-transformers==5.2.2
PyMuPDF==1.27.1
pdfplumber==0.11.9
httpx
```

### Run Backend
```bash
cd backend
uvicorn server:app --host 0.0.0.0 --port 8001 --reload
```

The backend will be available at: `http://localhost:8001`
API docs at: `http://localhost:8001/docs`

---

## 4. Frontend Setup

### Install Node.js Dependencies
```bash
cd frontend
yarn install
# or
npm install
```

### Run Frontend
```bash
yarn start
# or
npm start
```

The frontend will be available at: `http://localhost:3000`

---

## 5. MongoDB Setup

MongoDB will automatically create the database and collections on first use. No manual setup required.

**Verify MongoDB is running:**
```bash
mongosh
# In mongo shell:
show dbs
```

---

## 6. ChromaDB Setup

ChromaDB is embedded and creates its database automatically in `backend/chroma_db/` folder. No manual setup required.

---

## 7. Running the Complete Application

### Terminal 1 - MongoDB (if not running as service)
```bash
mongod --dbpath /path/to/data/db
```

### Terminal 2 - Ollama
```bash
ollama serve
```

### Terminal 3 - Backend
```bash
cd backend
source venv/bin/activate  # or venv\Scripts\activate on Windows
uvicorn server:app --host 0.0.0.0 --port 8001 --reload
```

### Terminal 4 - Frontend
```bash
cd frontend
yarn start
```

---

## 8. Verify Everything Works

1. **Check MongoDB:** `mongosh` should connect
2. **Check Ollama:** `curl http://localhost:11434/api/tags` should return models
3. **Check Backend:** `curl http://localhost:8001/api/health` should return `{"status": "healthy"}`
4. **Check Frontend:** Open `http://localhost:3000` in browser

---

## 9. Troubleshooting

### Backend won't start
- Ensure MongoDB is running
- Check if port 8001 is available
- Verify all dependencies are installed

### PDF processing fails
- Ensure `PyMuPDF` and `pdfplumber` are installed
- Check `uploads/` folder has write permissions

### RAG queries return fallback responses
- Ensure Ollama is running: `ollama serve`
- Verify model is pulled: `ollama list`
- Check Ollama endpoint in `.env`: `OLLAMA_BASE_URL=http://localhost:11434`

### ChromaDB errors
- Delete `backend/chroma_db/` folder and restart backend
- Ensure `sentence-transformers` is properly installed

### CORS errors
- Verify `CORS_ORIGINS` in backend `.env` includes your frontend URL
- Ensure `REACT_APP_BACKEND_URL` in frontend `.env` is correct

---

## 10. Production Deployment Notes

For production:
1. Change `JWT_SECRET` to a secure random string
2. Set up proper MongoDB authentication
3. Use environment variables instead of `.env` files
4. Run behind a reverse proxy (nginx)
5. Enable HTTPS
6. Set `CORS_ORIGINS` to your actual domain

---

## Quick Start Summary

```bash
# 1. Start MongoDB
brew services start mongodb-community  # or systemctl start mongod

# 2. Start Ollama with model
ollama serve &
ollama pull llama3.2:3b

# 3. Backend
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8001 --reload &

# 4. Frontend
cd frontend
yarn install
yarn start

# 5. Open http://localhost:3000
```
