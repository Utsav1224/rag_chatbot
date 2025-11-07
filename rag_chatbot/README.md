# RAG Chatbot with Streamlit Frontend

A Retrieval-Augmented Generation (RAG) chatbot with document upload capabilities and conversation memory.

## Features

- 🤖 **RAG Chatbot**: Ask questions about your documents
- 📁 **Multi-file Upload**: Upload PDF and TXT files via Streamlit UI
- 💬 **Conversation Memory**: Maintains context across conversations
- 🎨 **Streamlit Frontend**: Beautiful, interactive chat interface
- 🔍 **Source Citations**: See which documents were used to answer questions

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ingest initial documents:**
   ```bash
   python ingest_docs.py
   ```

3. **Start Flask API server:**
   ```bash
   python apptest.py
   ```
   The API will run on `http://localhost:5000`

4. **Start Streamlit frontend (in a new terminal):**
   ```bash
   python -m streamlit run streamlit_app.py
   ```
   The UI will open in your browser at `http://localhost:8501`
   
   **Note:** If `streamlit` command is not found, use `python -m streamlit` instead.

## Usage

### Streamlit UI

1. **Upload Documents**: Use the sidebar to upload PDF or TXT files
2. **Chat**: Type questions in the chat input at the bottom
3. **View Sources**: Click on "Sources" expander to see document excerpts
4. **Clear Memory**: Use the sidebar button to reset conversation history

### API Endpoints

- `GET /` - Check API status
- `POST /chat` - Send a query
  ```json
  {
    "query": "Your question here"
  }
  ```
- `POST /upload` - Upload files (multipart/form-data with 'files' field)
- `POST /clear_memory` - Clear conversation memory

## Project Structure

```
rag_chatbot/
├── apptest.py          # Flask API server with RAG chain
├── streamlit_app.py    # Streamlit frontend UI
├── ingest_docs.py      # Document ingestion script
├── requirements.txt    # Python dependencies
├── data/               # Document storage folder
└── chroma_db/         # Vector database (created after ingestion)
```

## Technologies

- **LangChain**: RAG chain and document processing
- **ChromaDB**: Vector database for document embeddings
- **HuggingFace**: Embeddings and LLM models
- **Flask**: REST API backend
- **Streamlit**: Frontend UI
- **Transformers**: Local LLM pipeline

## Notes

- The chatbot uses local models (no API keys required)
- First run will download models (may take time)
- Conversation memory keeps last 10 exchanges
- Supported file formats: PDF, TXT

