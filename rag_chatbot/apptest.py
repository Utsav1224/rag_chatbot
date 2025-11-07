from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
import os
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

app = Flask(__name__)
CORS(app)  # Enable CORS for Streamlit frontend

# Configuration
CHROMA_DB_DIR = "chroma_db"
UPLOAD_FOLDER = "data"
ALLOWED_EXTENSIONS = {'txt', 'pdf'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# --- Vector DB & Embeddings ---
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings)
retriever = db.as_retriever()

# --- Local LLM (Free HF Model) ---
local_model = pipeline("text2text-generation", model="google/flan-t5-small")
llm = HuggingFacePipeline(pipeline=local_model)

# --- Conversation Memory (Simple dictionary-based) ---
chat_history = []

# --- Prompt Template ---
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Use the provided context to answer the user's question.
If you don't know the answer based on the context, say so.

Previous conversation:
{chat_history}

Context:
{context}

Question: {input}

Answer:""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# --- Build RAG Chain with Memory ---
def create_rag_chain_with_memory():
    def format_chat_history(history):
        if not history:
            return "No previous conversation."
        formatted = []
        for i in range(0, len(history), 2):
            if i + 1 < len(history):
                formatted.append(f"Human: {history[i]}\nAssistant: {history[i+1]}")
        return "\n".join(formatted)
    
    def rag_chain_with_memory(query):
        global chat_history
        context_docs = retriever.invoke(query)
        context = format_docs(context_docs)
        history_text = format_chat_history(chat_history)
        
        formatted_prompt = prompt.format(
            input=query,
            context=context,
            chat_history=history_text
        )
        
        answer = llm.invoke(formatted_prompt)
        
        # Update chat history
        chat_history.append(query)
        chat_history.append(answer)
        
        # Keep only last 10 exchanges (20 items)
        if len(chat_history) > 20:
            chat_history = chat_history[-20:]
        
        return {
            "answer": answer,
            "source_documents": context_docs
        }
    
    return rag_chain_with_memory

qa_chain = create_rag_chain_with_memory()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def add_documents_to_vectorstore(file_paths):
    """Add uploaded documents to the vector store."""
    all_docs = []
    
    for file_path in file_paths:
        try:
            if file_path.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            elif file_path.endswith('.txt'):
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                continue
            
            docs = loader.load()
            all_docs.extend(docs)
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            raise Exception(f"Failed to load {file_path}: {str(e)}")
    
    if all_docs:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(all_docs)
        
        # Add to existing vector store
        global db, retriever
        db.add_documents(chunks)
        retriever = db.as_retriever()
        return len(chunks)
    return 0

# --- Flask Routes ---
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "RAG Chatbot API", "status": "running"})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        query = data.get("query", "")
        if not query:
            return jsonify({"error": "Missing 'query' field"}), 400

        response = qa_chain(query)
        return jsonify({
            "answer": response.get("answer", ""),
            "sources": [doc.page_content[:200] for doc in response.get("source_documents", [])]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/upload", methods=["POST"])
def upload_files():
    """Handle multi-file upload and add to vector store."""
    try:
        # Ensure upload folder exists
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        if 'files' not in request.files:
            return jsonify({"error": "No files provided"}), 400
        
        files = request.files.getlist('files')
        if not files or (files[0].filename == '' and len(files) == 1):
            return jsonify({"error": "No files selected"}), 400
        
        uploaded_files = []
        file_paths = []
        
        for file in files:
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                if not filename:
                    continue
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                # Handle duplicate filenames
                counter = 1
                base_path = file_path
                while os.path.exists(file_path):
                    name, ext = os.path.splitext(base_path)
                    file_path = f"{name}_{counter}{ext}"
                    counter += 1
                
                file.save(file_path)
                file_paths.append(file_path)
                uploaded_files.append(os.path.basename(file_path))
        
        if not file_paths:
            return jsonify({"error": "No valid files uploaded. Only PDF and TXT files are supported."}), 400
        
        # Add documents to vector store
        chunks_added = add_documents_to_vectorstore(file_paths)
        
        return jsonify({
            "message": "Files uploaded and processed successfully",
            "files": uploaded_files,
            "chunks_added": chunks_added
        })
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Upload error: {error_details}")
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500

@app.route("/clear_memory", methods=["POST"])
def clear_memory():
    """Clear conversation memory."""
    global chat_history
    chat_history = []
    return jsonify({"message": "Memory cleared successfully"})

@app.route("/test", methods=["GET"])
def test_ui():
    return '''
    <h2>Chatbot UI</h2>
    <input id="q" placeholder="Ask something..." style="width:300px;" />
    <button onclick="send()">Send</button>
    <pre id="out"></pre>
    <script>
    async function send() {
        let query = document.getElementById('q').value;
        let res = await fetch('/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query})
        });
        let data = await res.json();
        document.getElementById('out').textContent = data.answer;
    }
    </script>
    '''

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000, debug=True)