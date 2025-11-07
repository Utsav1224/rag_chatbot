import streamlit as st
import requests
import json
from typing import List, Dict

# Configuration
API_URL = "http://localhost:5000"

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

def send_message(query: str) -> Dict:
    """Send message to Flask API."""
    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={"query": query},
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Error connecting to API: {str(e)}"}

def upload_files(files: List) -> Dict:
    """Upload files to Flask API."""
    try:
        files_data = []
        for file in files:
            # Reset file pointer to beginning
            file.seek(0)
            # Get file content
            file_content = file.read()
            # Determine content type
            content_type = file.type if hasattr(file, 'type') else 'application/octet-stream'
            if file.name.endswith('.pdf'):
                content_type = 'application/pdf'
            elif file.name.endswith('.txt'):
                content_type = 'text/plain'
            
            files_data.append(("files", (file.name, file_content, content_type)))
        
        response = requests.post(
            f"{API_URL}/upload",
            files=files_data,
            timeout=120  # Increased timeout for large files
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        error_msg = str(e)
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_details = e.response.json()
                error_msg = error_details.get('error', error_msg)
            except:
                error_msg = f"Server error: {e.response.status_code}"
        return {"error": f"Error uploading files: {error_msg}"}

def clear_memory():
    """Clear conversation memory."""
    try:
        response = requests.post(f"{API_URL}/clear_memory", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Error clearing memory: {str(e)}"}

# Sidebar for file uploads
with st.sidebar:
    st.header("📁 Document Upload")
    st.markdown("Upload PDF or TXT files to add to the knowledge base")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="Select one or more PDF or text files"
    )
    
    if st.button("Upload Files", type="primary"):
        if uploaded_files:
            with st.spinner("Uploading and processing files..."):
                result = upload_files(uploaded_files)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"✅ {result.get('message', 'Files uploaded successfully')}")
                    st.info(f"📄 {len(result.get('files', []))} file(s) processed")
                    st.info(f"📝 {result.get('chunks_added', 0)} chunk(s) added to vector store")
                    st.session_state.uploaded_files.extend(result.get('files', []))
        else:
            st.warning("Please select at least one file")
    
    st.divider()
    
    if st.button("🗑️ Clear Conversation Memory", type="secondary"):
        result = clear_memory()
        if "error" in result:
            st.error(result["error"])
        else:
            st.success("Memory cleared!")
            st.session_state.messages = []
    
    st.divider()
    st.markdown("### 📊 Uploaded Files")
    if st.session_state.uploaded_files:
        for file in st.session_state.uploaded_files:
            st.text(f"• {file}")
    else:
        st.info("No files uploaded yet")

# Main chat interface
st.title("🤖 RAG Chatbot")
st.markdown("Ask questions about your uploaded documents!")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 Sources"):
                for i, source in enumerate(message["sources"], 1):
                    st.text(f"Source {i}: {source[:300]}...")

# Chat input
if prompt := st.chat_input("Ask a question..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response from API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = send_message(prompt)
            
            if "error" in response:
                st.error(response["error"])
                answer = response["error"]
                sources = []
            else:
                answer = response.get("answer", "No answer generated")
                sources = response.get("sources", [])
                st.markdown(answer)
                
                if sources:
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(sources, 1):
                            st.text(f"Source {i}: {source[:300]}...")
    
    # Add assistant response to chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <small>Powered by LangChain, ChromaDB, and HuggingFace</small>
    </div>
    """,
    unsafe_allow_html=True
)

