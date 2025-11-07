# # app.py
# from flask import Flask, request, jsonify
# from langchain.chains.retrieval_qa.base import RetrievalQA
# from langchain.chains import create_retrieval_chain
# from langchain_community.vectorstores import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.llms import HuggingFacePipeline
# # from langchain_community.llms import HuggingFaceHub  # or you can use GPT-free models

# # from langchain_community.vectorstores import Chroma
# # from langchain_community.embeddings import HuggingFaceEmbeddings
# # from langchain_openai import ChatOpenAI
# # from langchain.chains import create_retrieval_chain
# # from langchain.chains.combine_documents import create_stuff_documents_chain
# # from langchain_core.prompts import ChatPromptTemplate

# app = Flask(__name__)

# # Load vector DB and embeddings
# CHROMA_DB_DIR = "chroma_db"
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# db = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings)
# retriever = db.as_retriever()

# # A simple non-OpenAI model for answering (using a small HF model)
# from langchain_community.llms import HuggingFacePipeline
# from transformers import pipeline

# # Create a small local QA model (it’s slower but free)
# local_model = pipeline("text2text-generation", model="google/flan-t5-small")
# llm = HuggingFacePipeline(pipeline=local_model)

# # Build retrieval-based QA chain
# qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# @app.route("/chat", methods=["POST"])
# def chat():
#     data = request.get_json()
#     query = data.get("query")
#     response = qa_chain.run(query)
#     return jsonify({"answer": response})

# if __name__ == "__main__":
#     app.run(port=5000, debug=True)
