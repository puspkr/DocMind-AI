import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import os

# Page Configuration
st.set_page_config(page_title="DocuMind AI - Intelligent RAG System", page_icon="🧠", layout="wide")

# Custom CSS for Professional UI
st.markdown("""
    <style>
    .main-header {font-size: 2.5rem; font-weight: 700; color: #1E3A8A;}
    .sub-header {font-size: 1.1rem; color: #4B5563; margin-bottom: 20px;}
    .source-box {background-color: #F3F4F6; color: #111827; padding: 10px; border-radius: 8px; border-left: 4px solid #2563EB; margin-top: 5px; font-size: 0.9rem;}
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🧠 DocuMind AI: Enterprise Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Context-Aware Multi-Document Question Answering System using RAG & Vector Search</div>', unsafe_allow_html=True)

# Sidebar for API Key & File Upload
with st.sidebar:
    st.header("⚙️ System Configuration")
    hf_token = st.text_input("Enter HuggingFace API Token:", type="password", help="Get free token from huggingface.co/settings/tokens")
    
    st.divider()
    st.header("📂 Upload Knowledge Base")
    pdf_docs = st.file_uploader("Upload PDF Documents", accept_multiple_files=True, type=["pdf"])
    process_btn = st.button("🚀 Process & Index Documents", use_container_width=True)

# Function to extract text with page metadata
def extract_pdf_data(pdf_files):
    documents = []
    full_text = ""
    total_pages = 0
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        total_pages += len(reader.pages)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                full_text += text + " "
                documents.append({
                    "text": text,
                    "metadata": {"source": pdf.name, "page": page_num + 1}
                })
    return documents, full_text, total_pages

# Function to create Vector Store
def build_vector_store(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    texts = []
    metadatas = []
    for doc in documents:
        chunks = text_splitter.split_text(doc["text"])
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append(doc["metadata"])
            
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)
    return vector_store, len(texts)

# Initialize Session State
if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = None

# Process Documents
if process_btn:
    if not hf_token:
        st.sidebar.error("⚠️ Please enter your HuggingFace Token first!")
    elif not pdf_docs:
        st.sidebar.error("⚠️ Please upload at least one PDF file!")
    else:
        with st.spinner("Extracting text, generating embeddings & building FAISS index..."):
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
            docs, full_text, total_pages = extract_pdf_data(pdf_docs)
            vector_store, total_chunks = build_vector_store(docs)
            
            # Setup LLM (Mistral-7B-Instruct)
            llm = HuggingFaceEndpoint(
                repo_id="mistralai/Mistral-7B-Instruct-v0.3",
                temperature=0.3,
                max_new_tokens=512
            )
            
            memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )
            
            st.session_state.conversation = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
                memory=memory,
                return_source_documents=True
            )
            
            st.session_state.doc_stats = {
                "files": len(pdf_docs),
                "pages": total_pages,
                "chunks": total_chunks,
                "words": len(full_text.split()),
                "full_text": full_text
            }
            st.sidebar.success("✅ Knowledge Base Indexed Successfully!")

# Main Interface Tabs
tab1, tab2 = st.tabs(["💬 Intelligent Q&A Chat", "📊 Document Analytics Dashboard"])

with tab1:
    if st.session_state.conversation is None:
        st.info("👈 Start by entering your HuggingFace Token and uploading PDF documents in the sidebar.")
    else:
        user_question = st.chat_input("Ask any question from your uploaded documents...")
        if user_question:
            with st.spinner("Searching vector database & generating answer..."):
                response = st.session_state.conversation.invoke({"question": user_question})
                st.session_state.chat_history.append({
                    "question": user_question,
                    "answer": response["answer"],
                    "sources": response["source_documents"]
                })
                
        for chat in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(chat["question"])
            with st.chat_message("assistant"):
                st.write(chat["answer"])
                with st.expander("📌 View Source Citations (Proof from Document)"):
                    for idx, src in enumerate(chat["sources"]):
                        st.markdown(f"""
                        <div class="source-box">
                            <b>Source {idx+1}:</b> {src.metadata['source']} (Page {src.metadata['page']})<br>
                            <i>"{src.page_content[:200]}..."</i>
                        </div>
                        """, unsafe_allow_html=True)

with tab2:
    if st.session_state.doc_stats is None:
        st.warning("Upload and process documents to view analytics.")
    else:
        stats = st.session_state.doc_stats
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Documents", stats["files"])
        col2.metric("Total Pages", stats["pages"])
        col3.metric("Vector Chunks", stats["chunks"])
        col4.metric("Total Words", f"{stats['words']:,}")
        
        st.subheader("☁️ Key Topics Word Cloud")
        wc = WordCloud(width=800, height=350, background_color="white", colormap="viridis").generate(stats["full_text"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
