import streamlit as st
from src.embedding import EmbeddingManager, VectoreStore
from src.rag_pipeline import AdvancedRAGPipeline
from src.retriever import RAGRetriever
from src.llm_manager import LLMManager
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tempfile
import os
from dotenv import load_dotenv
from datetime import datetime

# Load environment variables
load_dotenv()

st.set_page_config(page_title="RAG Prototype", page_icon="🤖", layout="wide")

st.title("🤖 RAG Prototype")
st.caption("A prototype for Retrieval-Augmented Generation (RAG) using LangChain")
st.caption("Ask questions based on the provided documents and get answers with sources.")

# Initialize components
@st.cache_resource
def initialize_components():
    """Initialize all RAG components with caching"""
    try:
        # Initialize embedding manager
        embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
        
        # Initialize vector store
        vectorstore = VectoreStore(
            collection_name="pdf_documents",
            persist_directory="./data/vector_store"
        )
        
        # Initialize retriever
        retriever = RAGRetriever(vectorstore, embedding_manager, top_k=5)
        
        # Initialize LLM (using Groq API with llama-3.3-70b-versatile)
        try:
            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY not found in .env file")
            
            llm_manager = LLMManager(
                provider="groq",
                model_name="llama-3.3-70b-versatile",
                api_key=groq_api_key,
                temperature=0.7
            )
            st.sidebar.success("✅ LLM Connected (Groq - llama-3.3-70b-versatile)")
        except Exception as e:
            st.sidebar.warning(f"⚠️ LLM not available: {str(e)}")
            st.sidebar.info("Running in retrieval-only mode")
            llm_manager = None
        
        # Initialize RAG pipeline
        rag_pipeline = AdvancedRAGPipeline(retriever, llm_manager.model if llm_manager else None)
        
        return embedding_manager, vectorstore, retriever, rag_pipeline, llm_manager
    
    except Exception as e:
        st.error(f"Error initializing components: {str(e)}")
        raise

embedding_manager, vectorstore, retriever, rag_pipeline, llm_manager = initialize_components()

# Sidebar for file upload and settings
st.sidebar.header("📁 Manage Files")

# Display vector store stats
doc_count = vectorstore.collection.count()
st.sidebar.metric("Documents in Store", doc_count)

uploaded_files = st.sidebar.file_uploader(
    "Upload your text or PDF files", 
    accept_multiple_files=True,
    type=['txt', 'pdf'],
    help="Upload PDF or text files to add to the knowledge base"
)

if uploaded_files:
    if st.sidebar.button("Process and Add to Vector Store"):
        with st.spinner("Processing uploaded files..."):
            all_documents = []
            
            for file in uploaded_files:
                # Save file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.name)[1]) as tmp_file:
                    tmp_file.write(file.read())
                    tmp_path = tmp_file.name
                
                try:
                    # Load document based on file type
                    if file.name.endswith('.pdf'):
                        loader = PyPDFLoader(tmp_path)
                    else:
                        loader = TextLoader(tmp_path, encoding='utf-8')
                    
                    documents = loader.load()
                    
                    # Split documents into chunks
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=500,
                        chunk_overlap=50,
                        separators=["\n\n", "\n", " ", ""]
                    )
                    split_docs = text_splitter.split_documents(documents)
                    
                    # Add source file metadata
                    for doc in split_docs:
                        doc.metadata['source_file'] = file.name
                    
                    all_documents.extend(split_docs)
                    
                finally:
                    os.unlink(tmp_path)
            
            if all_documents:
                # Generate embeddings
                texts = [doc.page_content for doc in all_documents]
                embeddings = embedding_manager.generate_embedding(texts)
                
                # Add to vector store
                vectorstore.add_documents(all_documents, embeddings)
                
                st.sidebar.success(f"✅ Successfully processed {len(uploaded_files)} file(s)")
                st.sidebar.info(f"📄 Added {len(all_documents)} document chunks to vector store")
                st.rerun()  # Refresh to update doc count
            else:
                st.sidebar.warning("No documents were extracted from the uploaded files")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display sources if available
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Sources"):
                for i, source in enumerate(message["sources"], 1):
                    if source.get('page') > 0:
                        st.markdown(f"**Source:** {source.get('source')}")
                        st.caption(f"Page: {source.get('page', 'N/A')} | Score: {source['score']:.3f}")
                        st.text(source['preview'] if 'preview' in source else source.get('content', '')[:200] + "...")
                        st.divider()

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Get answer from RAG pipeline
                result = rag_pipeline.query(prompt)
                
                # Display answer
                st.markdown(result['answer'])
                
                # Display sources
                if result.get('sources'):
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(result['sources'], 1):
                            st.markdown(f"**Source {i}:** {source.get('source', 'unknown')}")
                            st.caption(f"Page: {source.get('page', 'N/A')} | Score: {source['score']:.3f}")
                            st.text(source['preview'] if 'preview' in source else source.get('content', '')[:200] + "...")
                            st.divider()
                
                # Add assistant message to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result['answer'],
                    "sources": result.get('sources', [])
                })
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

# Sidebar option to clear chat
st.sidebar.divider()
if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.messages = []
    st.rerun()