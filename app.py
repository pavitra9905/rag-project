import streamlit as st
import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Page config ---
st.set_page_config(page_title="RAG Assistant", page_icon="🔍")
st.title("📄 RAG Assistant")
st.caption("Upload a document and ask questions about it")

# --- Load models (cached so they don't reload on every interaction) ---
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return OllamaLLM(model="llama3.2")

embedding_model = load_embedding_model()
llm = load_llm()

# --- File upload ---
st.sidebar.header("Upload Document")
uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF or TXT file",
    type=["pdf", "txt"]
)

if uploaded_file:
    # Save uploaded file to disk
    file_path = os.path.join("uploads", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.sidebar.success(f"Uploaded: {uploaded_file.name}")

    # Load document
    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)

    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(documents)
    st.sidebar.info(f"Document split into {len(chunks)} chunks")

    # Store in ChromaDB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Prompt
    prompt = PromptTemplate.from_template("""
    Use the following context to answer the question.
    If the answer is not in the context, say "I don't know based on the document."

    Context: {context}

    Question: {question}

    Answer:
    """)

    # Chain
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # --- Chat interface ---
    st.subheader("Ask a question about your document")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # User input
    if question := st.chat_input("Ask something..."):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = chain.invoke(question)
                st.write(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

else:
    st.info("👈 Upload a PDF or TXT file from the sidebar to get started")