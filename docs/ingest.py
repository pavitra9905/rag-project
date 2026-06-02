from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

print("Loading the document.....")
loader= TextLoader("docs\sample.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")
for i , chunk in enumerate(chunks):
    print(f"\nchunks {i+1}:\n{chunk.page_content}")

print("\nLoading embedding model.....")
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

print("\n storing vectors in chromaDB.....")
vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding = embedding_model,
    persist_directory="db"

)

print("\nDone. vector databse is saved in /db folder")
    
