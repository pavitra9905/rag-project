from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Step 1: Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Step 2: Load existing vector database
vectorstore = Chroma(
    persist_directory="db",
    embedding_function=embedding_model
)

# Step 3: Load Ollama LLM
llm = OllamaLLM(model="llama3.2")

# Step 4: Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Step 5: Create prompt
prompt = PromptTemplate.from_template("""
Use the following context to answer the question.
If you don't know the answer from the context, say "I don't know".

Context: {context}

Question: {question}

Answer:
""")

# Step 6: Build chain
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Step 7: Ask question
question = "What is RAG and how does it work?"
print(f"\nQuestion: {question}")
print("\nAnswer:")
answer = chain.invoke(question)
print(answer)

# Step 8: Show source chunks
print("\nSource chunks used:")
docs = retriever.invoke(question)
for doc in docs:
    print(f"- {doc.page_content}")