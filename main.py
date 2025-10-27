import os
import getpass
import faiss
import shutil

from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# -------------------------------
# 1. API KEY SETUP
# -------------------------------
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = "AIzaSyAbDM5Jkcc_tl0KBVaCDznz1MkLHXkXUlw"

# -------------------------------
# 2. MODEL + EMBEDDINGS
# -------------------------------
model = init_chat_model("google_genai:gemini-2.5-flash")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# -------------------------------
# 3. VECTOR STORE LOADING / CREATION
# -------------------------------
VECTOR_STORE_PATH = "./vector_store"
PDF_PATH = "./hesc101.pdf"

def build_and_save_vector_store():
    print("⚙️ Creating new vector store from PDF...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    all_splits = text_splitter.split_documents(docs)

    embedding_dim = len(embeddings.embed_query("hello world"))
    index = faiss.IndexFlatL2(embedding_dim)

    vector_store = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )

    vector_store.add_documents(all_splits)
    vector_store.save_local(VECTOR_STORE_PATH)
    print("✅ Vector store built and saved successfully!")
    return vector_store


# Try loading; rebuild on failure
if os.path.exists(VECTOR_STORE_PATH):
    print("🔹 Attempting to load saved vector store...")
    try:
        vector_store = FAISS.load_local(
            VECTOR_STORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        print("✅ Loaded vector store successfully!")
    except Exception as e:
        print(f"⚠️ Failed to load vector store: {e}")
        print("🔄 Rebuilding vector store...")
        shutil.rmtree(VECTOR_STORE_PATH, ignore_errors=True)
        vector_store = build_and_save_vector_store()
else:
    vector_store = build_and_save_vector_store()

# -------------------------------
# 4. CREATE RAG CHAIN
# -------------------------------
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

system_prompt = (
    "You are a science teacher of class 8th trained on the 'Crop Production' chapter. "
    "Students will ask you questions, and you will search within the provided vector database. "
    "If you cannot find the answer, say 'Sorry, I do not know the answer.' "
    "Otherwise, explain the answer briefly in 4–5 lines.\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(model, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# -------------------------------
# 5. INTERACTIVE Q&A LOOP
# -------------------------------
print("\n✅ RAG system ready! Ask your Class 8th Science questions.")
print("Type 'exit' or 'quit' to stop.\n")

while True:
    query = input("What is your question? > ").strip()
    if query.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    response = rag_chain.invoke({"input": query})
    print("\n🧠 Answer:", response["answer"])
    print("-" * 80)
