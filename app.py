import os
import streamlit as st
import pickle
import time
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQAWithSourcesChain


load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY missing in .env file")
    st.stop()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.2
)


st.title("📘 RockyBot — AI Stock & News Research Tool")
st.sidebar.title("🔗 Enter Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_btn = st.sidebar.button("Process URLs")
file_path = "vector_store.pkl"

main_area = st.empty()


if process_btn:
    clean_urls = [u for u in urls if u.strip()]
    if len(clean_urls) == 0:
        st.warning("⚠ Enter at least 1 valid URL")
        st.stop()

    main_area.write("📥 Loading data from URLs...")

    loader = UnstructuredURLLoader(urls=clean_urls)
    data = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    main_area.write("✂ Splitting text into chunks...")
    documents = text_splitter.split_documents(data)

    main_area.write("🧠 Creating embeddings using SentenceTransformer...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(documents, embeddings)

    # Save FAISS index
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

    main_area.write("✅ Processing complete! You can now ask questions.")


query = st.text_input("❓ Ask a question about the article(s):")

if query:
    if not os.path.exists(file_path):
        st.error("❌ No vector store found. Process URLs first.")
        st.stop()

    with open(file_path, "rb") as f:
        vectorstore = pickle.load(f)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    qa_chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    result = qa_chain({"question": query})

    st.subheader("🧾 Answer")
    st.write(result["answer"])

    st.subheader("🔗 Sources")
    st.write(result["sources"])
