import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

from src.embedding import EmbeddingManager
from src.vector_class import VectorStore
from src.rag_retriver import RAGRetriever


def init_llm() -> ChatGoogleGenerativeAI:
    """Load environment variables and initialize Gemini chat model."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY (or GEMINI_API_KEY) in environment variables.")

    os.environ["GOOGLE_API_KEY"] = api_key
    return ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.1)


def create_sample_text_files(base_dir: str = "data/text_files") -> None:
    """Create sample text files if they do not already exist."""
    os.makedirs(base_dir, exist_ok=True)
    sample_texts = {
        f"{base_dir}/python_intro.txt": (
            "Python Programming Introduction\n\n"
            "Python is a high-level, interpreted programming language known for simplicity and readability."
        ),
        f"{base_dir}/onboarding_notes.txt": (
            "Employee Onboarding Notes\n\n"
            "New hires should review company policies, set up work devices, and complete HR orientation."
        ),
    }
    for filepath, content in sample_texts.items():
        if not os.path.exists(filepath):
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)


def load_text_documents(text_dir: str = "data/text_files") -> list[Document]:
    """Load all .txt files from the text directory."""
    if not Path(text_dir).exists():
        return []
    dir_loader = DirectoryLoader(
        text_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    return dir_loader.load()


def process_all_pdfs(pdf_directory: str = "data/pdf") -> list[Document]:
    """Load all PDF files recursively and attach source metadata."""
    all_documents: list[Document] = []
    pdf_dir = Path(pdf_directory)

    if not pdf_dir.exists():
        print(f"Directory not found: {pdf_directory}")
        return all_documents

    pdf_files = sorted(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")

    for pdf_file in pdf_files:
        print(f"\nProcessing: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()
            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"
            all_documents.extend(documents)
            print(f"  Loaded {len(documents)} pages")
        except Exception as e:
            print(f"  Error loading {pdf_file.name}: {e}")

    print(f"\nTotal PDF pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into overlapping chunks for retrieval."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")
    return split_docs


def extract_text_content(response) -> str:
    """Safely extract text from a LangChain AIMessage response."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts)
    return str(content)


def rag_simple(query: str, retriever: RAGRetriever, llm: ChatGoogleGenerativeAI, top_k: int = 3) -> str:
    """Retrieve relevant chunks and generate a grounded answer."""
    results = retriever.retrieve(query, top_k=top_k)
    if not results:
        return "No relevant context found to answer the question."

    context = "\n\n".join(doc["content"] for doc in results if doc.get("content"))
    if not context.strip():
        return "No relevant context found to answer the question."

    prompt = (
        "Use the following context to answer the question concisely and accurately. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    response = llm.invoke(prompt)
    return extract_text_content(response).strip()


def main() -> None:
    llm = init_llm()

    create_sample_text_files("data/text_files")
    text_docs = load_text_documents("data/text_files")
    pdf_docs = process_all_pdfs("data/pdf")

    all_docs = pdf_docs + text_docs
    if not all_docs:
        raise RuntimeError("No documents found to ingest.")

    chunks = split_documents(all_docs, chunk_size=1000, chunk_overlap=200)
    texts = [doc.page_content for doc in chunks]

    embedding_manager = EmbeddingManager()
    embeddings = embedding_manager.generate_embeddings(texts)

    vector_store = VectorStore()
    vector_store.add_documents(chunks, embeddings)

    rag_retriever = RAGRetriever(vector_store, embedding_manager)

    sample_query = "What is the company leave and travel policy?"
    answer = rag_simple(sample_query, rag_retriever, llm, top_k=3)
    print("\n--- RAG ANSWER ---")
    print(answer)


if __name__ == "__main__":
    main()