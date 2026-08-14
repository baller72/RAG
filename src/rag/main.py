from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


load_dotenv()


BASE_DIR = Path(__file__).resolve().parents[2]

DOCUMENT_PATH = BASE_DIR / "data" / "documents" / "knowledge.pdf"
CHROMA_PATH = BASE_DIR / "data" / "chroma"


def load_document():
    loader = PyPDFLoader(str(DOCUMENT_PATH))
    documents = loader.load()

    print(f"Pages chargées : {len(documents)}")

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    print(f"Chunks créés : {len(chunks)}")

    return chunks


def create_vectorstore(chunks):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_PATH),
        collection_name="knowledge_base",
    )

    print("Vector store créé.")

    return vectorstore


def create_llm():
    return OllamaLLM(
        model="llama3.2:3b",
    )


def ask_question(vectorstore, llm, question):
    documents = vectorstore.similarity_search(
        question,
        k=4,
    )

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
            Tu es un assistant spécialisé dans la réponse aux questions
            à partir d'une base documentaire.

            Réponds uniquement à partir du contexte fourni.

            Si la réponse ne se trouve pas dans le contexte,
            réponds clairement que l'information n'est pas disponible
            dans les documents.

            Contexte :
            {context}

            Question :
            {question}
            """

    response = llm.invoke(prompt)

    return response


def main():
    documents = load_document()

    chunks = split_documents(documents)

    vectorstore = create_vectorstore(chunks)

    llm = create_llm()

    question = input("\nPose ta question : ")

    answer = ask_question(
        vectorstore,
        llm,
        question,
    )

    print("\nRéponse :")
    print(answer)


if __name__ == "__main__":
    main()