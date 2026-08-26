import streamlit as st
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# --- Configuration de la page ---
st.set_page_config(page_title="Nordvik - Support Client IA", page_icon="💬")
st.title("Assistant Support Client (RAG)")
st.write("Posez une question sur les garanties ou les normes. L'IA vous répondra en citant ses sources internes.")

# --- Initialisation du RAG moderne (LCEL) ---
@st.cache_resource
def init_rag_pipeline():
    # 1. Charger les documents
    loader = DirectoryLoader('./nordvik_docs', glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()

    # 2. Découper le texte (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    # 3. Créer les Embeddings et la base vectorielle ChromaDB
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 4. Modèle de génération (Llama 3.2 via Ollama)
    llm = ChatOllama(model="llama3.2", temperature=0)

    # 5. Pipeline moderne sans langchain.chains
    template = """Répondez à la question en vous basant uniquement sur le contexte suivant :
{context}

Question : {question}"""
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever

# --- Interface Utilisateur ---
with st.spinner("Initialisation de la base de connaissances Nordvik..."):
    chain, retriever = init_rag_pipeline()

query = st.text_input("Votre question :", placeholder="Ex: Quelle est la durée de garantie dans l'Union Européenne ?")

if st.button("Rechercher"):
    if query:
        with st.spinner("Recherche dans les documents internes..."):
            # Exécuter la chaîne et récupérer les sources
            response = chain.invoke(query)
            source_docs = retriever.invoke(query)
            
            # Afficher la réponse
            st.subheader("Réponse :")
            st.info(response)
            
            # Afficher les citations (EXIGENCE DE LA GRILLE D'ÉVALUATION)
            st.subheader("Sources citées :")
            for i, doc in enumerate(source_docs):
                source_file = os.path.basename(doc.metadata['source'])
                st.caption(f"**Source {i+1} : {source_file}**")
                st.write(f"> {doc.page_content}")
    else:
            st.warning("Veuillez poser une question.")