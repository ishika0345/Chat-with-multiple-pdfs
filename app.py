import streamlit as st
from PyPDF2 import PdfReader
import os

from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=1000
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    if not text_chunks:
        st.error("No readable text found in PDFs")
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    vectorstore.save_local("faiss_index")
    return vectorstore


def get_conversational_chain(retriever):
    prompt_template="""
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in the provided context just say,"answer is not available in the document",don't provide wrong answer
    Context:\n{context}\n
    Question:\n{question}\n
    Answer:
    """
    model=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
  
    prompt = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    chain = RetrievalQA.from_chain_type(
        llm=model,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt}
    )
    return chain

def user_input(user_question):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    new_db = FAISS.load_local("faiss_index", embeddings,  allow_dangerous_deserialization=True)

    retriever = new_db.as_retriever()
    chain = get_conversational_chain(retriever)

    response = chain.run(user_question)
    st.write("Reply:", response)


def main():
    st.set_page_config(page_title="chat with PDFs")
    st.header("Chat with multiple PDFs:")
    
    user_question = st.text_input("Ask a question about your documents:")

    if user_question:
        user_input(user_question)
    
    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader(
    "Upload your PDFs here",
    accept_multiple_files=True
)


        if st.button("Submit and process"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vectorstore(text_chunks)
                st.success("Done!")

if __name__ == '__main__':
    main()