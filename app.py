import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()
st.set_page_config(page_title="HDFC Card Assistant", page_icon="💳")

PROMPT = """You are a helpful HDFC Bank credit card assistant.
Answer the question using ONLY the context below.
Rules:
- If the answer is not in the context, say: "I couldn't find this in the HDFC documents."
- If different cards or products have different values, say which value applies to which.
- Keep it short and clear. Use rupee amounts exactly as written.
- End with the source page numbers, like: (Source: page 8)

Context:
{context}

Question: {question}
Answer:"""

# ---- Load once, reuse on every message ----
@st.cache_resource
def load():
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma(persist_directory="chroma_db", embedding_function=emb)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")  # same model as rag.py
    return db, llm

db, llm = load()

def ask(question):
    docs = db.similarity_search(question, k=5)
    context = "\n\n".join(f"[Page {d.metadata['page']}]\n{d.page_content}" for d in docs)
    answer = llm.invoke(PROMPT.format(context=context, question=question)).text
    return answer, docs

# ---- Sidebar ----
with st.sidebar:
    st.header("💳 About")
    st.write("Answers questions from the **HDFC Credit Card MITC** document using RAG.")
    st.caption("Stack: Gemini · LangChain · ChromaDB · Streamlit")
    if st.button("Clear chat"):
        st.session_state.messages = []

# ---- Chat ----
st.title("HDFC Credit Card Assistant")
st.caption("Ask about fees, interest, card closure and more. Answers come with page sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show the previous messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Handle a new question
if q := st.chat_input("e.g. What is the late payment fee?"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Searching HDFC documents..."):
            answer, docs = ask(q)
        st.markdown(answer)
        with st.expander("📄 View sources"):
            for d in docs:
                st.markdown(f"**Page {d.metadata['page']}**")
                st.caption(d.page_content[:400] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})