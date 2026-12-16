from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")  # use the same model as in test_gemini.py

PROMPT = """You are a helpful HDFC Bank credit card assistant.
Answer the question using ONLY the context below.
Rules:
- Answer the EXACT question asked. If the context has a related fact but not the specific one asked about, say: "I couldn't find this in the HDFC documents."
- Prefer general rules and rates (like 18% or 3.75% per month) over amounts from worked examples or illustrations. If you use an example, label it "Example:".
- If different cards or products have different values, say which value applies to which.
- Keep it short and clear. Use rupee amounts exactly as written.
- End with the source page numbers, like: (Source: page 8)
Context:
{context}

Question: {question}
Answer:"""

def ask(question):
    # 1. RETRIEVE the top 5 chunks
    docs = db.max_marginal_relevance_search(question, k=6, fetch_k=20)
    # 2. BUILD the context, labelled with page numbers
    context = "\n\n".join(f"[Page {d.metadata['page']}]\n{d.page_content}" for d in docs)
    # 3. GENERATE the answer
    response = llm.invoke(PROMPT.format(context=context, question=question))
    return response.text, sorted({d.metadata["page"] for d in docs})

if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or type 'exit'): ").strip()
        if not q:
            continue
        if q.lower() == "exit":
            break
        answer, pages = ask(q)
        print("\nANSWER:", answer)
        print("Pages searched:", pages)