from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

questions = [
    "What is the late payment fee?",
    "late payment charges slab amount",
    "late fee for Insta Jumbo loan",
]

for q in questions:
    print("\n" + "=" * 70)
    print("QUESTION:", q)
    results = db.similarity_search_with_score(q, k=6)
    for rank, (doc, score) in enumerate(results, 1):
        print(f"\n#{rank}  score={score:.3f}  |  {doc.metadata['source']} page {doc.metadata['page']}")
        print(doc.page_content[:300].replace("\n", " "), "...")