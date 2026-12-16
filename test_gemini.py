from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

response = llm.invoke(
    "In 2 lines, what is a credit card late payment fee?"
)

print(response.content)