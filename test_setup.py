from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

# 1. Test Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
print("LLM test:", llm.invoke("Say 'Ready for CRAG!' in 3 words.").content)

# 2. Test Tavily Search
search = TavilySearchResults(max_results=1)
print("Tavily test:", search.invoke("What is rag system?")[0]["url"])