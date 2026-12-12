import os
import time
from typing import List, TypedDict
from dotenv import load_dotenv
from tavily import TavilyClient
# from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, StateGraph
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# --- 1. Initialize Tools (LLM, Embeddings, Web Search) ---
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def get_text(response) -> str:
    """Safely extracts plain text from Gemini's response content."""
    if isinstance(response.content, list):
        return "".join(
            block.get("text", "") for block in response.content if isinstance(block, dict)
        ).strip()
    return str(response.content).strip()

# # --- 2. Temporary Knowledge Base (We will replace this with your PDFs next) ---
# sample_docs = [
#     Document(page_content="LangGraph is a library for building stateful, multi-actor LLM applications using graphs with nodes and edges."),
#     Document(page_content="Corrective RAG (CRAG) evaluates retrieved documents before generation. If documents are irrelevant, it falls back to web search."),
#     Document(page_content="The RAG Triad consists of three evaluation metrics: Context Relevance, Groundedness, and Answer Relevance."),
# ]
# vectorstore = InMemoryVectorStore.from_documents(sample_docs, embeddings)
# retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# # --- 2. Load & Index Local PDFs (Knowledge Base) ---
# print("Loading and indexing PDFs from 'data/'...")
# loader = PyPDFDirectoryLoader("data/")
# raw_docs = loader.load()

# # Split PDF pages into smaller overlapping chunks for accurate retrieval
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# doc_splits = text_splitter.split_documents(raw_docs)
# print(f"Loaded {len(raw_docs)} pages -> Split into {len(doc_splits)} chunks.")

# vectorstore = InMemoryVectorStore.from_documents(doc_splits, embeddings)
# retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# --- 2. Load & Index Local PDFs from 'data/' (with Local Caching & Rate-Limit Handling) ---
VECTORSTORE_PATH = "vectorstore.json"

if os.path.exists(VECTORSTORE_PATH):
    print(f"Loading cached vector store from '{VECTORSTORE_PATH}'...")
    vectorstore = InMemoryVectorStore.load(VECTORSTORE_PATH, embeddings)
else:
    print("Loading and indexing PDFs from 'data/' (first time only)...")
    loader = PyPDFDirectoryLoader("data/")
    raw_docs = loader.load()

    if not raw_docs:
        raise ValueError("No PDF files found in 'data/'. Please add at least one PDF.")

    # Larger chunks = fewer API calls while keeping full GDPR articles intact
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    doc_splits = text_splitter.split_documents(raw_docs)
    print(f"Loaded {len(raw_docs)} pages -> Split into {len(doc_splits)} chunks.")

    vectorstore = InMemoryVectorStore(embeddings)
    batch_size = 80  # Stay safely under Google's 100/min free-tier embedding limit

    for i in range(0, len(doc_splits), batch_size):
        batch = doc_splits[i : i + batch_size]
        print(f"Embedding chunks {i + 1} to {min(i + batch_size, len(doc_splits))} of {len(doc_splits)}...")
        vectorstore.add_documents(batch)
        if i + batch_size < len(doc_splits):
            print("Waiting 65s for free-tier rate limit...")
            time.sleep(65)

    vectorstore.dump(VECTORSTORE_PATH)
    print(f"Saved vector store to '{VECTORSTORE_PATH}' for instant future runs!")

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})




# --- 3. Define Graph State ---
class GraphState(TypedDict):
    question: str
    documents: List[str]
    web_search_needed: bool
    generation: str

# --- 4. Define Graph Nodes ---
def retrieve(state: GraphState):
    print("\n--- [NODE: RETRIEVE] ---")
    docs = retriever.invoke(state["question"])
    return {"documents": [d.page_content for d in docs]}

def grade_documents(state: GraphState):
    print("--- [NODE: GRADE DOCUMENTS] ---")
    filtered_docs = []
    for doc in state["documents"]:
        prompt = (
            f"You are a strict grader. Does the document below contain information "
            f"useful for answering the question?\n\n"
            f"Document: {doc}\nQuestion: {state['question']}\n\n"
            f"Reply with ONLY 'yes' or 'no'."
        )
        score = get_text(llm.invoke(prompt)).lower()
        if "yes" in score:
            print("  -> Grade: RELEVANT")
            filtered_docs.append(doc)
        else:
            print("  -> Grade: NOT RELEVANT (discarded)")

    # Trigger web search if no relevant local documents remain
    return {"documents": filtered_docs, "web_search_needed": len(filtered_docs) == 0}

def web_search(state: GraphState):
    print("--- [NODE: WEB SEARCH (TAVILY FALLBACK)] ---")
    results = tavily.search(query=state["question"], max_results=2)
    web_docs = [r["content"] for r in results.get("results", [])]
    return {"documents": web_docs}

def generate(state: GraphState):
    print("--- [NODE: GENERATE] ---")
    context = "\n\n".join(state["documents"])
    prompt = (
        f"Answer the question concisely using ONLY the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {state['question']}"
    )
    return {"generation": get_text(llm.invoke(prompt))}

# --- 5. Define Conditional Edge (Router) ---
def decide_to_generate(state: GraphState):
    if state["web_search_needed"]:
        print("--- [DECISION: Local docs failed -> Routing to WEB SEARCH] ---")
        return "web_search"
    print("--- [DECISION: Local docs passed -> Routing to GENERATE] ---")
    return "generate"

# --- 6. Build & Compile the Graph ---
workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"web_search": "web_search", "generate": "generate"},
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

# --- 7. Run Tests ---
# if __name__ == "__main__":
#     print("=== TEST 1: Should answer from local docs ===")
#     res1 = app.invoke({"question": "What are the three metrics in the RAG Triad?"})
#     print("ANSWER:", res1["generation"])

#     print("\n=== TEST 2: Should trigger Tavily Web Search ===")
#     res2 = app.invoke({"question": "Who won the latest UEFA Champions League?"})
#     print("ANSWER:", res2["generation"])