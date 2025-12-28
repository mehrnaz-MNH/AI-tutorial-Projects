from langchain_openai.chat_models import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
import os

# Set user agent to avoid warning
os.environ['USER_AGENT'] = 'MyApp/1.0'

llm = ChatOpenAI(
    model="google/gemma-3-4b",
    base_url="http://localhost:1234/v1",
    api_key="no-need"
)

embeddings = OpenAIEmbeddings(
    model="nomic-embed-text-v1.5",
    base_url="http://localhost:1234/v1",
    api_key="no-need",
    check_embedding_ctx_length=False
)

vector_store = InMemoryVectorStore(embeddings)

# Loading documents from the web page
bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs={"parse_only": bs4_strainer},
)
docs = loader.load()

assert len(docs) == 1
print(f"Total characters: {len(docs[0].page_content)}")
print(docs[0].page_content[:500])

# Splitting the doc in smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
all_splits = text_splitter.split_documents(docs)
print(f"All blog posts split into {len(all_splits)} chunks")

doc_ids = vector_store.add_documents(documents=all_splits)
print(f"Added {len(doc_ids)} documents")
print(doc_ids[:3])

# Define the retrieval tool
@tool
def retrieve_context(query: str) -> str:
    """Retrieve relevant context from the blog post about AI agents."""
    docs = vector_store.similarity_search(query=query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in docs
    )
    return serialized

tools = [retrieve_context]

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to a tool that retrieves context from a blog post about AI agents. Use the tool to help answer user queries accurately."),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Create the agent
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Run the query
query = (
    "What is the standard method for Task Decomposition?\n\n"
    "Once you get the answer, look up common extensions of that method."
)

# Execute
result = agent_executor.invoke({"input": query})
print("\n=== FINAL ANSWER ===")
print(result["output"])
