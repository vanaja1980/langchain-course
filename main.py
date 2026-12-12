from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage


load_dotenv()

tavily = TavilySearch()

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return tavily.invoke({"query": query})


# llm = ChatOllama(model="gemma3:270m")
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

tools = [search]
agent = create_agent(model=llm,tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages":HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the india and uk linkedin and list their details")})
    print(result) 

# def main():
#     print("Hello from langchain-course!")
#     information ="""
#     LangChain is a framework for developing applications powered by language models.
#     It can be used for chatbots, Generative Question-Answering (GQA), summarization, and much more.
#     """
#     summary_template = PromptTemplate(
#         input_variables=["information"],
#         template="Please summarize the following information: {information}",
#     )
#     llm = ChatOllama(temperature=0, model="gemma3:270m")
#     chain = summary_template | llm
#     result = chain.invoke({"information": information})
#     print(result.content)

if __name__ == "__main__":
    main()
