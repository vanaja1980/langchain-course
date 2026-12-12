from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information ="""
    LangChain is a framework for developing applications powered by language models.
    It can be used for chatbots, Generative Question-Answering (GQA), summarization, and much more.
    """
    summary_template = PromptTemplate(
        input_variables=["information"],
        template="Please summarize the following information: {information}",
    )
    llm = ChatOllama(temperature=0, model="gemma3:270m")
    chain = summary_template | llm
    result = chain.invoke({"information": information})
    print(result.content)

if __name__ == "__main__":
    main()
