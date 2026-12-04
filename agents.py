from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search , scrape_url
from dotenv import load_dotenv,find_dotenv

load_dotenv(find_dotenv())

llm = ChatGroq(model="openai/gpt-oss-20b",temperature=0)

def build_search_agent():
    return create_agent(
        model=llm,
        tools = [web_search]
    )

def build_reader_agent():
    return create_agent(
        model=llm,
        tools = [scrape_url]
    )

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "you are a expert reseach writer. write clear , structure and insightful research report"),
    ("human","""Write a detailed research report based on the topic below.

Topic : {topic}
Research Gathered : {research}
Structure the report as:
- Introduction
- key Findings (minimum 3 well explained points)
- Conclusion
- Sources (list all the sources used in the research)
Be detailed, factual and professional.
"""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and contructive research critic. Be honest and specific."),
    ("human","""Review the research report below and evaluate it strickly.
Report : {report}
Respond in this exact format:
Score: x/10
Strenghts: 
- ...
- ...
Areas for improvement:
- ...
- ...
One line verdict: ...
    """)

])
critic_chain = critic_prompt | llm | StrOutputParser()