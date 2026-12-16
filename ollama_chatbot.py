from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
import streamlit as st
import os

import os
from dotenv import load_dotenv
load_dotenv()

# Langsmith tracking-
os.environ['LANGCHAIN_API_KEY']=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Q&A Chatbot with Ollama"

# prompt template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. please response to the user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question,llm,temperature,max_tokens):
    
    model= ChatOllama(
        model=llm,temperature=temperature,
        num_predict=max_tokens
    )
    output_parser=StrOutputParser()
    chain=prompt|model|output_parser
    answer=chain.invoke({'question':question})
    return answer

## Title of the app-
st.title("Enhanced Q&A Chatbot with Ollama")

# Drop down to select various Groq Models-
llm=st.sidebar.selectbox("Select an  Model",["phi3"])

# adjust response parameter-
temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens=st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)

# Main Interface for user input-
st.write("Go ahead and ask any Questions")
user_input=st.text_input("You:")

if user_input:
    response=generate_response(user_input,llm,temperature,max_tokens)
    st.write(response)

else:
    st.write("Please provide the query")