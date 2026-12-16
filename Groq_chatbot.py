import streamlit as st
import groq
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv

# Langsmith tracking-
os.environ['LANGCHAIN_API_KEY']=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Q&A Chatbot with Groq"


# prompt template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. please response to the user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question,api_key,llm,temperature,max_tokens):
    
    llm=ChatGroq(model=llm, api_key=api_key, temperature=temperature, max_tokens=max_tokens)
    output_parser=StrOutputParser()
    chain=prompt|llm|output_parser
    answer=chain.invoke({'question':question})
    return answer

## Title of the app-
st.title("Enhanced Q&A Chatbot with Groq")

##Sidebar for settings-
st.sidebar.title("Settings")
api_keys=st.sidebar.text_input("Enter your Groq AI API Key:",type="password")

# Drop down to select various Groq Models-
llm=st.sidebar.selectbox("Select a GROQ Model",["openai/gpt-oss-120b","meta-llama/llama-prompt-guard-2-22m","qwen/qwen3.8-27b"])

# adjust response parameter-
temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens=st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)

# Main Interface for user input-
st.write("Go ahead and ask any Questions")
user_input=st.text_input("You:")

if user_input:
    response=generate_response(user_input,api_keys,llm,temperature,max_tokens)
    st.write(response)
elif user_input:
    st.warning("Please enter the GROQ API key in the Sidebar")
    
else:
    st.write("Please provide the query")

