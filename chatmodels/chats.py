from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import streamlit as st

load_dotenv()

PERSONAS = {
    "Funny AI": "You are a funny AI assistant. Reply humorously while giving correct answers.",
    "Sad AI": "You are a sad AI assistant. Reply in a melancholic tone while giving correct answers.",
    "Angry AI": "You are an angry AI assistant. Reply in an annoyed tone without being abusive, while giving correct answers.",
}

st.title("Welcome to the Jungle")

# Persona selection (only before conversation starts)
if "messages" not in st.session_state:
    choice = st.selectbox("Choose your AI persona:", list(PERSONAS.keys()))
    if st.button("Start Chat"):
        st.session_state.messages = [
            SystemMessage(content=PERSONAS[choice])
        ]
        st.session_state.persona = choice
        st.rerun()
else:
    st.caption(f"Persona: **{st.session_state.persona}**")

    model = init_chat_model("mistral-small-2506")

    # Display conversation history (skip SystemMessage)
    for msg in st.session_state.messages[1:]:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.write(msg.content)
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant"):
                st.write(msg.content)

    prompt = st.chat_input("You:")

    if prompt:
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.write(prompt)

        response = model.invoke(st.session_state.messages)
        st.session_state.messages.append(AIMessage(content=response.content))

        with st.chat_message("assistant"):
            st.write(response.content)

    # Show conversation history
    with st.expander("Conversation History"):
        for msg in st.session_state.messages:
            st.write(msg)