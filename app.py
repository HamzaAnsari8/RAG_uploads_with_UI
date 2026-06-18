import streamlit as st
import os
import time
from retr_and_gen import ask_question
from ingest import ingest_single_file

UPLOAD_DIR = "uploads"

if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# PAGE
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Chatbot")
st.markdown("Ask questions from your documents")

# SESSION STATE
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

# FILE UPLOAD
st.sidebar.header("Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF / TXT / DOCX",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True
)

# AUTO INGESTION 
if uploaded_files:
    for file in uploaded_files:

        if file.name in st.session_state.processed_files:
            continue  # skip already processed in this session

        file_path = os.path.join(UPLOAD_DIR, file.name)

        # Save file
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())

        # Ingest
        with st.spinner(f"Processing {file.name}..."):
            ingest_single_file(file_path, file.name)

        # mark as processed
        st.session_state.processed_files.add(file.name)

    st.sidebar.success("Files uploaded & processed successfully!")

# USER INPUT 
query = st.chat_input("Ask something...")

if query:
    st.session_state.chat_history.append(("user", query))

    with st.spinner("Thinking..."):
        time.sleep(2)  # prevents Gemini rate limit
        response = ask_question(query)

    answer = response["answer"]
    sources = response["sources"]

    st.session_state.chat_history.append(("bot", answer, sources))

# DISPLAY CHAT
for item in st.session_state.chat_history:

    if item[0] == "user":
        with st.chat_message("user"):
            st.write(item[1])

    else:
        answer = item[1]
        sources = item[2]

        with st.chat_message("assistant"):

            # STREAMING ANSWER
            placeholder = st.empty()
            streamed_text = ""

            for word in answer.split():
                streamed_text += word + " "
                placeholder.markdown(streamed_text)
                time.sleep(0.02)

            # SOURCES
            if sources:
                st.markdown("### 📚 Sources")

                src_placeholder = st.empty()
                src_text = ""

                for src in sources:
                    src_text += f"- {src}\n"
                    src_placeholder.markdown(src_text)
                    time.sleep(0.05)