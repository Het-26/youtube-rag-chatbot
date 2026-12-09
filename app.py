import streamlit as st
from rag_backend import VideoRAG, extract_video_id, get_embedding_model

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎬")


@st.cache_resource
def load_embedding_model():
    return get_embedding_model()


if "rag" not in st.session_state:
    st.session_state["rag"] = None

if "messages" not in st.session_state:
    st.session_state["messages"] = []

st.sidebar.title("YouTube RAG Chatbot")

video_input = st.sidebar.text_input("YouTube link or video ID", placeholder="https://www.youtube.com/watch?v=...")
language = st.sidebar.selectbox("Transcript language", ["en", "hi"])

if st.sidebar.button("Load video", use_container_width=True):
    try:
        video_id = extract_video_id(video_input)
        with st.spinner("Fetching transcript and building the index..."):
            st.session_state["rag"] = VideoRAG(video_id, language, embedding=load_embedding_model())
        st.session_state["messages"] = []
    except ValueError as error:
        st.sidebar.error(str(error))
    except Exception as error:
        st.sidebar.error(f"Something went wrong: {error}")

rag = st.session_state["rag"]

if rag:
    st.sidebar.video(f"https://www.youtube.com/watch?v={rag.video_id}")
    st.sidebar.caption(f"{len(rag.transcript):,} characters · {len(rag.chunks)} chunks")

    if st.sidebar.button("Summarize video", use_container_width=True):
        st.session_state["messages"].append({"role": "user", "content": "Summarize this video."})
        with st.spinner("Summarizing the full transcript..."):
            summary = rag.summarize()
        st.session_state["messages"].append({"role": "assistant", "content": summary})

st.title("Chat with a YouTube video")

if not rag:
    st.info("Paste a YouTube link in the sidebar and click **Load video** to start.")

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the video", disabled=rag is None)

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer = st.write_stream(rag.stream(question))

    st.session_state["messages"].append({"role": "assistant", "content": answer})
