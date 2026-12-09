import re
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3
MAX_SUMMARY_CHARS = 15000

QA_PROMPT = PromptTemplate(
    template="""You are a helpful assistant that answers questions about a YouTube video.
Answer ONLY from the transcript context below.
If the context is insufficient, just say you don't know.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)

SUMMARY_PROMPT = PromptTemplate(
    template="""You are a helpful assistant.
Summarize the YouTube video transcript below in 5 clear bullet points.
Use ONLY information from the transcript.

Transcript:
{transcript}

Summary:""",
    input_variables=["transcript"],
)

PART_SUMMARY_PROMPT = PromptTemplate(
    template="""Summarize this part of a YouTube video transcript in 3-4 sentences.
Use ONLY information from the text.

Text:
{transcript}

Summary:""",
    input_variables=["transcript"],
)

VIDEO_ID_PATTERN = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


def extract_video_id(url_or_id):
    text = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text):
        return text
    match = VIDEO_ID_PATTERN.search(text)
    if not match:
        raise ValueError("Could not find a video ID. Paste a YouTube link or an 11-character video ID.")
    return match.group(1)


def fetch_transcript(video_id, language="en"):
    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(video_id, languages=[language])
    except TranscriptsDisabled:
        raise ValueError("Captions are turned off for this video.")
    except NoTranscriptFound:
        raise ValueError(f"No transcript in '{language}' for this video. Try another language, for example 'hi'.")
    return " ".join(piece.text for piece in fetched.snippets)


def get_embedding_model():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_llm():
    return ChatGroq(model=LLM_MODEL, temperature=0.2)


def join_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


class VideoRAG:
    def __init__(self, video_id, language="en", embedding=None, llm=None, transcript=None):
        self.video_id = video_id
        self.transcript = transcript or fetch_transcript(video_id, language)

        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        self.chunks = splitter.create_documents([self.transcript])

        embedding = embedding or get_embedding_model()
        self.vector_store = FAISS.from_documents(self.chunks, embedding)
        self.retriever = self.vector_store.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})

        self.llm = llm or get_llm()
        parser = StrOutputParser()

        parallel_chain = RunnableParallel({
            "context": self.retriever | RunnableLambda(join_docs),
            "question": RunnablePassthrough(),
        })
        self.qa_chain = parallel_chain | QA_PROMPT | self.llm | parser
        self.summary_chain = SUMMARY_PROMPT | self.llm | parser
        self.part_summary_chain = PART_SUMMARY_PROMPT | self.llm | parser

    def ask(self, question):
        return self.qa_chain.invoke(question)

    def stream(self, question):
        return self.qa_chain.stream(question)

    def summarize(self):
        if len(self.transcript) <= MAX_SUMMARY_CHARS:
            return self.summary_chain.invoke({"transcript": self.transcript})

        splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_SUMMARY_CHARS, chunk_overlap=0)
        parts = splitter.split_text(self.transcript)
        part_summaries = self.part_summary_chain.batch([{"transcript": part} for part in parts])
        return self.summary_chain.invoke({"transcript": "\n\n".join(part_summaries)})


if __name__ == "__main__":
    rag = VideoRAG("T-D1OfcDW1M")
    print("Chunks:", len(rag.chunks))
    print(rag.ask("What two problems with large language models does the speaker talk about?"))
    print("-" * 60)
    print(rag.summarize())
