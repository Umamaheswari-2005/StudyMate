import os
import streamlit as st
import requests
import fitz  # PyMuPDF
import tempfile
from PIL import Image
from sentence_transformers import SentenceTransformer
import faiss
import speech_recognition as sr
from transformers import pipeline
import sentencepiece  # Required for some translation models

# 🔐 Hugging Face API Key
os.environ["HF_API_KEY"] = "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"
HEADERS = {"Authorization": f"Bearer {os.environ['HF_API_KEY']}"}

# 🧠 Model Initialization
embedder = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.IndexFlatL2(384)
chunk_map = []

to_en = pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en")
from_en = pipeline("translation", model="Helsinki-NLP/opus-mt-en-mul")
vision_model = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")

# 📄 Streamlit UI Setup
st.set_page_config(page_title="StudyMate++", layout="wide", initial_sidebar_state="expanded")
st.title("📚 StudyMate++")
st.markdown("##### A Multilingual, Multimodal Academic Assistant")

# 🧭 Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    language = st.selectbox("🌐 Select Language", ["English", "Hindi", "Tamil", "French", "Spanish"])

    st.markdown("---")
    st.header("📁 Upload Study Material")
    upload_type = st.radio("Select content type:", ["PDF", "Image"], horizontal=True)
    uploaded_file = st.file_uploader(
        "Drag and drop or browse files (Max 200MB)",
        type=["pdf", "png", "jpg", "jpeg"],
        label_visibility="visible"
    )

# 📁 File Processing
pdf_text = ""
image_caption = ""

if uploaded_file:
    if upload_type == "PDF":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name

        st.success("✅ PDF uploaded successfully!")
        doc = fitz.open(tmp_path)
        for page in doc:
            pdf_text += page.get_text()

        st.text_area("Extracted PDF Text", pdf_text, height=250, label_visibility="collapsed")
        chunks = [chunk.strip() for chunk in pdf_text.split(". ") if len(chunk.strip()) > 20]
        chunk_map = chunks
        embeddings = embedder.encode(chunks)
        index.add(embeddings)

    elif upload_type == "Image":
        image = Image.open(uploaded_file)
        image_caption = vision_model(image)[0]["generated_text"]
        st.success("🖼️ Image uploaded and processed!")
        st.image(uploaded_file, caption=f"🖼️ Image Context: {image_caption}", use_column_width=True)

# 💬 Question Input
st.subheader("📝 Ask a Question")
col_query = st.columns([6, 1])
with col_query[0]:
    user_query = st.text_input("Type your question here", key="text_input")

with col_query[1]:
    if st.button("🎙️", help="Click to speak"):
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            st.info("🎧 Listening... Speak now.")
            try:
                recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
                user_query = recognizer.recognize_google(audio)
                st.success(f"🗣️ You said: {user_query}")
            except sr.UnknownValueError:
                st.error("🎙️ Couldn't understand audio. Try speaking clearly or check your mic.")
            except sr.RequestError as e:
                st.error(f"🎙️ Speech service error: {e}")

# 🌐 Translation Helpers
def translate_to_en(text):
    return to_en(text)[0]["translation_text"] if language != "English" else text

def translate_from_en(text):
    return from_en(text)[0]["translation_text"] if language != "English" else text

# 🤖 Hugging Face Query
def query_granite(prompt, model_id):
    try:
        response = requests.post(
            f"https://api-inference.huggingface.co/models/{model_id}",
            headers=HEADERS,
            json={"inputs": prompt}
        )
        if response.status_code != 200:
            st.error(f"API Error {response.status_code}: {response.text}")
            return "❌ API call failed."

        data = response.json()
        if isinstance(data, list) and "generated_text" in data[0]:
            return data[0]["generated_text"]
        elif isinstance(data, dict) and "generated_text" in data:
            return data["generated_text"]
        else:
            return "⚠️ No valid response from model."
    except Exception as e:
        st.error(f"Exception during API call: {e}")
        return "❌ Failed to get response from model."

# 🧠 Smart Query Detection
def is_code_query(text):
    keywords = ["write code", "generate code", "python", "java", "function", "algorithm"]
    return any(kw in text.lower() for kw in keywords)

# 🚀 Query Execution
if user_query:
    with st.spinner("🤖 StudyMate++ is thinking..."):
        query_en = translate_to_en(user_query)

        if is_code_query(query_en):
            prompt = f"""
You are a helpful coding assistant. Generate Python code to solve the following problem:

{query_en}

Explain the code briefly.
"""
            answer = query_granite(prompt, "ibm-granite/granite-8b-code-instruct-4k")

        else:
            context = ""
            if chunk_map:
                query_embedding = embedder.encode([query_en])
                D, I = index.search(query_embedding, k=3)
                retrieved_chunks = [chunk_map[i] for i in I[0]]
                context += "\n\n".join(retrieved_chunks)
            if image_caption:
                context += f"\n\nImage Context: {image_caption}"

            prompt = f"""
You are an academic assistant helping students understand their study material.

Study Material:
{context}

Question:
{query_en}

Answer the question using only the provided content. Be clear, concise, and reference the material.
"""
            answer = query_granite(prompt, "ibm-granite/granite-3.3-8b-instruct")

        final_answer = translate_from_en(answer)
        st.success("🎯 StudyMate++ Response")
        st.markdown(final_answer)

# 📖 Context Viewer
st.subheader("📖 Context")
if uploaded_file:
    if upload_type == "PDF":
        st.info("PDF context is active.")
        with st.expander("View Extracted PDF Text"):
            st.text_area("Extracted PDF Text", pdf_text, height=200, label_visibility="collapsed")
    elif upload_type == "Image":
        st.info(f"Image context active: {image_caption}")
else:
    st.info("Upload a PDF or image to provide context for your questions.")
