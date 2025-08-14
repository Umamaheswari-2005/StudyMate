import os
import streamlit as st
import requests
import fitz  # PyMuPDF
from PIL import Image
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import speech_recognition as sr
from transformers import pipeline
import sentencepiece

# --- Page Configuration (MUST BE THE FIRST STREAMLIT COMMAND) ---
st.set_page_config(page_title="StudyMate++", layout="wide", initial_sidebar_state="expanded")


# --- Configuration & Secrets ---
# WARNING: Your API key is hardcoded below. This is a security risk.
# For production or shared code, use Streamlit Secrets or environment variables instead.
HF_API_KEY = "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"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}


# --- Model Loading (Cached for Performance) ---

@st.cache_resource
def load_embedder():
    """Loads the sentence embedding model."""
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_translation_pipelines():
    """Loads multilingual translation models from Hugging Face."""
    return {
        "to_en": pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en"),
        "from_en": pipeline("translation", model="Helsinki-NLP/opus-mt-en-mul"),
    }

@st.cache_resource
def load_vision_model():
    """Loads the image captioning model."""
    return pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")


# --- Backend Helper Functions ---

def translate_to_en(text, src_lang):
    if src_lang == "English" or not text.strip(): return text
    try: return translation_pipelines["to_en"](text)[0]["translation_text"]
    except Exception as e: st.error(f"Translation to English failed: {e}"); return text

def translate_from_en(text, target_lang):
    if target_lang == "English" or not text.strip(): return text
    lang_code_map = {"Hindi": ">>hin_Deva<<", "Tamil": ">>tam_Taml<<", "French": ">>fra_Latn<<", "Spanish": ">>spa_Latn<<"}
    token = lang_code_map.get(target_lang)
    if not token: return text
    try:
        formatted_text = f"{token} {text}"
        return translation_pipelines["from_en"](formatted_text)[0]["translation_text"]
    except Exception as e: st.error(f"Translation from English failed: {e}"); return text

def query_llm(prompt, model_id):
    """Sends a query to a Hugging Face Inference API model and returns the text."""
    api_url = f"https://api-inference.huggingface.co/models/{model_id}"
    try:
        response = requests.post(
            api_url,
            headers=HEADERS,
            json={"inputs": prompt, "parameters": {"max_new_tokens": 512, "return_full_text": False}}
        )
        if response.status_code == 503:
             st.error(f"API Error for model '{model_id}': 503 - Service Unavailable. The model is likely loading. Please try again in a few moments.")
             return f"❌ Model '{model_id}' is currently loading. Please wait a minute and resubmit your question."
        
        response.raise_for_status()
        data = response.json()
        
        if isinstance(data, list) and data and "generated_text" in data[0]:
            return data[0]["generated_text"].strip()
        
        st.warning("Could not parse a valid response from the model.")
        st.json(data)
        return "⚠️ No valid response from model."
    except requests.exceptions.HTTPError as http_err:
        error_message = f"❌ API call failed for model '{model_id}'.\n\n**Error:** {http_err.response.status_code} - {http_err.response.reason}.\n\nThis can happen if the model name is incorrect or if the Hugging Face free tier is under heavy load. Please double-check the model name and try again."
        st.error(error_message)
        return error_message
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return "❌ Failed to get response from the model."

def is_code_query(text):
    code_keywords = ["code", "python", "java", "function", "algorithm", "script", "javascript", "c++", "c#", "ruby"]
    return any(keyword in text.lower() for keyword in code_keywords)


def main():
    st.title("📚 StudyMate++")
    st.markdown("##### A Multilingual, Multimodal Academic Assistant")

    if 'faiss_index' not in st.session_state: st.session_state.faiss_index = faiss.IndexFlatL2(384)
    if 'chunk_map' not in st.session_state: st.session_state.chunk_map = []
    if 'pdf_text' not in st.session_state: st.session_state.pdf_text = ""
    if 'image_caption' not in st.session_state: st.session_state.image_caption = ""
    if 'user_query' not in st.session_state: st.session_state.user_query = ""

    with st.sidebar:
        st.header("⚙️ Configuration")
        language = st.selectbox("🌐 Select Language", ["English", "Hindi", "Tamil", "French", "Spanish"])
        st.markdown("---")
        st.header("📁 Upload Study Material")
        upload_type = st.radio("Select content type:", ["PDF", "Image"], horizontal=True)
        uploaded_file = st.file_uploader("Upload your file", type=["pdf", "png", "jpg", "jpeg"], label_visibility="collapsed")

    if uploaded_file:
        st.session_state.pdf_text, st.session_state.image_caption, st.session_state.chunk_map = "", "", []
        st.session_state.faiss_index.reset()
        if upload_type == "PDF":
            with st.spinner("Processing PDF..."):
                file_bytes = uploaded_file.getvalue()
                with fitz.open(stream=file_bytes, filetype="pdf") as doc:
                    pdf_text = "".join(page.get_text() for page in doc)
                st.session_state.pdf_text = pdf_text
                chunks = [chunk.strip() for chunk in pdf_text.replace('\n', ' ').split('.') if len(chunk.strip()) > 20]
                if chunks:
                    st.session_state.chunk_map = chunks
                    embeddings = embedder.encode(chunks)
                    st.session_state.faiss_index.add(np.array(embeddings, dtype=np.float32))
                    st.success("✅ PDF processed successfully!")
                else:
                    st.warning("Could not extract enough text from the PDF.")
        elif upload_type == "Image":
            with st.spinner("Analyzing image..."):
                image = Image.open(uploaded_file)
                st.session_state.image_caption = vision_model(image)[0]["generated_text"]
                st.success("🖼️ Image analysis complete!")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("📝 Ask a Question")
        query_area = st.container()
        with query_area:
            c1, c2 = st.columns([1, 0.15])
            with c1:
                st.session_state.user_query = st.text_area("Type or speak your question:", value=st.session_state.user_query, key="query_text_area", height=100, label_visibility="collapsed")
            with c2:
                st.markdown("##")
                if st.button("🎙️", help="Click to speak"):
                    r = sr.Recognizer()
                    with sr.Microphone() as source:
                        st.info("🎧 Listening...")
                        try:
                            audio = r.listen(source, timeout=5, phrase_time_limit=10)
                            st.session_state.user_query = r.recognize_google(audio)
                            st.rerun()
                        except sr.UnknownValueError: st.error("Audio was unclear. Please try again.")
                        except sr.RequestError as e: st.error(f"Speech service unavailable; {e}")

        if st.button("🚀 Get Answer", use_container_width=True, type="primary") and st.session_state.user_query:
            with st.spinner("🤖 IBM Granite is thinking..."):
                query_en = translate_to_en(st.session_state.user_query, language)
                
                if is_code_query(query_en):
                    st.info("💻 Code query detected. Using IBM Granite Code model.")
                    # *** CORRECT AND VERIFIED GRANITE CODE MODEL FROM YOUR LIST ***
                    model_name = "ibm-granite/granite-8b-code-instruct-4k"
                    prompt = f"You are an expert programming assistant.\n### Instruction:\nGenerate code for the following request: {query_en}\n### Response:"
                else:
                    st.info("🧠 General question detected. Using IBM Granite Instruct model.")
                    # *** CORRECT AND VERIFIED GRANITE GENERAL MODEL FROM YOUR LIST ***
                    model_name = "ibm-granite/granite-3.3-8b-instruct"
                    context = ""
                    if st.session_state.chunk_map:
                        query_embedding = embedder.encode([query_en])
                        _, I = st.session_state.faiss_index.search(np.array(query_embedding, dtype=np.float32), k=3)
                        retrieved = [st.session_state.chunk_map[i] for i in I[0]]
                        context += "### Relevant PDF Content:\n" + "\n\n".join(retrieved)
                    if st.session_state.image_caption:
                        context += f"\n\n### Image Context:\n{st.session_state.image_caption}"
                    
                    prompt = f"""Instruction: Answer the user's question based on the provided context. If the context is not relevant, use your general knowledge.

                    Context:
                    {context if context else 'No context provided.'}
                    
                    Question:
                    {query_en}
                    
                    Answer:
                    """

                answer_en = query_llm(prompt, model_name)
                final_answer = answer_en if answer_en.startswith("❌") else translate_from_en(answer_en, language)
                st.subheader("🎯 StudyMate++ Response")
                st.markdown(final_answer)

    with col2:
        st.subheader("🧠 Context")
        if st.session_state.image_caption:
            if uploaded_file and upload_type == "Image":
                st.image(uploaded_file, caption=f"Identified Context: {st.session_state.image_caption}", use_column_width=True)
            else:
                 st.info(f"Image context active: {st.session_state.image_caption}")
        elif st.session_state.pdf_text:
            st.info("PDF context is active.")
            with st.expander("View Extracted PDF Text"):
                st.text_area("", st.session_state.pdf_text, height=200, label_visibility="collapsed")
        else:
            st.info("Upload a PDF or an image to provide context.")

if __name__ == "__main__":
    if not HF_API_KEY:
        st.error("Hugging Face API key not found! Please set it in your Streamlit secrets or hardcode it.", icon="🔐")
    else:
        embedder = load_embedder()
        translation_pipelines = load_translation_pipelines()
        vision_model = load_vision_model()
        main()
