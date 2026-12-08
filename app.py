# streamlit wrapper
import os
import sys

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["PROTOBUF_PYTHON_IMPLEMENTATION"] = "python"

# Force Python to prioritize local root directory
root_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root_path)

import streamlit as st
import json
import time
import requests
import logging
import warnings
import faulthandler

faulthandler.enable()
# Suppress protobuf warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
warnings.filterwarnings("ignore", category=FutureWarning)

from chatbot_engine import ChatbotEngine
from chatbot_engine import *
from chatbot_engine import ANSWERING_MODEL_CHOICE

# Streamlit App Configuration
st.set_page_config(
    page_title="Advice Delivered Offline",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Main App
# TODO: Change title
st.title("Offline Disaster Relief")
st.title("sLM + RAG")

# Check Ollama status in sidebar
with st.sidebar:
    st.header("System Status")
    ollama_running, ollama_status = check_ollama_status()

    if ollama_running:
        st.success(f"✅ {ollama_status}")
    else:
        st.error(f"❌ {ollama_status}")
        st.info("Start Ollama with: `ollama serve`")

    # Add cache management
    st.header("Cache Management")
    if st.button("Clear Cache"):
        st.cache_data.clear()
        st.cache_resource.clear()
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.success("Cache cleared!")
        st.rerun()

    # TODO: figure out ways to incorporate model choice
    user_model_choice = st.selectbox("Model:", ANSWERING_MODEL_CHOICE, index=0)


# Cache engine instance so FAISS index loads into memory only ONCE per session
@st.cache_resource
def load_engine():
    with st.spinner("🔄 Loading knowledge base... This may take a moment."):
        return ChatbotEngine()


try:
    engine = load_engine()
    st.success("✅ Knowledge base loaded successfully!")
# TODO: figure out what exception to catch
except Exception as e:
    st.error(f"Failed to initialize engine: {e}")
    st.stop()

# chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# take question from user
if user_question := st.chat_input(
    placeholder="Heatwave safety tips?",
):
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        if not ollama_running:
            st.warning("⚠️ Ollama is not running. Please start Ollama to get responses.")
        else:
            try:
                logging.info(f"Processing user question: {user_question}")
                # Create progress indicator
                progress_bar = st.progress(0)
                status_text = st.empty()

                results = engine.answer(user_question, user_model_choice)

                retrieval_success = results["retrieval_success"]

                if not retrieval_success:
                    st.warning(
                        "❓ No relevant documents found. Try rephrasing your question or using more specific terms."
                    )
                    logging.warning("No documents retrieved for user question")

                context_from_retrieved_docs = results["output"]
                num_of_retrieved_docs = results["retrieval_k"]
                retrieval_time = results["retrieval_time"]
                retrieved_docs = results["retrieved_docs"]
                retrieval_k = results["retrieval_k"]

                progress_bar.progress(75)
                status_text.text("🤖 Generating AI response...")

                model_response = results["output"]
                response_time = results["response_time"]
                response_success = results["response_success"]
                total_latency = results["total_latency"]
                error = (results["error"] if not response_success else None,)

                # Complete progress
                progress_bar.progress(100)
                status_text.text("✅ Response generated!")
                logging.info(f"Total response time: {response_time:2f} seconds")
                logging.info(f"Total latency: {total_latency:2f} seconds")
                logging.info(f"response: {model_response}")

                # Clear progress indicators
                time.sleep(0.5)
                progress_bar.empty()
                status_text.empty()

                # Show response
                st.markdown("### 🎯 Answer")
                # Display assistant response
                with st.chat_message("assistant"):
                    st.markdown(model_response)

                # Save AI response to persistent state
                st.session_state.messages.append(
                    {"role": "assistant", "content": model_response}
                )

                # display performance metrics
                if model_response:
                    col1, col2, col3, col4, col5 = st.columns(5)
                    with col1:
                        try:
                            st.metric("⏱️ Retrieval Time", f"{retrieval_time:.2f}s")
                        except:
                            print("no retrieval time logged")
                    with col2:
                        try:
                            st.metric("Response Time", f"{response_time:.2f}s")
                        except:
                            print("no response time logged")
                    with col3:
                        try:
                            st.metric("Total Latency", f"{total_latency:.2f}s")
                        except:
                            print("no latency logged")
                    with col4:
                        try:
                            st.metric("📚 Sources Found", num_of_retrieved_docs)
                        except:
                            print("no docs retrieved")
                    with col5:
                        st.metric("🤖 Model Used", user_model_choice)

                    # Show debug info in expandable section
                    try:
                        with st.expander("🔍 Source Documents & Debug Info"):
                            if retrieval_success:
                                st.markdown("**Retrieved Documents:**")
                                for doc in retrieved_docs:
                                    try:
                                        st.write(doc)
                                        """
                                        st.write(
                                            doc.metadata.get("filename", "Unknown")
                                        )
                                        st.markdown(
                                            f"*Characters: {doc.metadata.get('char_count', 'N/A')} | Words: {doc.metadata.get('word_count', 'N/A')}*"
                                        )
                                        st.markdown(
                                            f"```\n{doc.page_content[:300]}{'...' if len(doc.page_content) > 300 else ''}\n```"
                                        ) """
                                        st.markdown("---")
                                    except Exception as e:
                                        st.write(f"Document rendering failed: {e}")

                    except:
                        st.markdown("Ask a question to see retrieved documents")

            except Exception as e:
                error_msg = f"Error processing your question: {str(e)}"
                logging.error(error_msg)
                st.error(error_msg)

            with st.expander("🔧 Troubleshooting"):
                st.markdown("""
                        **Common solutions:**
                        1. **Restart the application** - Sometimes a fresh start helps
                        2. **Clear the cache** - Use the sidebar button to clear cached data
                        3. **Check Ollama** - Ensure Ollama is running and responsive
                        4. **Verify data files** - Ensure training data directory exists
                        5. **Update dependencies** - Make sure all packages are up to date
                        """)
