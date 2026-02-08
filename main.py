from src.core.logging import logger
from src.utils.ollama_manager import OllamaManager
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="System Helper",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        color: #1f77b4;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .response-box {
        background: linear-gradient(135deg, #ffffff 0%, #f8fbff 100%);
        padding: 2em;
        border-radius: 8px;
        border-left: 5px solid #1f77b4;
        box-shadow: 0 2px 8px rgba(31, 119, 180, 0.1);
        font-size: 1.05em;
        line-height: 1.8;
        color: #2c3e50;
        margin: 1em 0;
        transition: box-shadow 0.3s ease;
    }
    .response-box:hover {
        box-shadow: 0 4px 12px rgba(31, 119, 180, 0.15);
    }
    .response-header {
        color: #1f77b4;
        font-weight: 600;
        font-size: 1.1em;
        margin-bottom: 0.5em;
        display: flex;
        align-items: center;
        gap: 0.5em;
    }
    .response-content {
        color: #2c3e50;
        line-height: 1.8;
        word-wrap: break-word;
    }
    .metadata-box {
        background: linear-gradient(135deg, #e8f1f9 0%, #f0f6fb 100%);
        padding: 1.5em;
        border-radius: 8px;
        border-left: 4px solid #0fb3d9;
        margin-top: 1.5em;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
    }
    .metadata-item {
        margin: 0.5em 0;
        color: #34495e;
        font-size: 0.95em;
    }
    .metadata-label {
        color: #1f77b4;
        font-weight: 600;
        display: inline-block;
        min-width: 100px;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">🤖 System Helper</p>', unsafe_allow_html=True)
st.markdown("Ask questions about blog posts from AWS, Cloudflare, LinkedIn, Slack, Stripe, and Uber")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    st.info("System Helper uses AI-powered search to find relevant information from company blog posts.")
    
    if st.button("🔄 Reset Conversation", use_container_width=True):
        if 'history' in st.session_state:
            st.session_state.history = []
        st.rerun()

# Initialize session state for conversation history
if 'history' not in st.session_state:
    st.session_state.history = []

if 'manager' not in st.session_state:
    with st.spinner("Initializing AI manager..."):
        try:
            st.session_state.manager = OllamaManager()
            logger.info("OllamaManager initialized in Streamlit")
        except Exception as e:
            st.error(f"Failed to initialize: {str(e)}")
            logger.error(f"Initialization error: {str(e)}")
            st.stop()

# Query input section
st.subheader("📝 Ask a Question")
user_query = st.text_input(
    "Enter your question:",
    placeholder="e.g., What are the latest security updates from Cloudflare?",
    label_visibility="collapsed"
)

# Submit button
if st.button("🔍 Search", use_container_width=True, type="primary"):
    if user_query.strip():
        logger.info(f"Processing user query: {user_query}")
        
        with st.spinner("Searching and generating response..."):
            try:
                response = st.session_state.manager.chat_with_ollama(user_query)
                
                # Add to history
                st.session_state.history.append({
                    "query": user_query,
                    "response": response
                })
                
                # Display response
                st.markdown("---")
                st.markdown("### 📄 Response")
                
                response_content = response.get("content", "No response")
                response_col = st.container()
                with response_col:
                    st.markdown(
                        f'''<div class="response-box">
                            <div class="response-content">{response_content}</div>
                        </div>''', 
                        unsafe_allow_html=True
                    )
                
                # Display metadata if available
                if response.get("metadata"):
                    st.markdown("### 📌 Source Information")
                    metadata = response["metadata"]
                    
                    metadata_col = st.container()
                    with metadata_col:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Source:** {metadata.get('source_website', 'Unknown')}")
                            st.write(f"**Title:** {metadata.get('title', 'Unknown')}")
                        with col2:
                            if metadata.get('url'):
                                st.markdown(f"[🔗 Read Full Article]({metadata.get('url')})")
                
                logger.info(f"Response displayed successfully for query: {user_query}")
                
            except Exception as e:
                st.error(f"⚠️ Error processing query: {str(e)}")
                logger.error(f"Error processing query: {str(e)}", exc_info=True)
    else:
        st.warning("Please enter a question to search")

# Display conversation history
if st.session_state.history:
    st.markdown("---")
    st.subheader("📚 Conversation History")
    
    for i, item in enumerate(st.session_state.history, 1):
        with st.expander(f"Q{i}: {item['query'][:60]}..."):
            st.markdown(f"**Question:** {item['query']}")
            st.markdown(f"**Answer:** {item['response'].get('content', 'N/A')}")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>"
    "System Helper • Powered by LangChain & Ollama • Data from tech company blogs"
    "</p>",
    unsafe_allow_html=True
)