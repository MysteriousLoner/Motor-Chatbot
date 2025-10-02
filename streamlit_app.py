"""
Streamlit Chatbot App
A chatbot interface that answers questions based on knowledge from ChromaDB vector database
using Google's Gemini AI model.
"""

import streamlit as st
import chromadb
import os
# from dotenv import load_dotenv
from google import genai

# Load environment variables
# load_dotenv()

# Initialize Google Gemini client
@st.cache_resource
def init_gemini_client():
    """Initialize the Google Gemini client"""
    # Try to get API key from Streamlit secrets first, then from env
    api_key = st.secrets.get("LLM_API_KEY") if hasattr(st, 'secrets') and "LLM_API_KEY" in st.secrets else os.getenv("LLM_API_KEY")
    if not api_key:
        st.error("Please set your Google Gemini API key in Streamlit secrets or environment variables")
        st.stop()
    client = genai.Client(api_key=api_key)
    return client

# Initialize ChromaDB client
@st.cache_resource
def init_chromadb():
    """Initialize ChromaDB client and collection"""
    # Try to get DB_DIR from Streamlit secrets first, then from env, then use default
    db_dir = st.secrets.get("DB_DIR") if hasattr(st, 'secrets') and "DB_DIR" in st.secrets else os.getenv("DB_DIR", "chromadb")
    
    try:
        client = chromadb.PersistentClient(path=db_dir)
        collection = client.get_collection(name="learning_materials")
        return collection
    except Exception as e:
        st.error(f"Could not load ChromaDB collection: {e}")
        st.error("Please make sure the vector database exists and is accessible.")
        return None

def search_knowledge_base(query, collection, n_results=3):
    """Search the knowledge base for relevant documents"""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )
        return results
    except Exception as e:
        st.error(f"Error searching knowledge base: {e}")
        return None

def generate_response(query, context, gemini_client):
    """Generate response using Gemini AI with retrieved context"""
    prompt = f"""
You are a helpful assistant that answers questions based only on the provided context from learning materials.

Context from knowledge base:
{context}

Question: {query}

Instructions:
- Answer the question based ONLY on the information provided in the context above
- If the context doesn't contain enough information to answer the question, say "I don't have enough information in the knowledge base to answer this question."
- Be concise and accurate
- Cite specific parts of the context when relevant

Answer:
"""
    
    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash-exp",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error generating response: {e}"

def main():
    st.set_page_config(
        page_title="Battlex Tyres Assistant",
        page_icon="🤖",
        layout="wide"
    )

    st.title("Battlex Tyres Assistant")
    st.markdown("Ask questions about Battlex Tyres!")
    
    # Initialize clients
    gemini_client = init_gemini_client()
    collection = init_chromadb()
    
    if collection is None:
        st.stop()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"]):
                        st.markdown(f"**Source {i+1}:** {source['metadata'].get('source', 'Unknown')}")
                        st.markdown(f"*Chunk {source['metadata'].get('chunk', 'N/A')}*")
                        st.markdown(f"```\n{source['document'][:300]}...\n```")
    
    # Accept user input
    if prompt := st.chat_input("Ask a question about the learning materials..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base and generating response..."):
                # Search the knowledge base
                search_results = search_knowledge_base(prompt, collection)
                
                if search_results and search_results['documents'][0]:
                    # Prepare context from search results
                    context = ""
                    sources = []
                    
                    for i, (doc, metadata) in enumerate(zip(search_results['documents'][0], search_results['metadatas'][0])):
                        context += f"Document {i+1}:\n{doc}\n\n"
                        sources.append({"document": doc, "metadata": metadata})
                    
                    # Generate response
                    response = generate_response(prompt, context, gemini_client)
                    
                    # Display response
                    st.markdown(response)
                    
                    # Display sources in an expander
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(sources):
                            st.markdown(f"**Source {i+1}:** {source['metadata'].get('source', 'Unknown')}")
                            st.markdown(f"*Chunk {source['metadata'].get('chunk', 'N/A')}*")
                            st.markdown(f"```\n{source['document'][:300]}...\n```")
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response,
                        "sources": sources
                    })
                else:
                    error_msg = "I couldn't find any relevant information in the knowledge base for your question."
                    st.markdown(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ Information")
        st.markdown("""
        This chatbot answers questions based on the learning materials 
        that have been embedded in the ChromaDB vector database.
        
        **Features:**
        - 🔍 Semantic search through knowledge base
        - 🤖 AI-powered responses using Google Gemini
        - 📚 Source citations for transparency
        - 💬 Chat history preservation
        
        **Note:** The bot can only answer questions based on the 
        information available in the embedded learning materials.
        """)
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
        
        # Display collection info
        try:
            count = collection.count()
            st.metric("Documents in Knowledge Base", count)
        except:
            st.metric("Documents in Knowledge Base", "Error loading")

if __name__ == "__main__":
    main()
