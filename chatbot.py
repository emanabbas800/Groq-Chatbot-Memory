from dotenv import load_dotenv
import os
import json
import time
import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser                   
from langchain_core.runnables import RunnableWithMessageHistory

# Setup
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Groq Chatbot", page_icon="🤖", layout="wide")

# ----- Neon CSS -----
st.markdown("""
<style>
            
/* Title */
h1 {
    text-align: center;
    color: #8ae6ff;
    text-shadow: 0 0 18px #00eaff, 0 0 35px #0077ff;
    font-size: 2.6rem !important;
    margin-bottom: 10px;
    letter-spacing: 1px;
}

/* neon bubbles */
.stChatMessage.user {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  color:#e6f7ff; border-radius:14px; padding:12px; margin:8px 0; max-width:68%;
  margin-left:auto; box-shadow: 0 6px 24px rgba(3,7,18,0.6);
}
.stChatMessage.assistant {
  background: linear-gradient(90deg,#7c3aed22,#06b6d422);
  border: 1px solid rgba(124,58,237,0.22);
  color:#f8fbff; padding:12px; border-radius:14px; margin:8px 0; max-width:72%;
  box-shadow: 0 8px 28px rgba(99,102,241,0.06);
}

/* glowing button */
.stButton>button {
  background: linear-gradient(90deg,#7c3aed,#06b6d4) !important;
  color:#fff !important; border:none !important; padding:10px 14px !important; border-radius:12px !important;
  box-shadow: 0 10px 30px rgba(7,3,40,0.6);
}

/* Download button with same style as Clear Chat and Controls */
.stDownloadButton button {
  background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
  color: #fff !important;
  border: none !important;
  padding: 12px 24px !important;
  border-radius: 12px !important;
  box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
  font-weight: 600 !important;
  width: 220px !important;
  transition: all 0.3s ease !important;
  display: flex !important;
  justify-content: center !important;
  margin: 0 auto !important;
}

.stDownloadButton button:hover {
  box-shadow: 0 12px 35px rgba(124,58,237,0.6) !important;
  transform: translateY(-2px) !important;
}

/* Sidebar header styling */
.sidebar-header {
  background: linear-gradient(90deg, #7c3aed, #06b6d4);
  color: white;
  padding: 12px 16px;
  border-radius: 12px;
  margin-bottom: 20px;
  text-align: center;
  font-weight: bold;
  font-size: 18px;
}

/* Developer header styling */
.developer-header {
  background: linear-gradient(90deg, #7c3aed, #06b6d4);
  color: white;
  padding: 10px 16px;
  border-radius: 12px;
  margin: 10px auto 25px auto;
  text-align: center;
  font-weight: bold;
  font-size: 16px;
  max-width: 300px;
}

/* App header in sidebar */
.app-header-sidebar {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 25px;
  padding: 15px;
  background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(6,182,212,0.15));
  border-radius: 12px;
  border: 1px solid rgba(124,58,237,0.2);
}
            
/* Selectbox ka gradient border */
div[data-baseweb="select"] > div {
  border: 0.5px solid !important;
  border-image: linear-gradient(90deg, #7c3aed, #06b6d4) 1 !important;
  background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(6,182,212,0.15)) !important;
}

/* Selectbox focus state */
div[data-baseweb="select"] > div:focus-within {
  border-image: linear-gradient(90deg, #7c3aed, #06b6d4) 1 !important;
  box-shadow: 0 0 8px rgba(124, 58, 237, 0.3) !important;
}

/* Textarea ka border color - Gradient effect */
div[data-baseweb="textarea"] textarea {
  border: 0.5px solid !important;
  border-image: linear-gradient(90deg, #7c3aed, #06b6d4) 1 !important;
}

/* Active portion of slider */
.stSlider > div > div > div > div {
  background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
}

/* Background track */
.stSlider > div > div {
  background: #edf2f7 !important;
  border-radius: 8px;
}

/* Thumb */
.stSlider [role="slider"] {
  background: #7c3aed !important;
  border: 2px solid white !important;
}


/* Make sure download button container is centered */
.stDownloadButton {
  display: flex !important;
  justify-content: center !important;
  width: 160% !important;
}
</style>
""", unsafe_allow_html=True)

# ----- Sidebar with Header and Controls -----
with st.sidebar:
    # App Header in Sidebar
    st.markdown("""
    <div class="app-header-sidebar">
        <div style="width:56px;height:56px;border-radius:12px;background:linear-gradient(45deg,#7c3aed,#06b6d4);display:flex;align-items:center;justify-content:center;color:white;font-weight:800">AI</div>
        <div>
            <div style="font-weight:700;color:#fff;font-size:18px">Groq Engine</div>
            <div style="font-size:12px;color:rgba(255,255,255,0.6)">• Smart Assistant<br>• Neural Processing<br>• AI Conversations</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Controls Header
    st.markdown('<div class="sidebar-header">✨ Model Control Center</div>', unsafe_allow_html=True)
    
    model_name = st.selectbox(
        "Groq Model",
        ["qwen/qwen3-32b","llama-3.1-8b-instant","openai/gpt-oss-20b"], index = 1
    )

    temperature = st.slider("Temperature (Creativity)", 0.2,1.9,0.7)

    max_tokens = st.slider("Max Tokens", 10,600,150)

    system_prompt = st.text_area(
        "System prompt (rules)",
        value = "You are a helpful, concise teaching assistant. Use short, clear explanation."
    )

    st.caption("Tip: Lower temperature for factual task; Raise temperature for brainstorming")

    if st.button("Clear Chat"):
        st.session_state.pop("history",None)
        st.rerun()

# ----- Main Content Area -----
st.title("🚀 Groq Chat-Bot With Memory")
st.markdown('<div class="developer-header">✨ Developed by Eman Abbas</div>', unsafe_allow_html=True)

# Api key guard
if not api_key:
    st.error("Missing GROQ_API_KEY. Add it to your .env.")
    st.stop()

# Initialize single history
if "history" not in st.session_state:
    st.session_state.history = InMemoryChatMessageHistory()

# LLM + Prompt + Chain
llm = ChatGroq(
    model = model_name,
    temperature = temperature,
    max_tokens = max_tokens
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

# Wrap with message history 
chat_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: st.session_state.history,
    input_messages_key = "input",
    history_messages_key = "history"
)

# Render existing conversations
for msg in st.session_state.history.messages:
    role = getattr(msg, "type",None) or getattr(msg, "role","")
    content = msg.content
    if role == "human":
        st.chat_message("user").write(content)
    elif role in ("ai","assistant"):
        st.chat_message("assistant").write(content)

# Handle user turn
user_input = st.chat_input("Type your message....")

if user_input:
    st.chat_message("user").write(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            response_text = chat_with_history.invoke(
                {"input": user_input, "system_prompt": system_prompt},
                config = {"configurable": {"session_id": "default"}},
            )
        except Exception as e:
            st.error(f"Model error: {e}")
            response_text = ""

        typed = ""
        for ch in response_text:
            typed += ch
            placeholder.markdown(typed)

# Download chat history
if st.session_state.history.messages:
    export = []
    for m in st.session_state.history.messages:
        role = getattr(m, "type", None) or getattr(m, "role", "")
        if role == "human":
            export.append({"role": "user","text": m.content})
        elif role in ("ai","assistant"):
            export.append({"role": "assistant","text": m.content})
    
    # Centered download button with columns approach
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.download_button(
            "📥 Download Chat JSON",
            data = json.dumps(export, ensure_ascii = False, indent = 2),
            file_name = "chat_history.json",
            mime = "application/json"
        )