import streamlit as st
import torch
from utils.model_loader import load_depression_model

# --- UI CONFIGURATION ---
st.set_page_config(
    page_title="Ellysium AI | Mental Health Support", 
    page_icon="🧠", 
    layout="centered"
)

st.title("🧠 Ellysium AI: Mental Health Support")
st.markdown("---")
st.info("Fine-tuned Phi-3.5-mini for empathetic and supportive conversations.")

# --- MODEL INITIALIZATION ---
@st.cache_resource
def initialize_bot():
    # Base model ID aur Folder path define karein
    base_model_id = "microsoft/Phi-3.5-mini-instruct"
    # Aapka saved folder jo VS Code sidebar mein dikh raha hai
    adapter_path = "./depression_slm_final" 
    
    # Arguments ke saath call karein
    return load_depression_model(base_model_id, adapter_path)

try:
    with st.spinner("Loading Expert Model... Please wait."):
        model, tokenizer = initialize_bot()
    st.success("Model Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- CHAT HISTORY MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- CHAT LOGIC ---
if prompt := st.chat_input("How are you feeling today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Formatting for the model
        formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>"
        
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=250, 
                temperature=0.7, 
                do_sample=True,
                use_cache=False 
            )
        
        raw_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = raw_response.split("<|assistant|>")[-1].strip()
        
        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# --- FOOTER ---
st.markdown("---")
st.caption("Note: This is an AI research project for education purposes.")