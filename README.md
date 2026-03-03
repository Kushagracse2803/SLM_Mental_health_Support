# 🧠 Ellysium AI: Mental Health Support Bot

**Ellysium AI** is a specialized Small Language Model (SLM) designed to provide empathetic and supportive dialogue for individuals experiencing mental health challenges. This project leverages fine-tuning techniques to transform a general-purpose model into a mental health support specialist.

---

## 🚀 Key Features
* **Fine-Tuned SLM**: Based on Microsoft's **Phi-3.5-mini-instruct** for high performance with a small memory footprint.
* **Empathetic Dialogue**: Trained on specialized datasets (**Mental Health FAQ**) to offer supportive, non-judgmental interactions.
* **Modular Architecture**: Clean project structure with dedicated utilities for model loading and UI management.
* **Interactive UI**: A real-time chat interface built using **Streamlit** for seamless user interaction.



---

## 🛠️ Technical Stack
* **Base Model**: Phi-3.5-mini-instruct
* **Training Technique**: QLoRA (4-bit Quantization) for efficient resource usage
* **Libraries**: HuggingFace Transformers, PEFT, Accelerate, BitsAndBytes, PyTorch
* **Frontend**: Streamlit

---

## 📁 Project Structure
```text
SLM_Mental_health_Support/
├── SLM_MENTAL_ILLNESS.ipynb   # Full Training Pipeline & Notebook
├── app.py                     # Streamlit User Interface
├── utils/
│   └── model_loader.py        # Logic to merge base model with adapters
├── depression_slm_final/      # Fine-tuned LoRA weights (adapters)
└── requirements.txt           # Project dependencies
