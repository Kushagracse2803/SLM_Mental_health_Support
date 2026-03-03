import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_depression_model(base_model_id, adapter_path):
    # Base model load karna
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    # Tokenizer load karna
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    
    # Trained LoRA Adapters merge karna
    model = PeftModel.from_pretrained(model, adapter_path)
    
    return model, tokenizer