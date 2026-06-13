# ==============================================================================
# PHASE 1: ADVANCED LEVEL - SETUP, MODEL INITIALIZATION & EXPLORATION
# ==============================================================================

# Cell 1: Environment Configuration & Hardware Check
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import pipeline

# Automatically create an output directory to save visual evidence for your submission
os.makedirs("outputs", exist_ok=True)

# Select GPU (CUDA) acceleration if your system supports it, otherwise fallback to CPU
device = 0 if torch.cuda.is_available() else -1
print(f"Execution Environment Status: Using {'GPU (CUDA)' if device == 0 else 'CPU'}")

# ------------------------------------------------------------------------------

# Cell 2: Language Model (LM) Selection & Initialization
print("\n[1/3] Downloading and caching models from Hugging Face Hub...")

# Model A: DistilBERT - Fine-tuned encoder architecture optimized for classification boundaries
classifier = pipeline(
    "sentiment-analysis", 
    model="distilbert-base-uncased-finetuned-sst-2-english", 
    device=device
)

# Model B: GPT-2 - Autoregressive decoder language model optimized for textual progression
generator = pipeline(
    "text-generation", 
    model="gpt2", 
    device=device
)

print("[SUCCESS] Language models loaded safely into memory.")

# ------------------------------------------------------------------------------

# Cell 3: Exploratory Context Testing & Feature Evaluation
print("\n[2/3] Executing contextual analysis evaluations...")

# Specifically curated sample texts to evaluate model boundaries and emotional nuance
sample_inputs = [
    "I absolutely love building machine learning models with ShadowFox!",
    "This bug in my code is incredibly frustrating, and I've spent hours trying to fix it.",
    "The dataset is okay, but it requires a lot of intensive preprocessing."
]

# Run sequence classification metrics
classification_outputs = classifier(sample_inputs)

# Organize extraction telemetry into a structured DataFrame
df_metrics = pd.DataFrame(classification_outputs)
df_metrics['Input_Text'] = sample_inputs

print("\n=== Model Evaluation Matrix (DistilBERT Classification) ===")
print(df_metrics[['Input_Text', 'label', 'score']])

# Test text generation boundaries and creativity
prompt_sequence = "The future of Artificial Intelligence in natural language processing is"
generation_outputs = generator(
    prompt_sequence, 
    max_length=65, 
    num_return_sequences=1, 
    pad_token_id=50256
)

print("\n=== Model Text Generation Output (GPT-2 Autoregressive) ===")
print(generation_outputs[0]['generated_text'])

# ------------------------------------------------------------------------------

# Cell 4: Visualization of Results (Mandatory Advanced Requirement)
print("\n[3/3] Constructing data visualization plots...")

# Styling configuration for publication-ready visual assets
plt.figure(figsize=(10, 5))
sns.set_theme(style="whitegrid")

# Create a clean horizontal probability distribution graph
ax = sns.barplot(
    x='score', 
    y='Input_Text', 
    hue='label', 
    data=df_metrics, 
    palette='viridis'
)

# Typography adjustments
plt.title('Language Model Classification Confidence Probabilities', fontsize=14, pad=15, weight='bold')
plt.xlabel('Prediction Confidence Threshold (0.0 - 1.0)', fontsize=12)
plt.ylabel('Evaluated Text Inputs', fontsize=12)
plt.xlim(0, 1.05)

# Save the visualization figure cleanly to your local outputs folder
plt.tight_layout()
plt.savefig("outputs/confidence_metrics.png", dpi=300)
plt.show()

print("\n[COMPLETE] Visualization compiled and exported to 'outputs/confidence_metrics.png'.")