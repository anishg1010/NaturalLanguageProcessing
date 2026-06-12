#!/usr/bin/env python3
"""
Pre-trained BERT for Sentiment Analysis using Hugging Face Transformers
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# ============================================================================
# 1. SETUP & DATA
# ============================================================================

# Sample dataset
texts = [
    # Positive
    "I love this movie! It's amazing.",
    "Excellent story and acting.",
    "This is absolutely wonderful!",
    "Best experience ever.",
    "I really enjoyed this.",
    "Fantastic work!",
    
    # Negative
    "I hate this movie.",
    "Terrible service and acting.",
    "This is the worst thing ever.",
    "Awful experience, never again.",
    "I really dislike this.",
    "Horrible movie.",
]

labels = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.long)

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# 2. LOAD PRE-TRAINED BERT
# ============================================================================

# Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
model.to(device)

print("✓ Pre-trained BERT loaded successfully")

# ============================================================================
# 3. TOKENIZE & PREPARE DATA
# ============================================================================

# Tokenize all texts
encoded = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors='pt'
)

input_ids = encoded['input_ids']
attention_mask = encoded['attention_mask']

# Create dataset and dataloader
dataset = TensorDataset(input_ids, attention_mask, labels)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

print(f"✓ Data prepared: {len(texts)} samples")

# ============================================================================
# 4. TRAINING
# ============================================================================

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
epochs = 3

model.train()
print(f"\n{'='*60}")
print("TRAINING")
print(f"{'='*60}")

for epoch in range(epochs):
    total_loss = 0
    
    for batch_input_ids, batch_attention_mask, batch_labels in dataloader:
        batch_input_ids = batch_input_ids.to(device)
        batch_attention_mask = batch_attention_mask.to(device)
        batch_labels = batch_labels.to(device)
        
        # Forward pass
        outputs = model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            labels=batch_labels
        )
        loss = outputs.loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

# ============================================================================
# 5. EVALUATION & PREDICTION
# ============================================================================

print(f"\n{'='*60}")
print("PREDICTIONS")
print(f"{'='*60}\n")

model.eval()

test_texts = [
    "This movie is amazing and I loved it!",
    "Terrible movie, waste of time.",
    "Not bad, but could be better."
]

with torch.no_grad():
    test_encoded = tokenizer(
        test_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors='pt'
    )
    
    test_input_ids = test_encoded['input_ids'].to(device)
    test_attention_mask = test_encoded['attention_mask'].to(device)
    
    outputs = model(
        input_ids=test_input_ids,
        attention_mask=test_attention_mask
    )
    
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=1)
    probabilities = torch.softmax(logits, dim=1)

# Print results
for text, pred, prob in zip(test_texts, predictions, probabilities):
    sentiment = "POSITIVE ✓" if pred.item() == 1 else "NEGATIVE ✗"
    confidence = prob[pred.item()].item()
    print(f"Text: {text}")
    print(f"Prediction: {sentiment} (Confidence: {confidence:.2%})\n")

# ============================================================================
# 6. CUSTOM PREDICTION FUNCTION
# ============================================================================

def predict_sentiment(text):
    """Predict sentiment for a single text"""
    model.eval()
    
    with torch.no_grad():
        encoded = tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        pred = torch.argmax(logits, dim=1).item()
        prob = torch.softmax(logits, dim=1)[0][pred].item()
        
        sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"
        return sentiment, prob

# Test custom function
print(f"{'='*60}")
print("CUSTOM FUNCTION TEST")
print(f"{'='*60}\n")

test_text = "I absolutely love this! Best ever!"
sentiment, confidence = predict_sentiment(test_text)
print(f"Text: {test_text}")
print(f"Result: {sentiment} ({confidence:.2%})")
