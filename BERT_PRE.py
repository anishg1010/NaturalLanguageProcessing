#!/usr/bin/env python3
"""
Pre-trained BERT for Sentiment Analysis using Hugging Face Transformers
Complete implementation with training, evaluation, and prediction
"""

pip install torch transformers scikit-learn

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertForSequenceClassification, BertModel
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. SETUP & DATA PREPARATION
# ============================================================================

print("="*70)
print("PRE-TRAINED BERT FOR SENTIMENT ANALYSIS")
print("="*70)

# Sample dataset - Larger dataset for better training
texts = [
    # Positive
    "I love this movie",
    "Excellent story",
    "I love chicken",
    "This is amazing and wonderful",
    "Best experience ever",
    "Absolutely fantastic work",

    # Negative
    "I hate this movie",
    "Mcdonalds is bad",
    "Terrible service and rude staff",
    "This is the worst thing ever",
    "Awful experience never again",
    "I really dislike this product"
]

labels = [
    1, 1, 1, 1, 1, 1,   # Positive
    0, 0, 0, 0, 0, 0    # Negative
]

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n✓ Using device: {device}")
print(f"✓ Dataset size: {len(texts)} samples")

# ============================================================================
# 2. LOAD PRE-TRAINED BERT COMPONENTS
# ============================================================================

print("\n" + "="*70)
print("LOADING PRE-TRAINED BERT")
print("="*70)

# Load tokenizer
print("\nLoading BERT Tokenizer...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
print("✓ Tokenizer loaded")

# Load model for sequence classification
print("Loading BERT Model for Classification...")
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
model.to(device)
print("✓ Model loaded and moved to device")

# ============================================================================
# 3. TOKENIZATION & DATA PREPARATION
# ============================================================================

print("\n" + "="*70)
print("TOKENIZING & PREPARING DATA")
print("="*70)

# Tokenize all texts
print("\nTokenizing texts...")
encoded = tokenizer(
    texts,
    padding=True,           # Pad to same length
    truncation=True,        # Truncate if too long
    max_length=128,         # Max token length
    return_tensors='pt'     # Return PyTorch tensors
)

input_ids = encoded['input_ids']
attention_mask = encoded['attention_mask']
print(f"✓ Input shape: {input_ids.shape}")
print(f"✓ Attention mask shape: {attention_mask.shape}")

# Create dataset and dataloader
dataset = TensorDataset(input_ids, attention_mask, labels)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
print(f"✓ DataLoader created with batch size: 2")

# ============================================================================
# 4. TRAINING SETUP
# ============================================================================

print("\n" + "="*70)
print("TRAINING SETUP")
print("="*70)

# Optimizer and learning rate
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
loss_fn = nn.CrossEntropyLoss()
epochs = 5

print(f"✓ Optimizer: AdamW (lr=2e-5)")
print(f"✓ Loss function: CrossEntropyLoss")
print(f"✓ Epochs: {epochs}")
print(f"✓ Number of batches per epoch: {len(dataloader)}")

# ============================================================================
# 5. TRAINING LOOP
# ============================================================================

print("\n" + "="*70)
print("TRAINING MODEL")
print("="*70 + "\n")

model.train()
training_losses = []

for epoch in range(epochs):
    total_loss = 0
    correct_predictions = 0
    total_samples = 0
    
    for batch_input_ids, batch_attention_mask, batch_labels in dataloader:
        # Move to device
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
        
        # Get predictions
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=1)
        correct_predictions += (predictions == batch_labels).sum().item()
        total_samples += batch_labels.size(0)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct_predictions / total_samples
    training_losses.append(avg_loss)
    
    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2%}")

print("\n✓ Training completed!")

# ============================================================================
# 6. EVALUATION FUNCTION
# ============================================================================

def evaluate_model(texts_eval, labels_eval):
    """Evaluate model on given dataset"""
    model.eval()
    
    encoded_eval = tokenizer(
        texts_eval,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors='pt'
    )
    
    input_ids_eval = encoded_eval['input_ids'].to(device)
    attention_mask_eval = encoded_eval['attention_mask'].to(device)
    labels_eval_tensor = torch.tensor(labels_eval, dtype=torch.long).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids_eval,
            attention_mask=attention_mask_eval,
            labels=labels_eval_tensor
        )
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
        
        # Calculate metrics
        accuracy = accuracy_score(labels_eval, predictions)
        precision = precision_score(labels_eval, predictions)
        recall = recall_score(labels_eval, predictions)
        f1 = f1_score(labels_eval, predictions)
        
        return accuracy, precision, recall, f1, predictions

# Evaluate on training data
print("\n" + "="*70)
print("EVALUATION ON TRAINING DATA")
print("="*70 + "\n")

labels_eval = labels.cpu().numpy()
accuracy, precision, recall, f1, preds = evaluate_model(texts, labels_eval)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# ============================================================================
# 7. PREDICTION FUNCTION
# ============================================================================

def predict_sentiment(text, return_confidence=True):
    """
    Predict sentiment for a single text
    
    Args:
        text (str): Input text to classify
        return_confidence (bool): Whether to return confidence score
    
    Returns:
        tuple: (sentiment, confidence) or sentiment string
    """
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
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        
        pred_class = torch.argmax(logits, dim=1).item()
        confidence = probabilities[0][pred_class].item()
        
        sentiment = "POSITIVE ✓" if pred_class == 1 else "NEGATIVE ✗"
        
        if return_confidence:
            return sentiment, confidence
        else:
            return sentiment

# ============================================================================
# 8. BATCH PREDICTION
# ============================================================================

def predict_batch(texts_list):
    """
    Predict sentiment for multiple texts
    
    Args:
        texts_list (list): List of texts to classify
    
    Returns:
        list: List of (sentiment, confidence) tuples
    """
    model.eval()
    results = []
    
    with torch.no_grad():
        encoded = tokenizer(
            texts_list,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        
        for pred, prob in zip(predictions, probabilities):
            pred_class = pred.item()
            confidence = prob[pred_class].item()
            sentiment = "POSITIVE ✓" if pred_class == 1 else "NEGATIVE ✗"
            results.append((sentiment, confidence))
    
    return results

# ============================================================================
# 9. INFERENCE - SINGLE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("SINGLE TEXT PREDICTIONS")
print("="*70 + "\n")

test_texts_single = [
    "This movie is absolutely amazing and I loved it!",
    "Terrible movie, waste of time and money.",
    "It was okay, nothing special though.",
]

for text in test_texts_single:
    sentiment, confidence = predict_sentiment(text)
    print(f"Text: {text}")
    print(f"Prediction: {sentiment} | Confidence: {confidence:.2%}\n")

# ============================================================================
# 10. INFERENCE - BATCH PREDICTIONS
# ============================================================================

print("="*70)
print("BATCH PREDICTIONS")
print("="*70 + "\n")

test_texts_batch = [
    "I love this! Outstanding!",
    "Absolutely terrible, hated it.",
    "Not bad, pretty good actually.",
    "Worst experience ever!",
    "Excellent movie, highly recommend!",
]

batch_results = predict_batch(test_texts_batch)

for text, (sentiment, confidence) in zip(test_texts_batch, batch_results):
    print(f"Text: {text}")
    print(f"Result: {sentiment} ({confidence:.2%})\n")

# ============================================================================
# 11. SUMMARY STATISTICS
# ============================================================================

print("="*70)
print("TRAINING SUMMARY")
print("="*70)
print(f"\nTotal texts trained: {len(texts)}")
print(f"Positive samples: {sum(labels.cpu().numpy())}")
print(f"Negative samples: {len(labels) - sum(labels.cpu().numpy())}")
print(f"Total epochs: {epochs}")
print(f"Final training loss: {training_losses[-1]:.4f}")
print(f"Initial training loss: {training_losses[0]:.4f}")
print(f"Loss reduction: {((training_losses[0] - training_losses[-1]) / training_losses[0] * 100):.2f}%")

print("\n" + "="*70)
print("✓ BERT SENTIMENT ANALYSIS COMPLETE!")
print("="*70)

# Save model checkpoint (optional)
# model.save_pretrained('./bert_sentiment_model')
# tokenizer.save_pretrained('./bert_sentiment_model')
