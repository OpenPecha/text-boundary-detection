"""
Complete Example: Training a Book Section Classifier

Shows how to:
1. Prepare training data
2. Extract features from each section
3. Train a classifier
4. Predict section types on new text
5. Find boundaries automatically
"""

import numpy as np
import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json

# Configuration
DEVICE = "cpu"
MODEL_NAME = "roberta-base"

# Load model once
tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
model = RobertaModel.from_pretrained(MODEL_NAME).eval()
model = model.to(DEVICE)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_sentence_embeddings(text):
    """Get single embedding for a text segment"""
    inputs = tokenizer(text, truncation=True, max_length=512,
                      return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs.to(DEVICE))
    cls_embedding = output.last_hidden_state[0, 0].detach().cpu().numpy()
    return cls_embedding

def extract_features(text):
    """Extract features for classification"""
    sentences = [s.strip() for s in text.split('.') if s.strip()]

    # Basic features
    word_count = len(text.split())
    sentence_count = len(sentences)
    avg_sentence_length = word_count / max(sentence_count, 1)

    # Character features
    uppercase_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    punctuation_ratio = sum(1 for c in text if c in '.,!?;:') / max(len(text), 1)
    digit_ratio = sum(1 for c in text if c.isdigit()) / max(len(text), 1)

    # Embedding-based features
    embeddings = []
    for sent in sentences[:min(5, len(sentences))]:  # Limit to 5 sentences
        try:
            emb = get_sentence_embeddings(sent)
            embeddings.append(emb)
        except:
            continue

    if len(embeddings) > 0:
        embeddings = np.array(embeddings)
        embedding_variance = np.mean(np.var(embeddings, axis=0))
        embedding_magnitude = np.mean(np.linalg.norm(embeddings, axis=1))
    else:
        embedding_variance = 0
        embedding_magnitude = 0

    features = {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'avg_sentence_length': avg_sentence_length,
        'uppercase_ratio': uppercase_ratio,
        'punctuation_ratio': punctuation_ratio,
        'digit_ratio': digit_ratio,
        'embedding_variance': embedding_variance,
        'embedding_magnitude': embedding_magnitude,
    }

    return features

# ============================================================================
# CREATE SYNTHETIC TRAINING DATA
# ============================================================================

def create_training_data():
    """
    Create example training data for each section type
    In practice, you'd load real examples from your book dataset
    """

    training_data = {
        'title': [
            "CHAPTER 1: THE BEGINNING",
            "PART III: THE JOURNEY",
            "BOOK 5: ANCIENT MYSTERIES",
            "Section 2: Historical Context",
            "CHAPTER 12: THE FINAL CHAPTER",
        ],
        'header': [
            "The Quest Begins",
            "Historical Background",
            "Introduction to the Era",
            "Overview of Events",
            "Main Topics",
        ],
        'body': [
            "The ancient library contained millions of manuscripts carefully preserved by generations of scholars. Each text represented hours of painstaking work. The collection grew over centuries, becoming the finest in the known world. John Smith studied the oldest texts with great care, taking notes on their structure and content.",
            "The explorer examined the ruins with meticulous attention. Every stone, every artifact told a story of civilizations past. The walls bore inscriptions in languages long forgotten. Through years of dedicated research, he pieced together the history of the ancient city.",
            "Progress was slow but steady as the team worked through the archaeological site. They documented every find, photographed every detail, and recorded all measurements. The work required patience, precision, and an unwavering commitment to historical accuracy.",
            "In the nineteenth century, many scholars traveled to distant lands seeking knowledge. Their expeditions were dangerous but rewarding. They faced harsh climates, disease, and countless hardships. Yet they persisted, driven by an insatiable curiosity about the world.",
            "The manuscript detailed the construction techniques used in ancient times. Workers labored for decades on massive stone structures. The precision of their work remained unmatched by modern standards. Their legacy endured through the ages.",
        ],
        'intro': [
            "This chapter examines the layout and architecture of the library complex.",
            "The following section discusses the historical evidence found at the site.",
            "In this part, we explore the lives of the explorers who discovered these ruins.",
            "Below, we outline the key findings from our research expedition.",
            "The next section presents the analysis of the artifacts discovered.",
        ],
        'footer': [
            "Page 42 | Archives.org | Retrieved 2024",
            "Page 157 | Historic Documents Collection",
            "Page 89 | Encyclopedia of Ancient Civilizations | Edition 5",
            "Page 302 | The Complete History | Volume 2",
            "References | Bibliography | Page 445",
        ]
    }

    return training_data

# ============================================================================
# TRAIN CLASSIFIER
# ============================================================================

def train_section_classifier():
    """
    Train a RandomForest classifier to identify section types
    """
    print("=" * 70)
    print("TRAINING SECTION CLASSIFIER")
    print("=" * 70)

    # Create training data
    training_data = create_training_data()

    # Extract features
    X = []
    y = []
    feature_names = None

    print("\nExtracting features from training data...")
    for section_type, texts in training_data.items():
        for text in texts:
            features = extract_features(text)
            X.append(list(features.values()))
            y.append(section_type)

            if feature_names is None:
                feature_names = list(features.keys())

    X = np.array(X)
    y = np.array(y)

    print(f"Training samples: {len(X)}")
    print(f"Feature count: {len(feature_names)}")
    print(f"Features: {feature_names}")
    print(f"Classes: {np.unique(y)}")

    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )

    # Train classifier
    print("\nTraining RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    clf.fit(X_train, y_train)

    # Evaluate
    train_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)

    print(f"\nTraining accuracy: {train_score:.3f}")
    print(f"Testing accuracy: {test_score:.3f}")

    print("\nClassification Report:")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Feature importance
    print("\nFeature Importance:")
    for fname, importance in zip(feature_names, clf.feature_importances_):
        if importance > 0:
            print(f"  {fname}: {importance:.4f}")

    return clf, scaler, feature_names

# ============================================================================
# PREDICT ON NEW TEXT
# ============================================================================

def predict_section_type(clf, scaler, feature_names, text):
    """
    Predict the section type of a given text
    """
    features = extract_features(text)
    X = np.array([list(features.values())])
    X_scaled = scaler.transform(X)

    prediction = clf.predict(X_scaled)[0]
    probabilities = clf.predict_proba(X_scaled)[0]

    # Get confidence
    confidence = np.max(probabilities)

    result = {
        'predicted_type': prediction,
        'confidence': confidence,
        'probabilities': dict(zip(clf.classes_, probabilities))
    }

    return result

# ============================================================================
# DETECT BOUNDARIES IN FULL TEXT
# ============================================================================

def detect_boundaries_with_classifier(clf, scaler, feature_names, full_text):
    """
    Split text into sentences, classify each, and find boundaries
    """
    sentences = [s.strip() for s in full_text.split('.') if len(s.strip()) > 10]

    predictions = []
    confidences = []

    for sent in sentences:
        result = predict_section_type(clf, scaler, feature_names, sent)
        predictions.append(result['predicted_type'])
        confidences.append(result['confidence'])

    # Find boundaries (where prediction changes)
    boundaries = []
    for i in range(1, len(predictions)):
        if predictions[i] != predictions[i-1]:
            boundaries.append(i)

    return {
        'sentences': sentences,
        'predictions': predictions,
        'confidences': confidences,
        'boundaries': boundaries
    }

# ============================================================================
# MAIN EXAMPLE
# ============================================================================

if __name__ == "__main__":

    # Train the classifier
    clf, scaler, feature_names = train_section_classifier()

    print("\n" + "=" * 70)
    print("TESTING ON NEW TEXT")
    print("=" * 70)

    # Test on individual sections
    test_texts = {
        'title': "CHAPTER 7: THE DISCOVERY",
        'body': "The explorer moved carefully through the ancient ruins. Each step revealed new wonders. The architecture was unlike anything he had seen before. Years of study had prepared him for this moment, yet nothing could truly prepare him for the reality.",
        'footer': "Page 156 | Archaeological Records | 1885"
    }

    print("\n1. SECTION CLASSIFICATION:")
    for section_type, text in test_texts.items():
        result = predict_section_type(clf, scaler, feature_names, text)
        print(f"\n   Input: {text[:50]}...")
        print(f"   Predicted: {result['predicted_type']} (confidence: {result['confidence']:.3f})")
        print(f"   Probabilities: {result['probabilities']}")

    # Full text with boundaries
    full_page = """
    CHAPTER 5: THE EXPEDITION

    John Smith prepared his equipment with great care. The rope was the finest available. The compass
    had guided him through countless expeditions. Years of experience had taught him that success
    depended entirely on thorough preparation.

    The path ahead was treacherous and unpredictable. Mountain peaks loomed in the distance like
    ancient sentinels. Their snow-capped summits pierced the azure sky. Smith checked his compass
    three times, consulted his weathered maps, and set forth with confidence.

    Page 42 | Encyclopedia of Exploration | 1923
    """

    print("\n2. BOUNDARY DETECTION ON FULL PAGE:")
    results = detect_boundaries_with_classifier(clf, scaler, feature_names, full_page)

    print(f"\n   Found {len(results['boundaries'])} boundaries at sentence positions: {results['boundaries']}")
    print("\n   Sentence-by-sentence predictions:")
    for i, (sent, pred, conf) in enumerate(zip(results['sentences'], results['predictions'], results['confidences'])):
        boundary_marker = " ← BOUNDARY" if i in results['boundaries'] else ""
        print(f"   [{i}] {pred.upper():8s} (conf: {conf:.2f}) | {sent[:60]}...{boundary_marker}")

    print("\n" + "=" * 70)
