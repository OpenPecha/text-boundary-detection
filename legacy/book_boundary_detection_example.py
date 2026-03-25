"""
Book/Page Boundary Detection Example
Detects boundaries between: Title, Header, Body, Intro, Footer

Adapts techniques from the RoFT project for structural boundary detection
"""

import numpy as np
import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaModel
from scipy.spatial.distance import cdist
from tqdm import tqdm
import matplotlib.pyplot as plt

# Configuration
WINDOW_SIZE = 50  # tokens in sliding window
DEVICE = "cpu"
MODEL_NAME = "roberta-base"

# Load model and tokenizer
tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
model = RobertaModel.from_pretrained(MODEL_NAME).eval()
model = model.to(DEVICE)

# ============================================================================
# TECHNIQUE 1: Intrinsic Dimension (PHD) - Detects Style Changes
# ============================================================================

def prim_tree(adj_matrix, power=1.0):
    """Calculate minimum spanning tree weight"""
    infty = np.max(adj_matrix) + 1.0
    dst = np.ones(adj_matrix.shape[0]) * infty
    visited = np.zeros(adj_matrix.shape[0], dtype=bool)
    ancestor = -np.ones(adj_matrix.shape[0], dtype=int)

    v, s = 0, 0.0
    for i in range(adj_matrix.shape[0] - 1):
        visited[v] = 1
        ancestor[dst > adj_matrix[v]] = v
        dst = np.minimum(dst, adj_matrix[v])
        dst[visited] = infty
        v = np.argmin(dst)
        s += adj_matrix[v][ancestor[v]] ** power
    return s.item()

def calculate_phd(embeddings, min_points=20, max_points=100, alpha=1.0):
    """
    Calculate Persistence Homology Dimension (PHD)

    Higher PHD = more complex/varied embeddings (body text)
    Lower PHD = simpler/more uniform embeddings (title, header, footer)
    """
    if len(embeddings) < min_points:
        return np.nan

    test_n = range(min_points, min(max_points, len(embeddings)), 10)
    lengths = []

    for n in test_n:
        samples = embeddings[np.random.choice(len(embeddings), n, replace=False)]
        mst_weight = prim_tree(cdist(samples, samples), power=alpha)
        lengths.append(mst_weight)

    if len(lengths) < 2:
        return np.nan

    lengths = np.array(lengths)
    x = np.log(np.array(list(test_n)))
    y = np.log(lengths)

    # Linear regression: y = mx + b
    slope = np.polyfit(x, y, 1)[0]
    phd = alpha / (1 - slope) if slope < 1 else np.nan
    return phd

def get_embeddings(text, max_length=512):
    """Extract RoBERTa embeddings for text"""
    inputs = tokenizer(text, max_length=max_length, truncation=True,
                      return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs.to(DEVICE))

    # Remove [CLS] and [SEP] tokens
    embeddings = output.last_hidden_state[0][1:-1].detach().cpu().numpy()
    return embeddings

def sliding_window_phd(text, window_size=50):
    """
    Apply sliding window to detect PHD changes
    Returns array of PHD values, one per window
    """
    embeddings = get_embeddings(text)

    if len(embeddings) < window_size:
        return np.array([calculate_phd(embeddings)])

    phd_scores = []
    for i in range(0, len(embeddings) - window_size + 1, 5):  # stride of 5
        window_emb = embeddings[i:i + window_size]
        phd = calculate_phd(window_emb, min_points=10, max_points=window_size)
        phd_scores.append(phd)

    return np.array(phd_scores)

# ============================================================================
# TECHNIQUE 2: Perplexity-based Detection (Simpler Alternative)
# ============================================================================

def get_sentence_embeddings(text):
    """Get embedding for entire text or sentence"""
    inputs = tokenizer(text, truncation=True, max_length=512,
                      return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs.to(DEVICE))

    # Use CLS token embedding (summary of whole text)
    cls_embedding = output.last_hidden_state[0, 0].detach().cpu().numpy()
    return cls_embedding

def embedding_variance(embeddings_list):
    """
    Measure variance of embeddings
    High variance = diverse text (body)
    Low variance = uniform text (title, footer)
    """
    if len(embeddings_list) < 2:
        return 0

    embeddings = np.array(embeddings_list)
    return np.mean(np.var(embeddings, axis=0))

# ============================================================================
# TECHNIQUE 3: Simple Statistical Features
# ============================================================================

def extract_features(text, sentence_texts):
    """Extract features that indicate text type"""
    features = {}

    # Length features
    features['avg_sentence_length'] = np.mean([len(s.split()) for s in sentence_texts])
    features['text_length'] = len(text.split())

    # Embedding-based features
    embeddings = np.array([get_sentence_embeddings(s) for s in sentence_texts])
    features['embedding_variance'] = embedding_variance(embeddings)
    features['embedding_magnitude'] = np.mean(np.linalg.norm(embeddings, axis=1))

    # Style features
    features['avg_sentence_count'] = len(sentence_texts)
    features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    features['punctuation_ratio'] = sum(1 for c in text if c in '.,!?;:') / max(len(text), 1)

    return features

# ============================================================================
# TECHNIQUE 4: Boundary Detection Pipeline
# ============================================================================

def detect_boundaries(full_text, min_section_length=20):
    """
    Detect boundaries between different sections of text
    Returns: dict with boundary positions and detected section types
    """
    # Split by sentences
    sentences = [s.strip() for s in full_text.replace('\n', ' ').split('.')
                 if s.strip()]

    results = {
        'boundaries': [],
        'section_types': [],
        'phd_scores': [],
        'embedding_vars': []
    }

    # Calculate PHD for sliding windows
    embeddings = get_embeddings(full_text)
    phd_scores = sliding_window_phd(full_text, window_size=WINDOW_SIZE)
    results['phd_scores'] = phd_scores

    # For each sentence, extract features
    section_features = []
    for i, sent in enumerate(sentences):
        if len(sent) < 5:  # Skip very short sentences
            continue

        sent_emb = get_sentence_embeddings(sent)
        features = {
            'sentence_idx': i,
            'length': len(sent.split()),
            'embedding': sent_emb,
        }
        section_features.append(features)

    # Detect boundaries by looking for sharp changes
    if len(section_features) > 2:
        embeddings_array = np.array([f['embedding'] for f in section_features])

        # Calculate distances between consecutive sentences
        distances = []
        for i in range(len(embeddings_array) - 1):
            dist = np.linalg.norm(embeddings_array[i] - embeddings_array[i+1])
            distances.append(dist)

        # Find peaks (likely boundaries)
        distances = np.array(distances)
        threshold = np.mean(distances) + np.std(distances)

        for i, dist in enumerate(distances):
            if dist > threshold:
                results['boundaries'].append(i)
                results['embedding_vars'].append(dist)

    return results, sentences, section_features

# ============================================================================
# TECHNIQUE 5: Classification Example
# ============================================================================

def classify_section(text, sentences):
    """
    Classify a section as: title, header, footer, intro, or body
    Based on features learned from the project's techniques
    """
    if not sentences:
        return 'unknown'

    features = extract_features(text, sentences)

    # Rule-based classification (you can train a classifier instead)
    avg_len = features['avg_sentence_length']
    text_len = features['text_length']
    var = features['embedding_variance']
    upper_ratio = features['uppercase_ratio']

    # Heuristics:
    if text_len < 20 and upper_ratio > 0.3:
        return 'title'
    elif text_len < 50 and var < 0.1:
        return 'header'
    elif text_len < 50 and text_len > 0:
        return 'footer'
    elif avg_len > 15 and var > 0.5:
        return 'body'
    elif avg_len < 15 and var > 0.3:
        return 'intro'
    else:
        return 'body'

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example book page text
    example_text = """
    CHAPTER 3: THE JOURNEY BEGINS

    John Smith, a renowned explorer of the nineteenth century, embarked on his
    most perilous expedition in 1887. The morning sun cast long shadows across
    the misty valleys as he prepared his equipment with meticulous care. Years
    of experience had taught him that success in such ventures depended entirely
    on thorough preparation and unwavering determination.

    The path ahead was treacherous. Mountain peaks loomed in the distance like
    ancient sentinels, their snow-capped summits piercing the azure sky. Smith
    checked his compass twice, consulted his weathered maps, and set forth with
    the confidence of someone who had faced nature's fury before.

    Page 47
    """

    print("=" * 70)
    print("BOOK BOUNDARY DETECTION EXAMPLE")
    print("=" * 70)

    # Detect boundaries
    print("\n1. Detecting boundaries...")
    results, sentences, features = detect_boundaries(example_text)
    print(f"   Found {len(results['boundaries'])} potential boundaries at sentence positions: {results['boundaries']}")

    # Calculate PHD scores
    print("\n2. Intrinsic Dimension (PHD) Analysis:")
    if len(results['phd_scores']) > 0:
        print(f"   PHD scores: {results['phd_scores'][:3]}...")
        print(f"   PHD range: {np.nanmin(results['phd_scores']):.3f} - {np.nanmax(results['phd_scores']):.3f}")

    # Classify sections
    print("\n3. Section Classification:")
    text_sections = example_text.split('\n\n')
    for i, section in enumerate(text_sections):
        if section.strip():
            section_type = classify_section(section, section.split('.'))
            print(f"   Section {i}: [{section_type.upper()}] '{section[:50]}...'")

    # Feature extraction
    print("\n4. Extracted Features (overall):")
    features = extract_features(example_text, sentences)
    for key, value in features.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.4f}")
        else:
            print(f"   {key}: {value}")

    print("\n" + "=" * 70)
