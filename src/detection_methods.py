"""
Unified boundary detection methods module.

Extracts implementations from notebooks and consolidates into reusable functions
for evaluating AI text boundary detection across multiple approaches:
- PHD (Persistence Homology Dimension) sliding window
- MLE (Maximum Likelihood Estimation) via skdim
- L2 embedding distance between consecutive sentences
- RandomForest on statistical features
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import bisect

# Configuration
MINIMAL_STABLE_LENGTH = 30  # From RoFT notebook
WINDOW_SIZE = 100
DEVICE = os.getenv("TORCH_DEVICE", "cpu")
MODEL_NAME = "roberta-base"

# Global model cache to avoid repeated loading
_MODEL_CACHE = {}


def load_roberta(model_path: str = MODEL_NAME):
    """
    Load RoBERTa tokenizer and model. Cached to avoid double-loading.

    Args:
        model_path: HuggingFace model name or path

    Returns:
        (tokenizer, model) tuple
    """
    global _MODEL_CACHE

    if model_path not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModel.from_pretrained(model_path).eval().to(DEVICE)
        _MODEL_CACHE[model_path] = (tokenizer, model)

    return _MODEL_CACHE[model_path]


def clean_string(input_string: str) -> str:
    """
    Normalize text by removing newlines, special characters, and extra spaces.
    From perplexity.py.
    """
    s = re.sub(r"\n", " ", input_string)
    s = re.sub(r"[^A-Za-z0-9 !\"$%&\'()\*+,-./:;?@^_`~]", "", s)
    s = re.sub(r"[ ]+", " ", s)
    return s.strip()


def split_sentences(combined: str) -> list:
    """
    Split text on '_SEP_' delimiter (used in RoFT dataset).
    Cleans and returns list of up to 10 sentences.

    Args:
        combined: Text with '_SEP_' separators between sentences

    Returns:
        List of cleaned sentence strings (max 10)
    """
    sentences = combined.split('_SEP_')
    sentences = [clean_string(s) for s in sentences if len(clean_string(s)) > 0]
    return sentences[:10]  # Enforce max 10 sentences


def get_token_embeddings(text: str, tokenizer, model) -> np.ndarray:
    """
    Extract token-level embeddings from text using RoBERTa.
    Returns shape (n_tokens, 768), with [CLS] and [SEP] tokens stripped.

    Args:
        text: Input text
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model

    Returns:
        np.ndarray of shape (n_tokens, 768)
    """
    inputs = tokenizer(text, max_length=512, truncation=True, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs.to(DEVICE))

    # Remove [CLS] and [SEP] tokens (first and last)
    embeddings = output.last_hidden_state[0][1:-1].detach().cpu().numpy()
    return embeddings


def get_cls_embedding(text: str, tokenizer, model) -> np.ndarray:
    """
    Extract [CLS] token embedding (sentence representation).

    Args:
        text: Input text
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model

    Returns:
        np.ndarray of shape (768,)
    """
    inputs = tokenizer(text, max_length=512, truncation=True, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs.to(DEVICE))

    # Extract [CLS] token (first token)
    cls_embedding = output.last_hidden_state[0, 0].detach().cpu().numpy()
    return cls_embedding


# ============================================================================
# METHOD A: PHD (Persistence Homology Dimension) Sliding Window
# ============================================================================

def prim_tree(adj_matrix: np.ndarray, power: float = 1.0) -> float:
    """
    Calculate minimum spanning tree weight using Prim's algorithm.
    From roft_sliding_window_counting_PHD.ipynb.

    Args:
        adj_matrix: Distance matrix of shape (n, n)
        power: Exponent to apply to edge weights

    Returns:
        MST weight as float
    """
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

    return float(s)


def calculate_ph_dim(
    W: np.ndarray,
    min_points: int = 40,
    max_points: int = 510,
    point_jump: int = 20,
    alpha: float = 1.0,
    restarts: int = 3,
    resamples: int = 7,
) -> float:
    """
    Calculate Persistence Homology Dimension (PHD) of embeddings.
    Full version from roft_sliding_window_counting_PHD.ipynb with restarts and resamples.

    Higher PHD = more complex/varied embeddings (body text)
    Lower PHD = simpler/uniform embeddings (title, header, footer)

    Args:
        W: Embedding matrix of shape (n_samples, n_features)
        min_points: Minimum number of points to sample
        max_points: Maximum number of points to sample
        point_jump: Jump size for sample sizes
        alpha: Scaling parameter
        restarts: Number of restarts for robustness
        resamples: Number of resamples per sample size

    Returns:
        PHD score as float, or np.nan if unstable
    """
    if len(W) < min_points:
        return np.nan

    m_candidates = []

    for restart in range(restarts):
        test_n = list(range(min_points, min(max_points, len(W)), point_jump))
        if len(test_n) < 2:
            return np.nan

        lengths = []

        for n in test_n:
            resampled_lengths = []
            for _ in range(resamples):
                # Random subsample
                sample_indices = np.random.choice(len(W), n, replace=False)
                samples = W[sample_indices]
                mst_weight = prim_tree(cdist(samples, samples), power=alpha)
                resampled_lengths.append(mst_weight)

            # Use median across resamples
            lengths.append(np.median(resampled_lengths))

        # Linear regression on log-log scale
        x = np.log(np.array(test_n))
        y = np.log(np.array(lengths))

        # OLS regression: slope = (N*sum(xy) - sum(x)*sum(y)) / (N*sum(x^2) - sum(x)^2)
        N = len(x)
        slope = (N * (x * y).sum() - x.sum() * y.sum()) / (N * (x**2).sum() - x.sum()**2)

        if slope < 1:
            phd = alpha / (1 - slope)
            m_candidates.append(phd)

    if len(m_candidates) == 0:
        return np.nan

    return np.mean(m_candidates)


def predict_boundary_phd(
    prompt_body: str,
    gen_body: str,
    tokenizer,
    model,
    window_size: int = WINDOW_SIZE,
    restarts: int = 1,
    resamples: int = 1,
) -> int:
    """
    Predict boundary index using PHD sliding window.

    Args:
        prompt_body: Human-written text (sentences separated by '_SEP_')
        gen_body: AI-generated text (sentences separated by '_SEP_')
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        window_size: Sliding window size in tokens
        restarts: PHD restarts (default 1 for speed, 3 for quality)
        resamples: PHD resamples (default 1 for speed, 7 for quality)

    Returns:
        Predicted boundary sentence index (0-9), or -1 on error
    """
    try:
        # Split sentences to track cumulative token counts
        all_sentences = split_sentences(prompt_body) + split_sentences(gen_body)
        if len(all_sentences) < 2:
            return -1

        # Concatenate text and get embeddings
        full_text = " ".join(all_sentences)
        embeddings = get_token_embeddings(full_text, tokenizer, model)

        if len(embeddings) < window_size:
            # Too short, return middle point
            return len(split_sentences(prompt_body)) // 2

        # Record cumulative token offsets for each sentence
        cumulative_tokens = [0]
        for sent in all_sentences:
            sent_embeddings = get_token_embeddings(sent, tokenizer, model)
            cumulative_tokens.append(cumulative_tokens[-1] + len(sent_embeddings))

        # Sliding window over embeddings
        phd_scores = []
        window_centers = []

        for i in range(0, len(embeddings) - window_size + 1, 5):  # stride of 5
            window_emb = embeddings[i:i + window_size]
            phd = calculate_ph_dim(
                window_emb,
                min_points=10,
                max_points=min(window_size, 100),
                restarts=restarts,
                resamples=resamples,
            )
            if not np.isnan(phd):
                phd_scores.append(phd)
                window_centers.append(i + window_size // 2)

        if len(phd_scores) < 2:
            return len(split_sentences(prompt_body)) // 2

        # Find most significant change in PHD (first derivative)
        phd_array = np.array(phd_scores)
        diffs = np.abs(np.diff(phd_array))
        boundary_window_idx = np.argmax(diffs)
        boundary_token = window_centers[boundary_window_idx]

        # Map token position back to sentence index
        sent_idx = bisect.bisect_left(cumulative_tokens, boundary_token) - 1
        sent_idx = max(0, min(9, sent_idx))

        return int(sent_idx)

    except Exception as e:
        warnings.warn(f"PHD prediction failed: {e}")
        return -1


# ============================================================================
# METHOD B: MLE (Maximum Likelihood Estimation) Sliding Window
# ============================================================================

def predict_boundary_mle(
    prompt_body: str,
    gen_body: str,
    tokenizer,
    model,
    window_size: int = WINDOW_SIZE,
) -> int:
    """
    Predict boundary using MLE (via skdim library).

    Args:
        prompt_body: Human-written text
        gen_body: AI-generated text
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        window_size: Sliding window size

    Returns:
        Predicted boundary sentence index (0-9), or -1 if skdim unavailable
    """
    try:
        from skdim.id import MLE
    except ImportError:
        warnings.warn("skdim not installed. Install with: pip install skdim")
        return -1

    try:
        # Same architecture as PHD but with MLE instead
        all_sentences = split_sentences(prompt_body) + split_sentences(gen_body)
        if len(all_sentences) < 2:
            return -1

        full_text = " ".join(all_sentences)
        embeddings = get_token_embeddings(full_text, tokenizer, model)

        if len(embeddings) < window_size:
            return len(split_sentences(prompt_body)) // 2

        # Cumulative token tracking
        cumulative_tokens = [0]
        for sent in all_sentences:
            sent_embeddings = get_token_embeddings(sent, tokenizer, model)
            cumulative_tokens.append(cumulative_tokens[-1] + len(sent_embeddings))

        # Sliding window
        mle_scores = []
        window_centers = []

        for i in range(0, len(embeddings) - window_size + 1, 5):
            window_emb = embeddings[i:i + window_size]

            if len(window_emb) >= 2:  # MLE needs at least 2 samples
                try:
                    mle_score = MLE().fit(window_emb).dimension_
                    if not np.isnan(mle_score):
                        mle_scores.append(mle_score)
                        window_centers.append(i + window_size // 2)
                except:
                    pass  # Skip windows where MLE fails

        if len(mle_scores) < 2:
            return len(split_sentences(prompt_body)) // 2

        # Find most significant change in MLE
        mle_array = np.array(mle_scores)
        diffs = np.abs(np.diff(mle_array))
        boundary_window_idx = np.argmax(diffs)
        boundary_token = window_centers[boundary_window_idx]

        # Map token back to sentence
        sent_idx = bisect.bisect_left(cumulative_tokens, boundary_token) - 1
        sent_idx = max(0, min(9, sent_idx))

        return int(sent_idx)

    except Exception as e:
        warnings.warn(f"MLE prediction failed: {e}")
        return -1


# ============================================================================
# METHOD C: L2 Embedding Distance
# ============================================================================

def predict_boundary_l2(
    prompt_body: str,
    gen_body: str,
    tokenizer,
    model,
) -> int:
    """
    Predict boundary based on L2 distance between consecutive sentence embeddings.
    Higher distance between sentences i and i+1 suggests a boundary.

    Args:
        prompt_body: Human-written text
        gen_body: AI-generated text
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model

    Returns:
        Predicted boundary sentence index (0-9), or -1 on error
    """
    try:
        all_sentences = split_sentences(prompt_body) + split_sentences(gen_body)

        if len(all_sentences) < 2:
            return -1

        # Get CLS embedding for each sentence
        embeddings = []
        for sent in all_sentences:
            emb = get_cls_embedding(sent, tokenizer, model)
            embeddings.append(emb)

        embeddings = np.array(embeddings)

        # Compute L2 distances between consecutive sentences
        distances = []
        for i in range(len(embeddings) - 1):
            dist = np.linalg.norm(embeddings[i] - embeddings[i + 1])
            distances.append(dist)

        # Boundary is where distance is largest
        if len(distances) == 0:
            return len(split_sentences(prompt_body)) // 2

        boundary_idx = np.argmax(distances)
        boundary_idx = max(0, min(9, boundary_idx))

        return int(boundary_idx)

    except Exception as e:
        warnings.warn(f"L2 prediction failed: {e}")
        return -1


# ============================================================================
# METHOD D: RandomForest on Statistical Features
# ============================================================================

def extract_statistical_features(text: str, tokenizer, model, include_advanced: bool = True) -> dict:
    """
    Extract features from text for ML classification.

    **Basic Features (8):**
    1. word_count - Total words
    2. sentence_count - Number of sentences
    3. avg_sentence_length - Words per sentence
    4. uppercase_ratio - Proportion of uppercase
    5. punctuation_ratio - Proportion of punctuation
    6. digit_ratio - Proportion of digits
    7. embedding_variance - Variance in CLS embeddings
    8. embedding_magnitude - Average embedding L2 norm

    **Advanced Features (2, if include_advanced=True):**
    9. phd_score - Persistence Homology Dimension (text complexity)
    10. mle_score - Maximum Likelihood Estimation (intrinsic dimension)

    Args:
        text: Input text
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        include_advanced: Whether to compute PHD and MLE (slower but more accurate)

    Returns:
        Dict with feature names as keys and values as floats
    """
    sentences = split_sentences(text) if '_SEP_' in text else [text]

    # Word and sentence counts
    words = text.split()
    word_count = len(words)
    sentence_count = len(sentences)
    avg_sentence_length = word_count / max(1, sentence_count)

    # Character ratios
    text_no_space = text.replace(' ', '')
    uppercase_ratio = sum(1 for c in text if c.isupper()) / max(1, len(text))
    punctuation_ratio = sum(1 for c in text if c in '!\".,;:?') / max(1, len(text))
    digit_ratio = sum(1 for c in text if c.isdigit()) / max(1, len(text))

    # Embedding statistics (limit to first 5 sentences to avoid slowdown)
    embedding_variance = 0.0
    embedding_magnitude = 0.0

    try:
        embeddings_list = []
        for sent in sentences[:min(5, len(sentences))]:
            emb = get_cls_embedding(sent, tokenizer, model)
            embeddings_list.append(emb)

        if len(embeddings_list) > 0:
            embeddings_array = np.array(embeddings_list)
            embedding_variance = float(np.mean(np.var(embeddings_array, axis=0)))
            embedding_magnitude = float(np.mean(np.linalg.norm(embeddings_array, axis=1)))
    except:
        pass  # Fallback to 0 if embedding extraction fails

    features = {
        'word_count': float(word_count),
        'sentence_count': float(sentence_count),
        'avg_sentence_length': float(avg_sentence_length),
        'uppercase_ratio': float(uppercase_ratio),
        'punctuation_ratio': float(punctuation_ratio),
        'digit_ratio': float(digit_ratio),
        'embedding_variance': float(embedding_variance),
        'embedding_magnitude': float(embedding_magnitude),
    }

    # Advanced features: PHD and MLE
    if include_advanced:
        try:
            # Get token-level embeddings for sliding window analysis
            token_embeddings = get_token_embeddings(text, tokenizer, model)

            if len(token_embeddings) >= MINIMAL_STABLE_LENGTH:
                # Calculate PHD (sliding window average)
                phd_scores = []
                window_size = min(50, len(token_embeddings) // 2)

                if window_size >= 10:
                    for i in range(0, len(token_embeddings) - window_size + 1, max(1, window_size // 2)):
                        window_emb = token_embeddings[i:i + window_size]
                        phd = calculate_ph_dim(window_emb, min_points=10, max_points=min(window_size, 100),
                                              restarts=1, resamples=1)
                        if not np.isnan(phd):
                            phd_scores.append(phd)

                    if phd_scores:
                        phd_score = float(np.mean(phd_scores))
                    else:
                        phd_score = 0.0
                else:
                    phd_score = 0.0

                features['phd_score'] = phd_score

                # Calculate MLE (sliding window average)
                try:
                    from skdim.id import MLE
                    mle_scores = []

                    for i in range(0, len(token_embeddings) - window_size + 1, max(1, window_size // 2)):
                        window_emb = token_embeddings[i:i + window_size]
                        if len(window_emb) >= 2:
                            try:
                                mle_score = MLE().fit(window_emb).dimension_
                                if not np.isnan(mle_score):
                                    mle_scores.append(mle_score)
                            except:
                                pass

                    if mle_scores:
                        features['mle_score'] = float(np.mean(mle_scores))
                    else:
                        features['mle_score'] = 0.0

                except ImportError:
                    features['mle_score'] = 0.0  # Fallback if skdim not installed
            else:
                features['phd_score'] = 0.0
                features['mle_score'] = 0.0

        except Exception as e:
            warnings.warn(f"Advanced feature extraction failed: {e}")
            features['phd_score'] = 0.0
            features['mle_score'] = 0.0

    return features


def train_random_forest_boundary(df_train: pd.DataFrame, tokenizer, model, use_advanced_features: bool = True):
    """
    Train RandomForest classifier on statistical + advanced features (PHD, MLE).

    **Features used:**
    - 8 basic statistical features
    - 2 advanced features (PHD, MLE) if use_advanced_features=True

    Args:
        df_train: Training DataFrame with 'text' and 'section_type' columns
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        use_advanced_features: Whether to include PHD and MLE scores

    Returns:
        (clf, scaler) tuple: Trained classifier and StandardScaler
    """
    X = []
    y = []
    feature_names = None

    print(f"Extracting features from {len(df_train)} training samples...")

    for idx, row in df_train.iterrows():
        text = row['text']
        features = extract_statistical_features(text, tokenizer, model, include_advanced=use_advanced_features)

        if feature_names is None:
            feature_names = list(features.keys())

        X.append(list(features.values()))
        y.append(row['section_type'])

    X = np.array(X)
    y = np.array(y)

    print(f"Features extracted: {feature_names}")
    print(f"Feature count: {len(feature_names)}")

    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train classifier
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    clf.fit(X_scaled, y)

    # Feature importance
    print("\nFeature Importance:")
    for fname, importance in zip(feature_names, clf.feature_importances_):
        if importance > 0.01:  # Only show significant features
            print(f"  {fname}: {importance:.4f}")

    return clf, scaler


def predict_boundary_rf(
    prompt_body: str,
    gen_body: str,
    clf,
    scaler,
    tokenizer,
    model,
    use_advanced_features: bool = True,
) -> str:
    """
    Predict section type using trained RandomForest classifier.

    Uses same features as training (8 basic + 2 advanced if enabled):
    - Basic: word_count, sentence_count, uppercase_ratio, punctuation_ratio, etc.
    - Advanced: PHD (complexity), MLE (intrinsic dimension)

    Args:
        prompt_body: Text to classify (or leave empty if using gen_body only)
        gen_body: Text to classify (or use as main text)
        clf: Trained RandomForestClassifier
        scaler: Fitted StandardScaler
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        use_advanced_features: Whether to include PHD and MLE scores

    Returns:
        Predicted section type string (e.g., "title", "body", "footer"), or None on error
    """
    try:
        # Use gen_body if prompt_body is empty
        text = gen_body if (not prompt_body or prompt_body.strip() == "") else prompt_body

        features = extract_statistical_features(text, tokenizer, model, include_advanced=use_advanced_features)
        X = np.array([list(features.values())])
        X_scaled = scaler.transform(X)

        prediction = clf.predict(X_scaled)[0]
        confidence = np.max(clf.predict_proba(X_scaled)[0])

        return {
            'prediction': str(prediction),
            'confidence': float(confidence),
        }

    except Exception as e:
        warnings.warn(f"RandomForest prediction failed: {e}")
        return None
