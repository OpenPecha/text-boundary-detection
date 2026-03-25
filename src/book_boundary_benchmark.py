"""
Book/Page Boundary Detection: Unified Benchmark

Compares two approaches:
1. Semi-Rule-Based + Semi-AI: Statistical features + RandomForest
2. Fully AI-Based: Google Gemini semantic understanding

Both approaches evaluated on same labeled book page data.
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

from detection_methods import (
    load_roberta,
    extract_statistical_features,
    train_random_forest_boundary,
    predict_boundary_rf,
)

try:
    from gemini_boundary_detector import predict_boundary_gemini
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from claude_boundary_detector import predict_boundary_claude
    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False


# ============================================================================
# APPROACH A: Semi-Rule-Based + Semi-AI
# ============================================================================

class SemiRuleBasedApproach:
    """
    Approach A: Statistical Features + PHD/MLE + RandomForest

    Combines:
    - 8 statistical features (word count, punctuation, etc.)
    - 2 advanced features: PHD (complexity) and MLE (intrinsic dimension)
    - RandomForest classifier trained on these 10 features
    """

    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model
        self.clf = None
        self.scaler = None
        self.feature_names = None

    def train(self, df_train):
        """Train RandomForest with advanced features on training data"""
        print("\n" + "=" * 70)
        print("[APPROACH A] Semi-Rule-Based + Advanced Metrics")
        print("Features: 8 Basic + 2 Advanced (PHD, MLE) + Sliding Window")
        print("=" * 70)

        # Train RandomForest (with advanced features enabled)
        self.clf, self.scaler = train_random_forest_boundary(
            df_train, self.tokenizer, self.model, use_advanced_features=True
        )

        # Get feature names
        self.feature_names = list(extract_statistical_features(
            df_train.iloc[0]['text'], self.tokenizer, self.model, include_advanced=True
        ).keys())

        print(f"[OK] Total features: {len(self.feature_names)}")
        print(f"[OK] Classes: {self.clf.classes_}")

    def predict(self, text):
        """Predict section type for a text segment"""
        if self.clf is None:
            return None

        try:
            result = predict_boundary_rf(
                text, "", self.clf, self.scaler, self.tokenizer, self.model,
                use_advanced_features=True
            )

            if result is None:
                return None

            return result

        except Exception as e:
            warnings.warn(f"Approach A prediction failed: {e}")
            return None

    def evaluate(self, df_test):
        """Evaluate on test set"""
        y_true = []
        y_pred = []
        confidences = []

        print("\n[APPROACH A] Evaluating on test set...")

        for _, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Approach A"):
            result = self.predict(row['text'])

            if result is None:
                continue

            y_true.append(row['section_type'])
            y_pred.append(result['prediction'])
            confidences.append(result['confidence'])

        if len(y_pred) == 0:
            return None

        return {
            'approach': 'Approach A: Semi-Rule-Based + Advanced',
            'y_true': np.array(y_true),
            'y_pred': np.array(y_pred),
            'confidences': np.array(confidences),
            'n_evaluated': len(y_pred),
        }


# ============================================================================
# APPROACH B: Fully AI-Based
# ============================================================================

class FullyAIBasedApproach:
    """
    Approach B: Fully AI-Based with Gemini LLM Prompting

    Uses Google Gemini with few-shot learning:
    - Learns from 3-5 labeled examples
    - Prompts Gemini to classify text based on semantic understanding
    - No manual feature engineering
    """

    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.few_shot_examples = []
        self.section_types = []

    def train(self, df_train):
        """Select diverse few-shot examples from training data"""
        print("\n" + "=" * 70)
        print("[APPROACH B] Fully AI-Based (Gemini LLM Prompting)")
        print("=" * 70)

        if not self.api_key:
            warnings.warn("No GOOGLE_API_KEY. Approach B will not work.")
            return False

        if not GEMINI_AVAILABLE:
            warnings.warn("google-generativeai not installed. Approach B will not work.")
            return False

        # Select one diverse example per class
        section_types = df_train['section_type'].unique()
        self.section_types = list(section_types)

        for section_type in section_types:
            examples = df_train[df_train['section_type'] == section_type]
            if len(examples) > 0:
                # Pick first/representative example
                example_text = examples.iloc[0]['text']
                self.few_shot_examples.append({
                    'text': example_text,
                    'type': section_type,
                })

        print(f"[OK] Selected {len(self.few_shot_examples)} few-shot examples")
        print(f"[OK] Section types: {self.section_types}")
        return True

    def predict(self, text):
        """Predict section type using Gemini semantic understanding"""
        if not self.api_key or not self.few_shot_examples:
            return None

        try:
            # Build prompt with few-shot examples
            section_types_str = ', '.join(self.section_types)

            prompt = f"""You are an expert at identifying text sections in books and documents.

TASK: Classify the given text as one of these section types: {section_types_str}

EXAMPLES:
"""
            for example in self.few_shot_examples:
                prompt += f"\nSection type: {example['type'].upper()}\nText: {example['text'][:150]}\n"

            prompt += f"""\nNow classify this text:
Text: {text[:300]}

RESPOND: Output ONLY one of these section types, nothing else: {section_types_str}"""

            # Call Gemini
            import google.generativeai as genai
            import time

            genai.configure(api_key=self.api_key)
            model = genai.GenerativeModel('gemini-1.5-flash')

            try:
                response = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.0,
                        max_output_tokens=20,
                    ),
                    timeout=15,
                )
            except Exception as api_error:
                if "429" in str(api_error) or "ResourceExhausted" in str(api_error):
                    # Rate limited - wait and retry
                    time.sleep(1)
                    response = model.generate_content(
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=0.0,
                            max_output_tokens=20,
                        ),
                        timeout=15,
                    )
                else:
                    raise

            # Parse response
            response_text = response.text.strip().lower()

            # Find best matching category
            prediction = None
            for section_type in self.section_types:
                if section_type.lower() in response_text:
                    prediction = section_type
                    break

            # Fallback to first class if no match
            if prediction is None:
                prediction = self.section_types[0]

            # Confidence: check if response matches exactly
            is_exact_match = response_text in [s.lower() for s in self.section_types]
            confidence = 0.95 if is_exact_match else 0.70

            return {
                'prediction': str(prediction),
                'confidence': float(confidence),
            }

        except Exception as e:
            warnings.warn(f"Approach B prediction failed: {e}")
            return None

    def evaluate(self, df_test):
        """Evaluate on test set with rate limiting"""
        y_true = []
        y_pred = []
        confidences = []

        print("\n[APPROACH B] Evaluating on test set (with API rate limiting)...")

        for idx, (_, row) in enumerate(tqdm(df_test.iterrows(), total=len(df_test), desc="Approach B")):
            result = self.predict(row['text'])

            if result is None:
                continue

            y_true.append(row['section_type'])
            y_pred.append(result['prediction'])
            confidences.append(result['confidence'])

            # Rate limiting for API (conservative: 1 sec per request)
            import time
            time.sleep(1.0)

        if len(y_pred) == 0:
            return None

        return {
            'approach': 'Approach B: Fully AI-Based (Gemini)',
            'y_true': np.array(y_true),
            'y_pred': np.array(y_pred),
            'confidences': np.array(confidences),
            'n_evaluated': len(y_pred),
        }


# ============================================================================
# APPROACH C: Claude-Based AI (Alternative to Gemini)
# ============================================================================

class ClaudeBasedApproach:
    """
    Approach C: Fully AI-Based with Claude LLM Prompting

    Uses Anthropic's Claude with few-shot learning:
    - Learns from 3-5 labeled examples
    - Prompts Claude to classify text based on semantic understanding
    - No manual feature engineering
    - Alternative to Gemini approach
    """

    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.few_shot_examples = []
        self.section_types = []

    def train(self, df_train):
        """Select diverse few-shot examples from training data"""
        print("\n" + "=" * 70)
        print("[APPROACH C] Fully AI-Based (Claude LLM Prompting)")
        print("=" * 70)

        if not self.api_key:
            warnings.warn("No ANTHROPIC_API_KEY. Approach C will not work.")
            return False

        if not CLAUDE_AVAILABLE:
            warnings.warn("anthropic not installed. Approach C will not work.")
            return False

        # Select one diverse example per class
        section_types = df_train['section_type'].unique()
        self.section_types = list(section_types)

        for section_type in section_types:
            examples = df_train[df_train['section_type'] == section_type]
            if len(examples) > 0:
                # Pick first/representative example
                example_text = examples.iloc[0]['text']
                self.few_shot_examples.append({
                    'text': example_text,
                    'type': section_type,
                })

        print(f"[OK] Selected {len(self.few_shot_examples)} few-shot examples")
        print(f"[OK] Section types: {self.section_types}")
        return True

    def predict(self, text):
        """Predict section type using Claude semantic understanding"""
        if not self.api_key or not self.few_shot_examples:
            return None

        try:
            return predict_boundary_claude(
                text,
                self.few_shot_examples,
                self.section_types,
                api_key=self.api_key,
            )

        except Exception as e:
            warnings.warn(f"Approach C prediction failed: {e}")
            return None

    def evaluate(self, df_test):
        """Evaluate on test set with rate limiting"""
        y_true = []
        y_pred = []
        confidences = []

        print("\n[APPROACH C] Evaluating on test set (with API rate limiting)...")

        for idx, (_, row) in enumerate(tqdm(df_test.iterrows(), total=len(df_test), desc="Approach C")):
            result = self.predict(row['text'])

            if result is None:
                continue

            y_true.append(row['section_type'])
            y_pred.append(result['prediction'])
            confidences.append(result['confidence'])

            # Rate limiting for API (conservative: 0.5 sec per request)
            import time
            time.sleep(0.5)

        if len(y_pred) == 0:
            return None

        return {
            'approach': 'Approach C: Fully AI-Based (Claude)',
            'y_true': np.array(y_true),
            'y_pred': np.array(y_pred),
            'confidences': np.array(confidences),
            'n_evaluated': len(y_pred),
        }


# ============================================================================
# Evaluation Metrics
# ============================================================================

def compute_metrics(y_true, y_pred):
    """Compute classification metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }


def compute_per_class_metrics(y_true, y_pred, classes):
    """Compute metrics per class"""
    results = {}

    for cls in classes:
        mask = y_true == cls
        if np.sum(mask) == 0:
            continue

        y_true_cls = y_true[mask]
        y_pred_cls = y_pred[mask]

        accuracy = accuracy_score(y_true_cls, y_pred_cls)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_cls, y_pred_cls, average='binary', zero_division=0, pos_label=cls
        )

        results[cls] = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'samples': int(np.sum(mask)),
        }

    return results


# ============================================================================
# Comparison and Visualization
# ============================================================================

def create_comparison_table(results_a, results_b, results_c=None):
    """Create side-by-side comparison table"""
    print("\n" + "=" * 120)
    print("COMPARISON: All Approaches")
    print("=" * 120)

    approaches = []
    if results_a:
        metrics_a = compute_metrics(results_a['y_true'], results_a['y_pred'])
        approaches.append({
            'Approach': 'Semi-Rule-Based + Semi-AI',
            'Accuracy': f"{metrics_a['accuracy']:.3f}",
            'Precision': f"{metrics_a['precision']:.3f}",
            'Recall': f"{metrics_a['recall']:.3f}",
            'F1': f"{metrics_a['f1']:.3f}",
            'Samples': results_a['n_evaluated'],
        })

    if results_b:
        metrics_b = compute_metrics(results_b['y_true'], results_b['y_pred'])
        approaches.append({
            'Approach': 'Fully-AI-Based (Gemini)',
            'Accuracy': f"{metrics_b['accuracy']:.3f}",
            'Precision': f"{metrics_b['precision']:.3f}",
            'Recall': f"{metrics_b['recall']:.3f}",
            'F1': f"{metrics_b['f1']:.3f}",
            'Samples': results_b['n_evaluated'],
        })

    if results_c:
        metrics_c = compute_metrics(results_c['y_true'], results_c['y_pred'])
        approaches.append({
            'Approach': 'Fully-AI-Based (Claude)',
            'Accuracy': f"{metrics_c['accuracy']:.3f}",
            'Precision': f"{metrics_c['precision']:.3f}",
            'Recall': f"{metrics_c['recall']:.3f}",
            'F1': f"{metrics_c['f1']:.3f}",
            'Samples': results_c['n_evaluated'],
        })

    df_comparison = pd.DataFrame(approaches)
    print(df_comparison.to_string(index=False))
    print("=" * 120)

    return df_comparison


def save_detailed_results(results_a, results_b, results_c, output_csv):
    """Save detailed per-sample predictions"""
    # Use the first non-None results for text and true labels
    base_results = results_a or results_b or results_c
    if not base_results:
        return

    data = {
        'Text (first 50 chars)': [str(t)[:50] for t in base_results['y_true']],
        'True Label': base_results['y_true'],
    }

    if results_a:
        data['Approach A Prediction'] = results_a['y_pred']
        data['Approach A Confidence'] = results_a['confidences']
        data['A Correct'] = results_a['y_pred'] == results_a['y_true']

    if results_b:
        data['Approach B (Gemini) Prediction'] = results_b['y_pred']
        data['Approach B Confidence'] = results_b['confidences']
        data['B Correct'] = results_b['y_pred'] == results_b['y_true']

    if results_c:
        data['Approach C (Claude) Prediction'] = results_c['y_pred']
        data['Approach C Confidence'] = results_c['confidences']
        data['C Correct'] = results_c['y_pred'] == results_c['y_true']

    if results_b and results_c:
        data['B vs C Agreement'] = results_b['y_pred'] == results_c['y_pred']

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"\n[OK] Detailed results saved to {output_csv}")


# ============================================================================
# Main Benchmark
# ============================================================================

def run_benchmark(
    csv_path,
    approaches='both',
    gemini_api_key=None,
    claude_api_key=None,
    output_csv=None,
    test_size=0.2,
    random_state=42,
):
    """Run benchmark comparing approaches (Approach A, Gemini, and/or Claude)"""

    print("\n" + "=" * 100)
    print("BOOK/PAGE BOUNDARY DETECTION: UNIFIED BENCHMARK")
    print("=" * 100)

    # Load data
    print(f"\nLoading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    if 'text' not in df.columns or 'section_type' not in df.columns:
        raise ValueError("CSV must have 'text' and 'section_type' columns")

    print(f"[OK] Loaded {len(df)} samples")
    print(f"[OK] Section types: {df['section_type'].unique()}")

    # Train/test split
    print(f"\nSplitting data (test_size={test_size}, random_state={random_state})...")
    df_train, df_test = train_test_split(df, test_size=test_size, random_state=random_state)
    print(f"[OK] Train: {len(df_train)}, Test: {len(df_test)}")

    # Load RoBERTa once (needed for Approach A: Semi-AI)
    if approaches in ['semi-ai', 'semi-ai-claude', 'semi-ai-gemini', 'all']:
        print("\nLoading RoBERTa model...")
        tokenizer, model = load_roberta()

    results_a = None
    results_b = None
    results_c = None

    # Approach A: Semi-AI (RandomForest ML)
    if approaches in ['semi-ai', 'semi-ai-claude', 'semi-ai-gemini', 'all']:
        approach_a = SemiRuleBasedApproach(tokenizer, model)
        approach_a.train(df_train)
        results_a = approach_a.evaluate(df_test)

        if results_a:
            metrics_a = compute_metrics(results_a['y_true'], results_a['y_pred'])
            print(f"\n[OK] Approach A Results:")
            print(f"  Accuracy: {metrics_a['accuracy']:.3f}")
            print(f"  Precision: {metrics_a['precision']:.3f}")
            print(f"  Recall: {metrics_a['recall']:.3f}")
            print(f"  F1: {metrics_a['f1']:.3f}")

    # Approach B: Gemini AI-Based
    if approaches in ['gemini', 'semi-ai-gemini', 'gemini-claude', 'all']:
        if not GEMINI_AVAILABLE:
            print("\n[WARN] Gemini not available. Install: pip install google-generativeai")
        else:
            approach_b = FullyAIBasedApproach(api_key=gemini_api_key)
            if approach_b.train(df_train):
                results_b = approach_b.evaluate(df_test)

                if results_b:
                    metrics_b = compute_metrics(results_b['y_true'], results_b['y_pred'])
                    print(f"\n[OK] Approach B Results:")
                    print(f"  Accuracy: {metrics_b['accuracy']:.3f}")
                    print(f"  Precision: {metrics_b['precision']:.3f}")
                    print(f"  Recall: {metrics_b['recall']:.3f}")
                    print(f"  F1: {metrics_b['f1']:.3f}")

    # Approach C: Claude AI-Based
    if approaches in ['claude', 'semi-ai-claude', 'gemini-claude', 'all']:
        if not CLAUDE_AVAILABLE:
            print("\n[WARN] Claude not available. Install: pip install anthropic")
        else:
            approach_c = ClaudeBasedApproach(api_key=claude_api_key)
            if approach_c.train(df_train):
                results_c = approach_c.evaluate(df_test)

                if results_c:
                    metrics_c = compute_metrics(results_c['y_true'], results_c['y_pred'])
                    print(f"\n[OK] Approach C Results:")
                    print(f"  Accuracy: {metrics_c['accuracy']:.3f}")
                    print(f"  Precision: {metrics_c['precision']:.3f}")
                    print(f"  Recall: {metrics_c['recall']:.3f}")
                    print(f"  F1: {metrics_c['f1']:.3f}")

    # Comparison
    df_comparison = create_comparison_table(results_a, results_b, results_c)

    # Save results
    if output_csv:
        save_detailed_results(results_a, results_b, results_c, output_csv)

    return results_a, results_b, results_c, df_comparison


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Book/Page Boundary Detection: Compare approaches (Approach A, Gemini, Claude)"
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to CSV file with 'text' and 'section_type' columns",
    )
    parser.add_argument(
        "--approaches",
        default="semi-ai",
        choices=["semi-ai", "gemini", "claude", "semi-ai-claude", "semi-ai-gemini", "gemini-claude", "all"],
        help="Which approaches to run: semi-ai, gemini, claude, semi-ai-claude, semi-ai-gemini, gemini-claude, all",
    )
    parser.add_argument(
        "--gemini-key",
        default=None,
        help="Google API key (or use GOOGLE_API_KEY env var)",
    )
    parser.add_argument(
        "--claude-key",
        default=None,
        help="Anthropic API key (or use ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Save detailed results to CSV",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set fraction",
    )

    args = parser.parse_args()

    run_benchmark(
        csv_path=args.csv,
        approaches=args.approaches,
        gemini_api_key=args.gemini_key,
        claude_api_key=args.claude_key,
        output_csv=args.output_csv,
        test_size=args.test_size,
    )
