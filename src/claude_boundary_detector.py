"""
Claude-based boundary detection using few-shot prompting.

Uses Anthropic's Claude API to identify book/page structural boundaries
(title, header, body, intro, footer) through in-context learning.
"""

import os
import time
import warnings
import pandas as pd
from typing import Optional, List, Dict

# Check if anthropic SDK is available
try:
    from anthropic import Anthropic
    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False
    warnings.warn(
        "anthropic not installed. "
        "Install with: pip install anthropic"
    )

# Configuration
CLAUDE_MODEL = "claude-haiku-4-5-20251001"  # Fast and cheap for classification tasks
RATE_LIMIT_DELAY = 0.5  # seconds between API calls
MAX_RETRIES = 3
TIMEOUT = 30  # seconds


def predict_boundary_claude(
    text: str,
    few_shot_examples: List[Dict],
    section_types: List[str],
    api_key: Optional[str] = None,
    retry_on_error: bool = True,
) -> Optional[Dict]:
    """
    Predict section type using Claude API with few-shot prompting.

    Args:
        text: Text segment to classify
        few_shot_examples: List of dicts with 'text' and 'type' keys
        section_types: List of possible section types
        api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if not provided)
        retry_on_error: Whether to retry on API failures

    Returns:
        Dict with 'prediction' and 'confidence' keys, or None if failed
    """
    if not CLAUDE_AVAILABLE:
        warnings.warn("Claude not available. pip install anthropic")
        return None

    # Get API key
    if not api_key:
        api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        warnings.warn("No ANTHROPIC_API_KEY environment variable or api_key parameter provided.")
        return None

    try:
        # Initialize client
        client = Anthropic(api_key=api_key)

        # Build prompt with few-shot examples
        section_types_str = ', '.join(section_types)

        prompt = f"""You are an expert at identifying text sections in books and documents.

TASK: Classify the given text as one of these section types: {section_types_str}

EXAMPLES:
"""
        for example in few_shot_examples:
            prompt += f"\nSection type: {example['type'].upper()}\nText: {example['text'][:150]}\n"

        prompt += f"""\nNow classify this text:
Text: {text[:300]}

RESPOND: Output ONLY one of these section types, nothing else: {section_types_str}"""

        # Call Claude with retries
        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                response = client.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=20,
                    temperature=0.0,  # Deterministic
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )

                response_text = response.content[0].text.strip().lower()

                # Find best matching category
                prediction = None
                for section_type in section_types:
                    if section_type.lower() in response_text:
                        prediction = section_type
                        break

                # Fallback to first class if no match
                if prediction is None:
                    prediction = section_types[0]

                # Confidence: check if response matches exactly
                is_exact_match = response_text in [s.lower() for s in section_types]
                confidence = 0.95 if is_exact_match else 0.70

                return {
                    'prediction': str(prediction),
                    'confidence': float(confidence),
                }

            except Exception as e:
                last_error = e
                if "429" in str(e) or "rate_limit" in str(e).lower():
                    # Rate limited - wait and retry
                    wait_time = (2 ** attempt)  # Exponential backoff: 1, 2, 4 seconds
                    warnings.warn(
                        f"Rate limited (attempt {attempt + 1}/{MAX_RETRIES}). "
                        f"Waiting {wait_time}s before retry..."
                    )
                    time.sleep(wait_time)
                elif attempt < MAX_RETRIES - 1:
                    # Other transient error - retry after delay
                    warnings.warn(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                    time.sleep(1)
                else:
                    raise

        # All retries failed
        if last_error:
            warnings.warn(f"Claude failed after {MAX_RETRIES} retries: {last_error}")
        return None

    except Exception as e:
        warnings.warn(f"Claude prediction failed: {e}")
        return None


def predict_batch_claude(
    df: pd.DataFrame,
    few_shot_examples: List[Dict],
    section_types: List[str],
    api_key: Optional[str] = None,
    rate_limit_delay: float = RATE_LIMIT_DELAY,
    progress: bool = True,
) -> List[Optional[Dict]]:
    """
    Run Claude predictions over a DataFrame with rate limiting.

    Args:
        df: DataFrame with 'text' column
        few_shot_examples: List of dicts with 'text' and 'type' keys
        section_types: List of possible section types
        api_key: Anthropic API key
        rate_limit_delay: Delay between API calls in seconds
        progress: Show progress bar

    Returns:
        List of predictions (one per row), None for failed rows
    """
    predictions = []
    failed_count = 0

    iterator = df.iterrows()
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, total=len(df), desc="Claude predictions")
        except ImportError:
            pass

    for idx, row in iterator:
        pred = predict_boundary_claude(
            row['text'],
            few_shot_examples,
            section_types,
            api_key=api_key,
        )

        predictions.append(pred)

        if pred is None:
            failed_count += 1

        # Rate limiting
        time.sleep(rate_limit_delay)

    if failed_count > 0:
        print(f"Warning: {failed_count}/{len(df)} Claude predictions failed (None).")

    return predictions


if __name__ == "__main__":
    # Simple test
    import sys

    if len(sys.argv) > 1:
        api_key = sys.argv[1]
    else:
        api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        print("Usage: python claude_boundary_detector.py <API_KEY>")
        print("Or set ANTHROPIC_API_KEY environment variable")
        sys.exit(1)

    # Test on a simple example
    test_examples = [
        {"text": "CHAPTER 5: THE DISCOVERY", "type": "title"},
        {"text": "The explorer moved carefully through the ruins.", "type": "body"},
    ]
    test_sections = ["title", "body", "footer"]
    test_text = "This is a section heading"

    result = predict_boundary_claude(
        test_text,
        test_examples,
        test_sections,
        api_key=api_key
    )
    print(f"Test prediction: {result}")
