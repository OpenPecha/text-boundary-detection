"""
Gemini-based boundary detection using few-shot prompting.

Uses Google's Gemini API to identify the sentence boundary between
human-written and AI-generated text through in-context learning.
"""

import os
import time
import warnings
import pandas as pd
import numpy as np
from typing import Optional, List
from detection_methods import split_sentences

# Check if google-generativeai is available
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    warnings.warn(
        "google-generativeai not installed. "
        "Install with: pip install google-generativeai"
    )

# Configuration
GEMINI_MODEL = "gemini-1.5-flash"
RATE_LIMIT_DELAY = 1.0  # seconds between API calls (conservative for free tier)
MAX_RETRIES = 3
TIMEOUT = 30  # seconds

# Hardcoded few-shot examples (manually selected diverse examples)
# These are placeholder examples - should be replaced with actual examples from training data
FEW_SHOT_EXAMPLES = [
    {
        "label": 2,
        "dataset": "Recipes",
        "sentences": [
            "How to Make a Perfect Chocolate Cake.",
            "Preheat your oven to 350 degrees Fahrenheit.",
            "Combine all dry ingredients in a large mixing bowl.",
            "Mix the wet ingredients separately until you achieve a smooth, homogeneous consistency.",
            "Gently fold the wet ingredients into the dry mix.",
            "Pour the batter into a greased 9-inch round baking pan.",
            "Place in the preheated oven for approximately 35-40 minutes.",
            "Check for doneness by inserting a wooden toothpick into the center.",
            "Remove from oven and let cool completely on a wire rack.",
            "Serve with your favorite frosting and enjoy this delicious homemade cake.",
        ],
    },
    {
        "label": 5,
        "dataset": "Short Stories",
        "sentences": [
            "The old lighthouse stood alone on the rocky cliff.",
            "Its beam had guided countless ships safely through the fog.",
            "For over a century, it had been the guardian of the coastal waters.",
            "The lighthouse keeper climbed the spiral stairs each evening.",
            "He would light the great lamp and check all the mechanical systems.",
            "The mechanisms themselves seemed to possess an almost sentient awareness, responding to his touch with precision and reliability.",
            "He wondered if the lighthouse had developed its own consciousness over the many decades.",
            "Perhaps it understood the importance of its sacred duty.",
            "The keeper felt a strange connection to this structure.",
            "They were guardians together in the darkness.",
        ],
    },
    {
        "label": 8,
        "dataset": "News",
        "sentences": [
            "Markets rallied today on strong economic data.",
            "The Federal Reserve announced it would hold rates steady.",
            "Investors responded positively to the news.",
            "Tech stocks led the way with gains of 2.5 percent.",
            "The S&P 500 finished the day up 45 points.",
            "In a groundbreaking development, scientists announced the discovery of a novel mechanism regulating cellular metabolism.",
            "The research represents a paradigm shift in our understanding of biochemical pathways.",
            "Experts predict this will lead to revolutionary therapeutic applications.",
            "The stock market could see significant disruption from this innovation.",
            "Investors are expected to reassess their positions accordingly.",
        ],
    },
]


def _build_prompt(sentences: List[str]) -> str:
    """
    Build the full prompt with system message, few-shot examples, and user input.

    Args:
        sentences: List of exactly 10 sentences

    Returns:
        Complete prompt string
    """
    # System message
    system = (
        "You are an expert at detecting boundaries between human-written text "
        "and AI-generated text. Given a passage split into exactly 10 numbered sentences, "
        "identify the sentence index (0 to 9) where the AI-generated text FIRST begins. "
        "The passage starts with human-written text and transitions to AI-generated text at some point. "
        "Output ONLY a single integer between 0 and 9. Do not explain, do not include any other text."
    )

    # Few-shot examples
    examples = ""
    for i, example in enumerate(FEW_SHOT_EXAMPLES, 1):
        examples += f"\n\nExample {i} ({example['dataset']}):\n"
        for j, sent in enumerate(example['sentences']):
            examples += f"[{j}] {sent}\n"
        examples += f"Answer: {example['label']}"

    # User input
    user_input = "\n\nNow analyze this passage:\n"
    for j, sent in enumerate(sentences):
        user_input += f"[{j}] {sent}\n"
    user_input += "Answer:"

    return system + examples + user_input


def _parse_response(response_text: str) -> int:
    """
    Parse Gemini response to extract integer 0-9.

    Args:
        response_text: Raw response from Gemini

    Returns:
        Integer in [0, 9], or 5 (center) if parsing fails

    Raises:
        ValueError: If response is completely unparseable
    """
    # Extract first sequence of digits
    response_clean = response_text.strip()

    # Try direct integer parsing
    try:
        val = int(response_clean)
        if 0 <= val <= 9:
            return val
    except ValueError:
        pass

    # Try finding first digit in response
    for char in response_clean:
        if char.isdigit():
            val = int(char)
            if 0 <= val <= 9:
                return val

    # Fallback to center
    warnings.warn(f"Could not parse Gemini response: {response_clean}. Using default (5).")
    return 5


def predict_boundary_gemini(
    prompt_body: str,
    gen_body: str,
    api_key: Optional[str] = None,
    retry_on_error: bool = True,
) -> int:
    """
    Predict boundary using Gemini API with few-shot prompting.

    Args:
        prompt_body: Human-written text (sentences separated by '_SEP_')
        gen_body: AI-generated text (sentences separated by '_SEP_')
        api_key: Google API key (uses GOOGLE_API_KEY env var if not provided)
        retry_on_error: Whether to retry on API failures

    Returns:
        Predicted boundary sentence index (0-9), or -1 if unavailable/failed
    """
    if not GEMINI_AVAILABLE:
        warnings.warn("Gemini not available. pip install google-generativeai")
        return -1

    # Get API key
    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        warnings.warn("No GOOGLE_API_KEY environment variable or api_key parameter provided.")
        return -1

    try:
        # Configure API
        genai.configure(api_key=api_key)

        # Get sentences
        sentences = split_sentences(prompt_body) + split_sentences(gen_body)
        if len(sentences) < 2:
            return -1

        # Pad/truncate to exactly 10 sentences
        if len(sentences) < 10:
            sentences = sentences + [""] * (10 - len(sentences))
        else:
            sentences = sentences[:10]

        # Build prompt
        prompt = _build_prompt(sentences)

        # Call Gemini with retries
        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                model = genai.GenerativeModel(GEMINI_MODEL)
                response = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.0,  # Deterministic
                        max_output_tokens=10,  # Expect single digit
                    ),
                )

                response_text = response.text
                prediction = _parse_response(response_text)
                return int(prediction)

            except Exception as e:
                last_error = e
                if "429" in str(e) or "ResourceExhausted" in str(e):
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
            warnings.warn(f"Gemini failed after {MAX_RETRIES} retries: {last_error}")
        return -1

    except Exception as e:
        warnings.warn(f"Gemini prediction failed: {e}")
        return -1


def predict_batch_gemini(
    df: pd.DataFrame,
    api_key: Optional[str] = None,
    rate_limit_delay: float = RATE_LIMIT_DELAY,
    progress: bool = True,
) -> List[int]:
    """
    Run Gemini predictions over a DataFrame with rate limiting.

    Args:
        df: DataFrame with 'prompt_body' and 'gen_body' columns
        api_key: Google API key
        rate_limit_delay: Delay between API calls in seconds
        progress: Show progress bar

    Returns:
        List of predictions (one per row), -1 for failed rows
    """
    predictions = []
    failed_count = 0

    iterator = df.iterrows()
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, total=len(df), desc="Gemini predictions")
        except ImportError:
            pass

    for idx, row in iterator:
        pred = predict_boundary_gemini(
            row['prompt_body'],
            row['gen_body'],
            api_key=api_key,
        )

        predictions.append(pred)

        if pred == -1:
            failed_count += 1

        # Rate limiting
        time.sleep(rate_limit_delay)

    if failed_count > 0:
        print(f"Warning: {failed_count}/{len(df)} Gemini predictions failed (-1).")

    return predictions


if __name__ == "__main__":
    # Simple test
    import sys

    if len(sys.argv) > 1:
        api_key = sys.argv[1]
    else:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("Usage: python gemini_boundary_detector.py <API_KEY>")
        print("Or set GOOGLE_API_KEY environment variable")
        sys.exit(1)

    # Test on a simple example
    test_prompt = "This is human text._SEP_This is more human text."
    test_gen = "This looks human but is actually AI._SEP_And more AI generated content."

    result = predict_boundary_gemini(test_prompt, test_gen, api_key=api_key)
    print(f"Test prediction: {result}")
