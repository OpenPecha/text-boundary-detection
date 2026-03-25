"""
Helper script to create example labeled book boundary dataset.

This creates a CSV file with sample book page content labeled by section type.
Use this as a template for creating your own labeled dataset.
"""

import pandas as pd
import random
from pathlib import Path


def create_example_dataset(output_path="example_book_data.csv"):
    """
    Create example labeled dataset with book page sections.

    Section types:
    - title: Chapter titles, main headings
    - header: Subsection headings
    - body: Main prose content
    - intro: Introductory paragraphs for sections
    - footer: Page numbers, citations, source info
    """

    examples = [
        # Book 1: Adventure Novel
        {
            "text": "CHAPTER 5: THE ANCIENT RUINS",
            "section_type": "title",
            "source": "adventure_novel.txt",
            "page": 42,
        },
        {
            "text": "Historical Background and Context",
            "section_type": "header",
            "source": "adventure_novel.txt",
            "page": 42,
        },
        {
            "text": "The explorer moved carefully through the ancient ruins. Each step revealed new wonders. The architecture was unlike anything he had seen before. Years of study had prepared him for this moment, yet nothing could truly prepare him for the reality.",
            "section_type": "body",
            "source": "adventure_novel.txt",
            "page": 42,
        },
        {
            "text": "This section examines the architectural evidence found at the site and what it reveals about the civilization that built it.",
            "section_type": "intro",
            "source": "adventure_novel.txt",
            "page": 43,
        },
        {
            "text": "Page 42 | The Lost Civilization | 1923",
            "section_type": "footer",
            "source": "adventure_novel.txt",
            "page": 42,
        },
        # Book 2: History Text
        {
            "text": "PART II: THE MEDIEVAL PERIOD",
            "section_type": "title",
            "source": "history_textbook.txt",
            "page": 156,
        },
        {
            "text": "Social Structure and Feudalism",
            "section_type": "header",
            "source": "history_textbook.txt",
            "page": 156,
        },
        {
            "text": "The feudal system dominated medieval Europe for centuries. It was characterized by a hierarchy of lords, vassals, and peasants. Each level had specific obligations and rights. This structure provided both stability and opportunity for advancement within a rigid framework.",
            "section_type": "body",
            "source": "history_textbook.txt",
            "page": 156,
        },
        {
            "text": "Understanding feudalism is essential to comprehending the social dynamics of medieval society.",
            "section_type": "intro",
            "source": "history_textbook.txt",
            "page": 156,
        },
        {
            "text": "Page 156 | History of Medieval Europe | Edition 3",
            "section_type": "footer",
            "source": "history_textbook.txt",
            "page": 156,
        },
        # Book 3: Scientific Paper
        {
            "text": "3. METHODOLOGY AND EXPERIMENTAL DESIGN",
            "section_type": "title",
            "source": "scientific_paper.txt",
            "page": 5,
        },
        {
            "text": "3.1 Sample Collection and Preparation",
            "section_type": "header",
            "source": "scientific_paper.txt",
            "page": 5,
        },
        {
            "text": "Samples were collected from five different locations over a period of six months. Each sample was carefully processed and stored according to standard protocols. The temperature was maintained at 4°C throughout storage. All measurements were taken using calibrated equipment.",
            "section_type": "body",
            "source": "scientific_paper.txt",
            "page": 5,
        },
        {
            "text": "We employed rigorous methodology to ensure reproducibility of results.",
            "section_type": "intro",
            "source": "scientific_paper.txt",
            "page": 5,
        },
        {
            "text": "Page 5 | Journal of Science | Volume 42, Issue 3",
            "section_type": "footer",
            "source": "scientific_paper.txt",
            "page": 5,
        },
        # Book 4: Recipe Book
        {
            "text": "CHAPTER 3: DESSERTS AND BAKED GOODS",
            "section_type": "title",
            "source": "cookbook.txt",
            "page": 78,
        },
        {
            "text": "Classic French Pastries",
            "section_type": "header",
            "source": "cookbook.txt",
            "page": 78,
        },
        {
            "text": "French pastries represent the pinnacle of baking artistry. Croissants, eclairs, and tarts require precise technique and high-quality ingredients. The lamination process creates the characteristic layers that make croissants so appealing. Butter must be at the correct temperature to achieve proper separation.",
            "section_type": "body",
            "source": "cookbook.txt",
            "page": 78,
        },
        {
            "text": "This section covers the essential techniques for creating authentic French pastries at home.",
            "section_type": "intro",
            "source": "cookbook.txt",
            "page": 78,
        },
        {
            "text": "Page 78 | The Complete Baking Guide | Revised Edition",
            "section_type": "footer",
            "source": "cookbook.txt",
            "page": 78,
        },
        # Book 5: Biography
        {
            "text": "CHAPTER 8: TRIUMPH AND LEGACY",
            "section_type": "title",
            "source": "biography.txt",
            "page": 234,
        },
        {
            "text": "The Final Years",
            "section_type": "header",
            "source": "biography.txt",
            "page": 234,
        },
        {
            "text": "As the years passed, the subject of this biography continued to influence the world around him. His ideas, though controversial at times, ultimately proved to be ahead of their era. Younger generations took up his cause. His contributions were eventually recognized and celebrated.",
            "section_type": "body",
            "source": "biography.txt",
            "page": 234,
        },
        {
            "text": "This final chapter recounts how the subject's work influenced subsequent generations.",
            "section_type": "intro",
            "source": "biography.txt",
            "page": 234,
        },
        {
            "text": "Page 234 | The Life of a Visionary | 2020",
            "section_type": "footer",
            "source": "biography.txt",
            "page": 234,
        },
        # Additional varied examples
        {
            "text": "SECTION 4.2: ADVANCED APPLICATIONS",
            "section_type": "title",
            "source": "technical_manual.txt",
            "page": 89,
        },
        {
            "text": "Integration with External Systems",
            "section_type": "header",
            "source": "technical_manual.txt",
            "page": 89,
        },
        {
            "text": "The system provides several mechanisms for integration with external data sources. APIs are available in REST and GraphQL formats. Authentication uses industry-standard OAuth2 protocols. Rate limiting is set at 10,000 requests per hour.",
            "section_type": "body",
            "source": "technical_manual.txt",
            "page": 89,
        },
        {
            "text": "The following sections describe how to implement various integration strategies.",
            "section_type": "intro",
            "source": "technical_manual.txt",
            "page": 89,
        },
        {
            "text": "Page 89 | Technical Reference Manual | Version 3.5",
            "section_type": "footer",
            "source": "technical_manual.txt",
            "page": 89,
        },
    ]

    # Create DataFrame
    df = pd.DataFrame(examples)

    # Save to CSV
    output_file = Path(output_path)
    df.to_csv(output_file, index=False)

    print(f"[OK] Created example dataset: {output_file}")
    print(f"  Total examples: {len(df)}")
    print(f"  Section types: {df['section_type'].unique()}")
    print(f"  Examples per type:")
    for section_type in df['section_type'].unique():
        count = len(df[df['section_type'] == section_type])
        print(f"    - {section_type}: {count}")

    return df


def create_your_own_template(output_path="my_book_data_template.csv"):
    """
    Create a template CSV for you to fill in with your own labeled data.
    """

    template_data = [
        {
            "text": "YOUR TITLE TEXT HERE",
            "section_type": "title",
            "source": "your_book.pdf",
            "page": 1,
        },
        {
            "text": "YOUR HEADER TEXT HERE",
            "section_type": "header",
            "source": "your_book.pdf",
            "page": 1,
        },
        {
            "text": "YOUR BODY TEXT HERE - This should be the main prose content of the page.",
            "section_type": "body",
            "source": "your_book.pdf",
            "page": 1,
        },
        {
            "text": "YOUR INTRO TEXT HERE - Brief introductory sentence or paragraph.",
            "section_type": "intro",
            "source": "your_book.pdf",
            "page": 1,
        },
        {
            "text": "Page 1 | Your Book Title | 2024",
            "section_type": "footer",
            "source": "your_book.pdf",
            "page": 1,
        },
    ]

    df = pd.DataFrame(template_data)
    df.to_csv(output_path, index=False)

    print(f"\n[OK] Created template: {output_path}")
    print("  Edit this file and replace the placeholder texts with your actual labeled data.")


if __name__ == "__main__":
    print("Creating example book boundary dataset...")
    print("=" * 70)

    # Create example dataset
    df_example = create_example_dataset("example_book_data.csv")

    # Create template for user
    create_your_own_template("my_book_data_template.csv")

    print("\n" + "=" * 70)
    print("Next steps:")
    print("1. Review 'example_book_data.csv' to understand the format")
    print("2. Copy 'my_book_data_template.csv' to 'my_book_data.csv'")
    print("3. Fill in with YOUR labeled book data (50-100 examples)")
    print("4. Run: python book_boundary_benchmark.py --csv my_book_data.csv")
    print("=" * 70)
