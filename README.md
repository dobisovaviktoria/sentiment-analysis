# Aspect-Based Sentiment Analysis System: Development Report

## Authors
- Nang Cherry Naw
- Viktória Dobišová

## 1. Project Overview

This project implements **Aspect-Based Sentiment Analysis (ABSA)** using three different approaches:

1. **Lexicon-Based Approach**  
   Uses linguistic rules and a sentiment lexicon (VADER) to extract aspects and determine sentiment without any machine learning.

2. **Transformer-Based Approach**  
   Utilizes pre-trained transformer models (DeBERTa) to classify sentiment for extracted aspects.  

3. **LLM-Based Approach**  
   Employs a local large language model (LLama 3 via Ollama) to extract aspects and their sentiment from text.  

**Goal:** Compare classical lexicon-based methods with modern ML and LLM techniques to understand trade-offs in accuracy, flexibility, and resource usage.

---

## 2. Setup

### 1. Create and activate a virtual environment
```
python -m venv .venv
.venv/Scripts/activate
```
MAKE SURE THIS ENVIRONMENT IS SET AS PYTHON INTERPRETER, OTHERWISE THE CODE WILL NOT WORK! 

### 2. Install dependencies
```
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the spaCy English model
```
python -m spacy download en_core_web_sm
```

### 4. Preload Hugging Face ABSA model (optional)
```
python -m transformers.cli download yangheng/deberta-v3-base-absa-v1.1
```

### 5. Install Ollama locally and pull the correct model
```
Go to the Ollama website: https://ollama.com
After download, go to the terminal

Pull the model:
ollama pull llama3

Open the Ollama on your machine
```

## 3. Dependencies

Required Python packages (with versions specified in requirements.txt):

- spacy >= 3.5
- vaderSentiment >= 3.3.2
- transformers >= 4.44.0
- torch >= 2.3.0
- pandas >= 2.2.0
- numpy >= 1.26.0
- matplotlib >= 3.8.0
- seaborn >= 0.13.0
- psutil >= 5.9.0
- memory-profiler >= 0.61.0
- ollama >= 0.1.0
- sentencepiece >= 0.1.99
- protobuf >= 4.23.0
- tiktoken >= 0.4.0
- pytest >= 8.0.0

## 4. Usage Examples

All the model implementation classes have a small commented out section for test running. If you wish to run individual models and see the results on a small controlled dataset, uncomment and run.

### 1. Lexicon-based ABSA
```
from src.lexicon_absa import LexiconABSA

if __name__ == "__main__":
    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service.",
        "The restaurant wasn't bad, but the pizza was not good.",
        "The customer service was outstanding.",
        "Battery life is great but screen quality is poor.",
    ]

    analyzer = LexiconABSA()
    print("Testing Lexicon-Based ABSA")
    print("=" * 60)
    print("This implementation uses spaCy for linguistic analysis and VADER for sentiment scoring.\n")

    for sentence in test_sentences:
        print(f"{'=' * 60}")
        print(f"Input: {sentence}")
        print(f"{'-' * 60}")
        results = analyzer.analyze(sentence)

        if results:
            for r in results:
                print(f"  Aspect: '{r.aspect}'")
                print(f"  Sentiment: {r.sentiment}")
                print(f"  Confidence: {r.confidence:.3f}")
                print(f"  Span: {r.text_span}")
                print()
        else:
            print("  No aspects detected\n")
```

### 2. Transformer-based ABSA
```
from src.transformer_absa import ML_ABSA

if __name__ == "__main__":
    print("Testing Transformer-Based ABSA\n")

    analyzer = ML_ABSA()

    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service.",
        "The service wasn't terrible."
    ]

    for sentence in test_sentences:
        print(f"{'=' * 60}")
        print(f"Input: {sentence}")
        print(f"{'-' * 60}")

        aspect_results = analyzer.analyze(sentence)
        if aspect_results:
            for r in aspect_results:
                print(f"  Aspect: '{r.aspect}'")
                print(f"  Sentiment: {r.sentiment}")
                print(f"  Confidence: {r.confidence:.3f}")
                print(f"  Span: {r.text_span}")
                print()
        else:
            print("  No aspects detected\n")
```

### 3. LLM-based ABSA
```
from src.llm_absa import LLMABSA

if __name__ == "__main__":
    print("Testing LLM-Based ABSA")
    print("=" * 60)

    analyzer = LLMABSA(model_name="llama3", verbose=True)

    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service.",
        "The service wasn't terrible.",
        "The battery life is amazing but the screen is just okay.",
        "I'm not impressed with the camera quality.",
    ]

    for sentence in test_sentences:
        print(f"\n{'=' * 60}")
        print(f"Input: {sentence}")
        print(f"{'-' * 60}")

        try:
            aspect_results = analyzer.analyze(sentence)

            if aspect_results:
                for r in aspect_results:
                    print(f"  Aspect: '{r.aspect}'")
                    print(f"  Sentiment: {r.sentiment}")
                    print(f"  Confidence: {r.confidence:.3f}")
                    print(f"  Span: {r.text_span}")
                    print()
            else:
                print("  No aspects detected\n")

        except Exception as e:
            print(f"  Error: {e}\n")
```

## 5. API Interface
All 3 implementations share the same interface:
```
analyze(text: str) -> List[AspectSentiment]
```

Where AspectSentiment contains:

- aspect: The extracted noun/noun phrase.
- sentiment: One of positive, negative, neutral.
- confidence: Confidence score between 0.0 and 1.0.
- text_span: Tuple (start_idx, end_idx) indicating position in the original text.

## 6. Running Notebooks
- ensure that the virtual environment is running
- make sure src is in the Python path
```
import sys
import os
sys.path.append(os.path.abspath("../src"))
```

## 7. Testing
Run unit tests:
```
pytest tests/
```

## 8. Design Decisions

### Lexicon-based Approach

Within this approach, we used spaCy’s noun chunker to capture multi-word aspects like “battery life” instead of just grabbing individual nouns, which makes the extraction more accurate for real-world sentences.

For connecting options to aspects, we relied on dependency parsing rather than simple proximity since it better matches the actual grammatical relationship and avoids pairing the wrong opinion with the wrong aspect.

To handle negation, we manually checked for negation words in the relevant parts of the parse tree because lexicon scores like VADER don’t always catch these context clues. VADER was chosen as the sentiment scorer since it’s fast and tuned for reviews in English. On top of that, averaging sentiment when multiple options are present as VADER does provide a balanced score.

Fallbacks like proximity-based sentiment were added to catch cases the rules might miss, therefore prioritizing coverage over precision.

### Transformer-based Approach

For the transformer method, aspect extraction stayed rule-based (using spaCy) to keep the code efficient and interpretable while prediction was left for the model, which can handle context better. 

Ignoring pronouns and duplicates during extraction helps avoid noise and irrelevant predictions. Using a model’s output probabilities as confidence scores gives a straightforward measure of certainty. Error handling defaults to neutral sentiment with low confidence to keep the pipeline robust if the model hits anything unusual. 

### LLM-based Approach

In the LLM setup, prompt design was prioritized, with multiple real examples and explicit format instructions, to minimize ambiguity and give us a consistent result. We included both positive and negative examples, common pitfalls and specific rules so the LLM would learn the boundaries of the task. 

Parsing results with regular expressions was necessary because the model output is in plain text, not structured data. Several checks including capping confidence and validating aspect location were added to ensure the desired outcome. 

