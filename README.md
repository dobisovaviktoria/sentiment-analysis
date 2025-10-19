# Aspect-Based Sentiment Analysis System: Development Report

## Project Overview

This project implements a lexicon-based Aspect-Based Sentiment Analysis (ABSA) system that identifies specific 
aspects in text and determines the sentiment towards each aspect individually.
Unlike traditional sentiment analysis that classifies entire documents, 
ABSA provides fine-grained insights by analyzing sentiments toward specific entities and features.

## Setup (delete instalation below - doesn't work for me and there is more + requirements.txt is in the code hierarchy as a mandatory file)

### 1. Create and activate a virtual environment (recommended)
```
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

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

## Installation and Dependencies

To run this project, install the following packages using these commands:

```bash
# Install core packages
pip install spacy  (version 3.5 else en_core_web_sm will have uncomapatiable error)

pip install vaderSentiment

# Download spaCy English model
python -m spacy download en_core_web_sm

```

## The Problem: Inconsistent Sentiment Detection

During initial development, our system demonstrated inconsistent performance across different sentence structures:

**Successful Cases:**
- Direct adjective-noun patterns: "Good pizza," "Friendly staff" → Correctly detected
- Simple modifications: "The bad service" → Properly identified as negative

**Failed Cases:**
- Copula constructions: "The pizza was delicious," "Service was terrible" → Neutral sentiment (0.0 confidence)
- Complex sentences: "I did not like the slow service" → Failed to detect negative sentiment

The system consistently returned neutral sentiment with zero confidence for sentences using linking verbs,
despite clear positive or negative meaning to human readers.

## Root Cause Analysis

The core issue was identified in the opinion extraction logic. 
Our initial implementation could only handle simple grammatical patterns where adjectives directly modified nouns. 
It failed to recognize **copula constructions** - sentences where linking verbs (was, were, is, are, seem, become)
connect aspects to their opinion words.

**Technical Breakdown:**
In the sentence "The pizza was delicious":
- "pizza" connects to "was" as a nominal subject (nsubj)
- "was" connects to "delicious" as an adjective complement (acomp)
- Our system missed the indirect relationship between "pizza" and "delicious" through the copula verb

## VADER Sentiment Analysis Integration

We integrated the VADER sentiment analyzer, which is particularly effective for social media text 
and informal language. 
VADER provides several advantages:

- **Context awareness**: Handles capitalization, punctuation, and degree modifiers
- **Lexicon-based**: Uses a comprehensive sentiment lexicon
- **Compound scoring**: Returns normalized scores between -1 (most negative) and +1 (most positive)

However, VADER has limitations with domain-specific terms and some descriptive adjectives,
which we addressed through custom extensions.

## The Solution: Enhanced Opinion Extraction

We completely revised the opinion extraction methodology to handle multiple grammatical patterns:

### 1. Direct Modifiers
- Handles simple adjective-noun constructions: "good pizza"
- Checks for negation in direct children: "not good pizza"

### 2. Copula Constructions
- Detects patterns: [noun] + [copula verb] + [adjective]
- Handles various copula verbs: be, is, was, were, are, am, seem, appear, become
- Processes adjective complements (acomp) through dependency parsing

### 3. Enhanced Negation Handling
- Identifies negation words: not, no, never
- Properly combines negations with opinion words: "not delicious"

### 4. Contextual Fallback
- Implements proximity-based opinion detection as backup
- Searches for adjectives near aspects when dependency parsing fails

## Implementation Results

**Before Enhancement:**
```
"The pizza was delicious" → Aspect: pizza, Sentiment: neutral, Confidence: 0.0
"Service was terrible" → Aspect: service, Sentiment: neutral, Confidence: 0.0
```

**After Enhancement:**
```
"The pizza was delicious" → Aspect: pizza, Sentiment: positive, Confidence: 0.57
"Service was terrible" → Aspect: service, Sentiment: negative, Confidence: 0.74
```

The system now correctly handles all test cases, including various sentence structures and negation patterns.

## Key Technical Learnings

### 1. Natural Language Complexity
Real-world text employs diverse grammatical structures that require multiple parsing strategies.
A single approach cannot handle the variety of linguistic patterns found in authentic language.

### 2. Dependency Parsing Importance
SpaCy's dependency parsing provides crucial grammatical relationships that enable accurate opinion-aspect association. Understanding tags like nsubj, acomp, and amod is essential for effective ABSA.

### 3. Systematic Debugging Methodology
Comprehensive testing with diverse sentence structures revealed exact failure patterns.
The debug-then-fix approach proved more efficient than theoretical analysis alone.

### 4. Linguistic Awareness
Understanding English grammar rules, particularly copula constructions and complement relationships,
is crucial for developing robust NLP systems.

### 5. Lexicon Limitations
VADER's social media orientation required custom extensions for domain-specific vocabulary, demonstrating the importance of adaptable sentiment resources.

## Future Enhancements

### Short-term Improvements
- Expand custom lexicon for domain-specific terminology
- Enhance negation handling for complex constructions

### Long-term Development
- Implement machine learning approaches for better generalization
- Develop context-aware sentiment analysis
- Add multi-word aspect detection capabilities
- Support for irony and sarcasm detection

