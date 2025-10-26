import pytest

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.lexicon_absa import LexiconABSA
from src.base_absa import AspectSentiment
from src.transformer_absa import ML_ABSA
from src.llm_absa import LLMABSA

#-------------------------------------------LEXICON ABSA TESTS ---------------------------------------------------#
# Create a shared analyzer instance for all tests.
# Using a fixture avoids reloading spaCy multiple times.
# Fixture for lexicon-based analyzer
@pytest.fixture(scope="module")
def lexicon_analyzer():
    return LexiconABSA()


# Helper function to make assertions easier.
# It converts results into a set of (aspect, sentiment) tuples.
def extract_aspect_sentiments(results):
    return {(r.aspect.lower(), r.sentiment) for r in results}


# Test that the analyzer handles empty input correctly.
def test_empty_input_returns_empty(lexicon_analyzer):
    assert lexicon_analyzer.analyze("") == []       # Empty string → should return empty list
    assert lexicon_analyzer.analyze("   ") == []    # Whitespace-only → should also return empty list


# Test a simple positive sentence.
def test_simple_positive_sentence(lexicon_analyzer):
    text = "The pizza was delicious."       # Simple positive adjective
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    assert ("pizza", "positive") in aspects # Expect 'pizza' aspect to be positive
    # Ensure all results are AspectSentiment objects
    assert all(isinstance(r, AspectSentiment) for r in results)


# Test a simple negative case.
def test_simple_negative_sentence(lexicon_analyzer):
    text = "The service was terrible."      # Simple negative adjective #copule
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    assert ("service", "negative") in aspects


# Test multiple aspects in one sentence.
def test_mixed_sentence(lexicon_analyzer):
    text = "The pizza was delicious but the service was terrible."
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    # Expect two aspects with different sentiments
    assert ("pizza", "positive") in aspects
    assert ("service", "negative") in aspects
    assert len(aspects) == 2                # Ensure only two aspects detected


# Test handling of negations like "not good".
def test_negation_handling(lexicon_analyzer):
    text = "The pizza was not good."        # Negation should flip sentiment
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    assert ("pizza", "negative") in aspects


# Test negation directly attached to copula verb ("wasn't good").
def test_copula_with_negation_on_verb(lexicon_analyzer):
    text = "The service wasn't good."       # Tests contraction negation
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    assert ("service", "negative") in aspects


# Test compound aspects like "battery life".
def test_compound_aspect_extraction(lexicon_analyzer):
    text = "Battery life is great."         # Compound noun aspect
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    assert ("battery life", "positive") in aspects


# Test when multiple adjectives modify one aspect.
def test_multiple_adjectives_for_same_aspect(lexicon_analyzer):
    text = "The pizza was delicious and amazing."  # Two adjectives for same noun
    results = lexicon_analyzer.analyze(text)

    assert len(results) == 1                       # Only one aspect
    aspect = results[0]
    assert aspect.aspect.lower() == "pizza"        # Aspect should be 'pizza'
    assert aspect.sentiment == "positive"          # Overall positive sentiment
    assert 0 < aspect.confidence <= 1              # Confidence between 0–1


# Test fallback rule for nearby adjectives (not directly linked in parse tree).
def test_fallback_proximity_search(lexicon_analyzer):
    text = "I tried the pizza it was awful."      # 'awful' near 'pizza'
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    assert ("pizza", "negative") in aspects


# Test handling of passive sentences
@pytest.mark.xfail(reason="Passive voice with non-copula verb not handled")
def test_passive_sentence(lexicon_analyzer):
    # 'service' is subject of passive 'was appreciated'
    text = "The service was appreciated by all customers."

    # Run analyzer
    results = lexicon_analyzer.analyze(text)

    # Convert to (aspect, sentiment) pairs
    aspects = extract_aspect_sentiments(results)

    print("Debug results:", results)
    print("Debug aspects:", aspects)

    # Expect 'service' to be detected as positive
    assert ("service", "positive") in aspects
### This test should fail as we did not cover passive voice with normal verb, but with copula.

# Test that repeated aspects are not duplicated.
def test_duplicate_aspects_removed(lexicon_analyzer):
    text = "The pizza was delicious. I loved the pizza."  # Repeated aspect
    results = lexicon_analyzer.analyze(text)
    aspects = [r.aspect.lower() for r in results]

    assert aspects.count("pizza") == 1                    # Should appear once only

#Mixed sentiments for the same aspect
def test_mixed_opinions_for_aspect(lexicon_analyzer):
    text = "The pizza was delicious but cold."
    results = lexicon_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    # The sentiment may be slightly positive after averaging
    assert ("pizza", "positive") in aspects

#No aspect -> no result
def test_no_aspect_detected_for_adjective_only(lexicon_analyzer):
    text = "Delicious and amazing!"
    results = lexicon_analyzer.analyze(text)

    assert results == []  # No noun → should return empty
# Without a noun to anchor the opinion, the system can’t produce a meaningful AspectSentiment.

# Test that confidence scores stay within valid range.
def test_confidence_within_range(lexicon_analyzer):
    text = "The food was excellent."               # Simple positive example
    results = lexicon_analyzer.analyze(text)

    for r in results:
        assert 0 <= r.confidence <= 1              # Confidence should always be [0,1]

#-------------------------------------------TRANSFORM ABSA TESTS ---------------------------------------------------#


@pytest.fixture(scope="module")
def ml_analyzer():
    return ML_ABSA()


def test_empty_input_returns_empty(ml_analyzer):
    assert ml_analyzer.analyze("") == []
    assert ml_analyzer.analyze("   ") == []


def test_negation_edge_case(ml_analyzer):
    text = "I can't say the service was good."
    results = ml_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("service", "negative") in aspects or ("service", "neutral") in aspects

def test_passive_voice(ml_analyzer):
    text = "The service was appreciated by all customers."
    results = ml_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("service", "positive") in aspects

def test_compound_aspect(ml_analyzer):
    text = "Battery life and screen resolution are impressive."
    results = ml_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("battery life", "positive") in aspects
    assert ("screen resolution", "positive") in aspects
#This test should fail as the model does not cover compound nouns.

def test_mixed_sentiments(ml_analyzer):
    text = "The pizza was delicious but the crust was burnt."
    results = ml_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("pizza", "positive") in aspects
    assert ("crust", "negative") in aspects

def test_aspect_with_multiple_occurrences(ml_analyzer):
    text = "The pizza was good. I liked the pizza a lot."
    results = ml_analyzer.analyze(text)
    aspects = [r.aspect.lower() for r in results]
    assert aspects.count("pizza") > 1
#This test will fail, as we are assuming  'pizza' would appear more than once, but it is actually appeared once only.

def test_no_aspect_only_adjective(ml_analyzer):
    text = "Delicious and amazing!"
    results = ml_analyzer.analyze(text)
    assert results == []
#This is true for all ABSA,no aspect = no result.

def test_neutral_sentiment(ml_analyzer):
    text = "The restaurant has 50 seats."
    results = ml_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)

    # 'restaurant' is the aspect, sentiment should be neutral
    assert ("restaurant", "neutral") in aspects
# when the sentence is factual or opinion-ambiguous, this model can return as "neural".

def test_ml_absa_sarcasm(ml_analyzer):
    text = "Great, another delayed delivery!"
    results = ml_analyzer.analyze(text)
    aspects = {(r.aspect.lower(), r.sentiment) for r in results}
    assert ("delivery", "negative") in aspects


def test_confidence_range(ml_analyzer):
    text = "The service was excellent."
    results = ml_analyzer.analyze(text)
    for r in results:
        assert 0 <= r.confidence <= 1


#-------------------------------------------LLM ABSA TESTS ---------------------------------------------------#

# Fixture: LLMABSA with live LLM output

# Install Ollama locally on your machine.
# Download the LLaMA 3 model using ollama pull llama3.
# Start the Ollama server with ollama serve to allow Python to communicate with it.


@pytest.fixture
def llm_analyzer():
    analyzer = LLMABSA(model_name="llama3", verbose=True) #Prints errors if llm fails.
    return analyzer

def test_empty_input_returns_empty(llm_analyzer):
    assert llm_analyzer.analyze("") == []
    assert llm_analyzer.analyze("   ") == []

def test_simple_positive_and_negative(llm_analyzer):
    text = "The pizza was delicious but the service was terrible."
    results = llm_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("pizza", "positive") in aspects
    assert ("service", "negative") in aspects

def test_multiple_positive(llm_analyzer):
    text = "Good food and friendly staff."
    results = llm_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("food", "positive") in aspects
    assert ("staff", "positive") in aspects

def test_neutral_sentiment(llm_analyzer):
    text = "The food wasn't bad but nothing special."
    results = llm_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("food", "neutral") in aspects

def test_negation_in_longer_sentence(llm_analyzer):
    text = "I didn't like the slow service but the atmosphere was nice."
    results = llm_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("service", "negative") in aspects
    assert ("atmosphere", "positive") in aspects

def test_compound_aspect(llm_analyzer):
    text = "The battery life is amazing but the screen is just okay."
    results = llm_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("battery life", "positive") in aspects
    assert ("screen", "neutral") in aspects

def test_negative_sentiment_with_contraction(llm_analyzer):
    text = "The service wasn't terrible."
    results = llm_analyzer.analyze(text)
    aspects = extract_aspect_sentiments(results)
    assert ("service", "neutral") in aspects

def test_aspect_with_multiple_occurrences(llm_analyzer):
    text = "The bad pizza made me sick. I disliked the pizza overall."
    results = llm_analyzer.analyze(text)
    aspects = [r.aspect.lower() for r in results]
    assert "pizza" in aspects

@pytest.mark.xfail(reason="LLM may generate aspects even when no noun is present")
def test_adjective_only_no_aspect(llm_analyzer):
    text = "Delicious and amazing!"
    results = llm_analyzer.analyze(text)
    # No noun aspects in the text =>results should be empty
    assert results == []


def test_llm_absa_sarcasm(llm_analyzer):
    text = "Great, another delayed delivery!"
    results = llm_analyzer.analyze(text)
    aspects = {(r.aspect.lower(), r.sentiment) for r in results}

    assert ("delivery", "negative") in aspects


def test_passive_voice(llm_analyzer):
    text = "The service was appreciated by all customers."
    results = llm_analyzer.analyze(text)
    aspects = {(r.aspect.lower(), r.sentiment) for r in results}
    # Sentiment might be positive or neutral
    assert "service" in [r.aspect.lower() for r in results]


def test_confidence_range(llm_analyzer):
    text = "Excellent service with quick delivery."
    results = llm_analyzer.analyze(text)
    for r in results:
        assert 0 <= r.confidence <= 1
