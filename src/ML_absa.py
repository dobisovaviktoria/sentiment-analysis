from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from typing import List
from base import ABSAAnalyzer, AspectSentiment
import spacy

class AutoABSA(ABSAAnalyzer):
    def __init__(self, model_name="yangheng/deberta-v3-base-absa-v1.1"):
        # Load tokenizer and sequence classification model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.classifier = pipeline(
            "text-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            return_all_scores=False
        )
        # Load spacy English model for aspect extraction
        self.nlp = spacy.load("en_core_web_sm")

    def _extract_aspects(self, text: str) -> List[tuple]:
        # identifying aspects and saving them (tuples) into lists
        doc = self.nlp(text)
        aspects = []
        for chunk in doc.noun_chunks:
            aspects.append((chunk.text, chunk.start_char, chunk.end_char))
        return aspects

    def analyze(self, text: str) -> List[AspectSentiment]:
        results = []
        # Extract aspects from text
        aspects = self._extract_aspects(text)
        for aspect_text, start, end in aspects:
            # Combine aspect and sentence as input
            input_text = f"{text} [ASP] {aspect_text}"
            prediction = self.classifier(input_text)[0]
            label = prediction['label'].lower()
            confidence = prediction['score']
            results.append(
                AspectSentiment(
                    aspect=aspect_text,
                    sentiment=label,
                    confidence=confidence,
                    text_span=(start, end)
                )
            )
        return results


# Quick Test
if __name__ == "__main__":
    analyzer = AutoABSA()
    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service.",
        "The service wasn't terrible"
    ]

    for sentence in test_sentences:
        print(f"\n{'=' * 50}")
        print(f"Testing: {sentence}")
        aspect_results = analyzer.analyze(sentence)
        for r in aspect_results:
            print(f"Aspect: {r.aspect}, Sentiment: {r.sentiment}, Confidence: {r.confidence:.4f}, Span: {r.text_span}")