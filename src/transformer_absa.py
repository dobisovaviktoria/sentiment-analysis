from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import List
from .base_absa import ABSAAnalyzer, AspectSentiment
import spacy

class ML_ABSA(ABSAAnalyzer):
    def __init__(self, model_name="yangheng/deberta-v3-base-absa-v1.1"):
        print(f"Loading model: {model_name}...")

        # tokenizer splits the sentence and assigns numbers (IDs) to the tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        # use all neurons for prediction
        self.model.eval()

        # for extracting aspects
        self.nlp = spacy.load("en_core_web_sm")

        # for consistency
        self.label_map = {
            'positive': 'positive',
            'negative': 'negative',
            'neutral': 'neutral',
            'Positive': 'positive',
            'Negative': 'negative',
            'Neutral': 'neutral'
        }

        print("Model loaded successfully!")

    def _extract_aspects(self, text: str) -> List[tuple]:
        doc = self.nlp(text)
        aspects = []
        seen_aspects = set()

        for token in doc:
            # only extract common nouns and proper nouns
            if token.pos_ not in ["NOUN", "PROPN"]:
                continue

            # skip pronouns and generic words
            if token.text.lower() in ["i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them"]:
                continue

            # get the base noun
            aspect_text = token.text
            start = token.idx
            end = token.idx + len(token.text)

            # avoid duplicates
            aspect_lower = aspect_text.lower()
            if aspect_lower in seen_aspects:
                continue

            aspects.append((aspect_text, start, end))
            seen_aspects.add(aspect_lower)

        return aspects

    def _classify_aspect_sentiment(self, text: str, aspect: str) -> tuple:
        # specifies for which token we want context (this is how the model was trained)
        # e.g. This pizza is delicious but service was terrible. [SEP] pizza -> we want context for pizza
        input_text = f"{text} [SEP] {aspect}"

        # tokenize with truncation for long texts
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt", # model works with tensors from PyTorch
            truncation=True, # if too ong, cut
            max_length=512,
            padding=True # every token the same length (consistent sizing) -> adding zeroes e.g. [101, 445, 1069, 698, 0, 0, 0, ...]
        )

        # Get prediction
        with torch.no_grad(): # gradient used for training the model, we are only predicting
            outputs = self.model(**inputs) # prediction
            logits = outputs.logits # raw scores before converting to probability
            probs = torch.softmax(logits, dim=1) # converting logits to probability
            predicted_class = torch.argmax(probs, dim=1).item() # find the highest probability
            confidence = probs[0][predicted_class].item()

        # get label and normalize to lowercase
        label = self.model.config.id2label[predicted_class] #Positive, neutral, Negative
        sentiment = self.label_map.get(label, 'neutral')

        return sentiment, confidence

    def analyze(self, text: str) -> List[AspectSentiment]:
        # Handle empty input
        if not text or not text.strip():
            return []

        results = []
        aspects = self._extract_aspects(text)

        # classify sentiment for each aspect
        for aspect_text, start, end in aspects:
            try:
                sentiment, confidence = self._classify_aspect_sentiment(text, aspect_text)

                results.append(
                    AspectSentiment(
                        aspect=aspect_text,
                        sentiment=sentiment,
                        confidence=confidence,
                        text_span=(start, end)
                    )
                )
            except Exception as e:
                print(f"Error classifying aspect '{aspect_text}': {e}")
                # add with neutral sentiment as fallback
                results.append(
                    AspectSentiment(
                        aspect=aspect_text,
                        sentiment='neutral',
                        confidence=0.33,
                        text_span=(start, end)
                    )
                )

        return results


# if __name__ == "__main__":
#     print("Testing Transformer-Based ABSA\n")
#
#     analyzer = ML_ABSA()
#
#     test_sentences = [
#         "The pizza was delicious but the service was terrible.",
#         "Good food and friendly staff.",
#         "The bad pizza made me sick.",
#         "Excellent service with quick delivery.",
#         "I did not like the slow service.",
#         "The service wasn't terrible."
#     ]
#
#     for sentence in test_sentences:
#         print(f"{'=' * 60}")
#         print(f"Input: {sentence}")
#         print(f"{'-' * 60}")
#
#         aspect_results = analyzer.analyze(sentence)
#         if aspect_results:
#             for r in aspect_results:
#                 print(f"  Aspect: '{r.aspect}'")
#                 print(f"  Sentiment: {r.sentiment}")
#                 print(f"  Confidence: {r.confidence:.3f}")
#                 print(f"  Span: {r.text_span}")
#                 print()
#         else:
#             print("  No aspects detected\n")