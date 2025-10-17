from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from typing import List
from base import ABSAAnalyzer, AspectSentiment


class AutoABSA(ABSAAnalyzer):
    def __init__(self, model_name="yangheng/deberta-v3-base-absa-v1.1"):
        # Load transformer model - this model automatically extracts aspects AND sentiments
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.classifier = pipeline(
            "text-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            return_all_scores=False
        )

    def analyze(self, text: str) -> List[AspectSentiment]:
        # This model automatically extracts aspects and their sentiments
        # We just need to feed it the raw text
        prediction = self.classifier(text)[0]

        results = []
        label = prediction['label']
        confidence = prediction['score']

        # If the model doesn't provide aspect-sentiment pairs in the expected format,
        # we need to research the specific model's output format
        print(f"Unexpected output format: {label}")
        # For now, return the raw prediction
        results.append(
            AspectSentiment(
                aspect="general",
                sentiment=label.lower(),
                confidence=confidence)
        )

        return results


# --- Quick Test ---
if __name__ == "__main__":
    analyzer = AutoABSA()
    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service."
    ]

    for sentence in test_sentences:
        print(f"\n{'=' * 50}")
        print(f"Testing: {sentence}")
        results = analyzer.analyze(sentence)
        for r in results:
            print(f"Aspect: {r.aspect}, Sentiment: {r.sentiment}, Confidence: {r.confidence:.4f}")