from typing import List, Set
import spacy
from .base_absa import ABSAAnalyzer, AspectSentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class LexiconABSA(ABSAAnalyzer):
    def __init__(self):
        # Load the English model
        self.nlp = spacy.load("en_core_web_sm")
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

        self.copula_verbs = {"be", "is", "was", "were", "are", "am", "seem", "appear", "become", "feel", "look"}
        self.negations = {"not", "no", "never", "n't", "hardly", "barely"}

    def _get_compound_aspect(self, token) -> str:
        compound_parts = []

        # check if the token is part of a compound noun
        for child in token.children:
            if child.dep_ == "compound":
                compound_parts.append(child.text)

        # add the token itself
        compound_parts.append(token.text)

        # return a single string as an aspect
        aspect_text = " ".join(compound_parts)

        return aspect_text

    def _extract_opinions(self, token) -> List[str]:
        opinions = []
        doc = token.doc

        # 1. Direct modifiers
        for child in token.children:
            if child.pos_ in ["ADJ", "ADV"]:
                opinion_word = child.text

                # check if the adjective/adverb itself is negated e.g. "not delicious pizza"
                for grandchild in child.children:
                    if grandchild.dep_ == "neg" or grandchild.text.lower() in self.negations:
                        opinion_word = grandchild.text + " " + opinion_word

                opinions.append(opinion_word)

        # 2: Copula constructions
        if token.dep_ in ["nsubj", "nsubjpass"] and token.head.lemma_ in self.copula_verbs:
            copula_head = token.head

            # find adjective complements
            for child in copula_head.children:
                if child.dep_ == "acomp" and child.pos_ == "ADJ":
                    opinion_word = child.text

                    # check for negation on the copula verb e.g. "service wasn't good"
                    has_negation = False
                    for neg_child in copula_head.children:
                        if neg_child.dep_ == "neg" or neg_child.text.lower() in self.negations:
                            opinion_word = neg_child.text + " " + opinion_word
                            has_negation = True
                            break

                    # also check for negation on the adjective itself e.g. "service was not good"
                    if not has_negation:
                        for adj_child in child.children:
                            if adj_child.dep_ == "neg" or adj_child.text.lower() in self.negations:
                                opinion_word = adj_child.text + " " + opinion_word
                                break

                    opinions.append(opinion_word)

        # 3: Fallback - proximity-based search
        if not opinions:
            # Search window: 3 tokens before, 4 tokens after
            start_idx = max(0, token.i - 3)
            end_idx = min(len(doc), token.i + 4)

            for i in range(start_idx, end_idx):
                if i != token.i and doc[i].pos_ == "ADJ":
                    opinion_word = doc[i].text

                    # check for negation immediately before the adjective
                    if i > 0 and doc[i - 1].text.lower() in self.negations:
                        opinion_word = doc[i - 1].text + " " + opinion_word

                    opinions.append(opinion_word)
                    break  # take only the first nearby adjective to avoid false positives

        return opinions

    def analyze(self, text: str) -> List[AspectSentiment]:
        # Handle empty input
        if not text or not text.strip():
            return []

        doc = self.nlp(text)
        aspects = []
        seen_aspects: Set[str] = set()  # avoid duplicates

        for token in doc:
            # only process nouns and proper nouns
            if token.pos_ not in ["NOUN", "PROPN"]:
                continue

            # skip if this token is a compound modifier of another noun (e.g., "battery" in "battery life" - we'll process it when we hit "life")
            if token.dep_ == "compound":
                continue

            # get aspect term (might be compound like "battery life")
            aspect_text = self._get_compound_aspect(token)
            aspect_lower = aspect_text.lower()

            # avoid duplicates
            if aspect_lower in seen_aspects:
                continue

            opinions = self._extract_opinions(token)

            # skip aspects without opinions
            if not opinions:
                continue

            # Score each opinion word using vader and aggregate
            sentiment_score = 0.0
            for opinion in opinions:
                # vader returns compound score in range [-1, 1]
                score = self.sentiment_analyzer.polarity_scores(opinion)['compound']
                sentiment_score += score

            # average if multiple opinions exist
            if len(opinions) > 1:
                sentiment_score /= len(opinions)

            # determine sentiment label using thresholds
            if sentiment_score > 0.05:
                sentiment_label = "positive"
            elif sentiment_score < -0.05:
                sentiment_label = "negative"
            else:
                sentiment_label = "neutral"

            # create AspectSentiment object
            aspect = AspectSentiment(
                aspect=aspect_text,
                sentiment=sentiment_label,
                confidence=min(abs(sentiment_score), 1.0),
                text_span=(token.idx, token.idx + len(aspect_text))
            )

            aspects.append(aspect)
            seen_aspects.add(aspect_lower)

        return aspects


# if __name__ == "__main__":
#     test_sentences = [
#         "The pizza was delicious but the service was terrible.",
#         "Good food and friendly staff.",
#         "The bad pizza made me sick.",
#         "Excellent service with quick delivery.",
#         "I did not like the slow service.",
#         "The restaurant wasn't bad, but the pizza was not good.",
#         "The customer service was outstanding.",
#         "Battery life is great but screen quality is poor.",
#     ]
#
#     analyzer = LexiconABSA()
#     print("Testing Lexicon-Based ABSA")
#     print("=" * 60)
#     print("This implementation uses spaCy for linguistic analysis and VADER for sentiment scoring.\n")
#
#     for sentence in test_sentences:
#         print(f"{'=' * 60}")
#         print(f"Input: {sentence}")
#         print(f"{'-' * 60}")
#         results = analyzer.analyze(sentence)
#
#         if results:
#             for r in results:
#                 print(f"  Aspect: '{r.aspect}'")
#                 print(f"  Sentiment: {r.sentiment}")
#                 print(f"  Confidence: {r.confidence:.3f}")
#                 print(f"  Span: {r.text_span}")
#                 print()
#         else:
#             print("  No aspects detected\n")
