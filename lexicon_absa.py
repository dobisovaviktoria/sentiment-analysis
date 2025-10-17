from typing import List
import spacy
from base import ABSAAnalyzer, AspectSentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class LexiconABSA(ABSAAnalyzer):
    def __init__(self):
        # Load the English model
        self.nlp = spacy.load("en_core_web_sm")
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

    def extract_opinions(self, token):
        """
        Extract opinion words related to a noun token.
        Handles:
          1. Adjectives/adverbs attached directly to noun
          2. Copula constructions (e.g., "pizza was delicious")
          3. Simple negation
        """
        opinions = []
        doc = token.doc

        # Direct modifiers
        for child in token.children:
            if child.pos_ in ["ADJ", "ADV"]:
                opinion_word = child.text
                # check for negation
                for gc in child.children:
                    if gc.dep_ == "neg":
                        opinion_word = gc.text + " " + opinion_word
                opinions.append(opinion_word)

        # Copula handling
        # Look for patterns like: [noun] + [was/were/is/are] + [adjective]
        # If the token is the subj, take the root/head of it
        if token.dep_ in ["nsubj", "nsubjpass"]:
            head_verb = token.head

            for child in head_verb.children:
                # if the child of the root is "ADJ" as the type of the word and has role of "acomp" - adj complement
                if child.dep_ == "acomp" and child.pos_ == "ADJ":
                    opinion_word = child.text
                    # check for negation between verb and adjective
                    for gc in head_verb.children:
                        if gc.dep_ == "neg":
                            opinion_word = gc.text + " " + opinion_word
                    opinions.append(opinion_word)

        # Enhanced copula detection
        # Handle cases where the noun is connected to a copula verb (be, seem, appear, etc.)
        copula_verbs = ["be", "is", "was", "were", "are", "am", "seem", "appear", "become"]

        # if the token's role is either "noun subj" or "noun subj passive"
        # and the lemmatized root is one of the copula words
        if token.dep_ in ["nsubj", "nsubjpass"] and token.head.lemma_ in copula_verbs:
            copula_head = token.head

            for child in copula_head.children:
                if child.dep_ == "acomp" and child.pos_ == "ADJ":
                    opinion_word = child.text
                    # Check for negation
                    for gc in child.children:
                        if gc.dep_ == "neg":
                            opinion_word = gc.text + " " + opinion_word
                    opinions.append(opinion_word)

        # Fallback: look for nearby adjectives in context
        # if we didn't find any opinions before
        if not opinions:
            # 3 tokens before the noun, 4 tokens after the noun
            start_idx = max(0, token.i - 3)
            end_idx = min(len(doc), token.i + 4)

            for i in range(start_idx, end_idx):
                # skip the noun itself and only look at adjectives
                if i != token.i and doc[i].pos_ == "ADJ":
                    opinion_word = doc[i].text
                    # negation check for nearby "not"
                    if i > 0 and doc[i - 1].text.lower() == "not":
                        opinion_word = "not " + opinion_word
                    opinions.append(opinion_word)
                    break  # Take the first nearby adjective

        # This fallback increases recall but can introduce false links
        return opinions

    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Complete aspect-based sentiment analysis using lexicon approach.
        """
        doc = self.nlp(text)
        aspects = []

        for token in doc:
            if token.pos_ == "NOUN":
                opinions = self.extract_opinions(token)
                sentiment_score = 0.0

                # Aggregate sentiment scores of all opinions
                for opinion in opinions:
                    score = self.sentiment_analyzer.polarity_scores(opinion)['compound']
                    sentiment_score += score

                # Determine sentiment label
                if sentiment_score > 0.05:
                    sentiment_label = "positive"
                elif sentiment_score < -0.05:
                    sentiment_label = "negative"
                else:
                    sentiment_label = "neutral"

                aspect = AspectSentiment(
                    aspect=token.text,
                    sentiment=sentiment_label,
                    confidence=min(abs(sentiment_score), 1.0),
                    text_span=(token.idx, token.idx + len(token.text))
                )
                aspects.append(aspect)

        return aspects


if __name__ == "__main__":
    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service."
    ]

    analyzer = LexiconABSA()
    for sentence in test_sentences:
        print(f"\n{'=' * 50}")
        print(f"Testing: {sentence}")
        results = analyzer.analyze(sentence)

        for r in results:
            print(f"Aspect: {r.aspect}, Sentiment: {r.sentiment}, Confidence: {r.confidence}")


            ##"slow" - VADER doesn't recognize this as negative in all contexts
            ## "quick" - VADER sees this as neutral (0.0), not positive
            ## VADER is optimized for social media language, not all descriptive adjectives