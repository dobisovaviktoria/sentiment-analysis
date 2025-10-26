import re
from typing import List, Optional
from .base_absa import ABSAAnalyzer, AspectSentiment
import ollama

class LLMABSA(ABSAAnalyzer):
    def __init__(self, model_name: str = "llama3", verbose: bool = False):
        self.model_name = model_name
        self.verbose = verbose # does not print debug info

    def _generate_prompt(self, text: str) -> str:
        # each example in the prompt teaches the model something different
        # 1. Mixed sentiment
        # 2. Multiple positive sentiments
        # 3. Negation and neutral
        # 4. Negation in longer sentence
        # 5. Compound aspect
        prompt = """You are performing Aspect-Based Sentiment Analysis (ABSA).

                    Extract all aspects (products, services, features) mentioned in the sentence and determine the sentiment expressed toward each aspect.

                    Examples (study these carefully):

                    Input: "The pizza was delicious but the service was terrible."
                    Aspect: pizza, Sentiment: positive, Confidence: 0.9
                    Aspect: service, Sentiment: negative, Confidence: 0.95

                    Input: "Good food and friendly staff."
                    Aspect: food, Sentiment: positive, Confidence: 0.85
                    Aspect: staff, Sentiment: positive, Confidence: 0.9

                    Input: "The food wasn't bad but nothing special."
                    Aspect: food, Sentiment: neutral, Confidence: 0.7

                    Input: "I didn't like the slow service but the atmosphere was nice."
                    Aspect: service, Sentiment: negative, Confidence: 0.85
                    Aspect: atmosphere, Sentiment: positive, Confidence: 0.8

                    Input: "The battery life is amazing."
                    Aspect: battery life, Sentiment: positive, Confidence: 0.95

                    What NOT to do (common mistakes):
                    - Do NOT extract pronouns (I, you, me, him, her) as aspects
                    - Do NOT include adjectives alone without the noun (extract "service", not just "slow")
                    - Do NOT add explanations or commentary
                    - Do NOT use markdown formatting or extra punctuation

                    Rules:
                    - Aspect: Extract the noun or noun phrase being discussed (e.g., "food", "service", "battery life")
                    - Sentiment: Must be exactly one of: positive, negative, neutral
                    - Confidence: A number between 0.0 and 1.0 indicating certainty
                    - Format: Each aspect on a new line as "Aspect: <name>, Sentiment: <sentiment>, Confidence: <score>"
                    - Extract ONLY aspects that are explicitly mentioned in the text
                    - If an aspect has mixed signals, use "neutral" sentiment

                    Now analyze this sentence:
                    "{text}"

                    Output (one aspect per line):"""
        return prompt.format(text=text)

    def _call_ollama(self, prompt: str, max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": 0.1, # controls creativity, we want the same output all the time -> no creativity
                        "top_p": 0.9, # uses the top 90% most likely words
                        "num_predict": 256, # max number of tokens
                    }
                )
                return response['message']['content'].strip()

            except Exception as e:
                if self.verbose:
                    print(f"Ollama call failed (attempt {attempt + 1}/{max_retries}): {e}")

                if attempt == max_retries - 1:
                    raise RuntimeError(f"Ollama failed after {max_retries} retries: {e}")

        return ""

    def _parse_output(self, raw_output: str, text: str) -> List[AspectSentiment]:
        results = []

        pattern = re.compile(
            r"Aspect\s*[:\-]\s*(.+?)\s*[,;]\s*Sentiment\s*[:\-]\s*(positive|negative|neutral)\s*[,;]\s*Confidence\s*[:\-]\s*([0-9]*\.?[0-9]+)",
            re.IGNORECASE
        )

        # extracts information we need based on regular expression matching
        for line in raw_output.splitlines():
            match = pattern.search(line)
            if match:
                aspect_text = match.group(1).strip()
                sentiment = match.group(2).lower()

                try:
                    confidence = float(match.group(3))
                except ValueError:
                    confidence = 0.5 # default

                # confidence always between [0, 1]
                # max(0.0, min(1.0, 1.5))  -> 1.0 (too high, cap at 1.0)
                # max(0.0, min(1.0, -0.5))  -> 0.0 (too low, cap at 0.0)
                # max(0.0, min(1.0, 0.7))  -> 0.7 (fine, no change)
                confidence = max(0.0, min(1.0, confidence))

                text_span = self._find_aspect_span(aspect_text, text)

                results.append(
                    AspectSentiment(
                        aspect=aspect_text,
                        sentiment=sentiment,
                        confidence=confidence,
                        text_span=text_span
                    )
                )

        return results

    def _find_aspect_span(self, aspect_text: str, text: str) -> Optional[tuple]:
        # e.g. "The pizza was delicious." pizza -> starts at char 4
        start = text.lower().find(aspect_text.lower())

        if start >= 0:
            return (start, start + len(aspect_text))
        else:
            return None

    def analyze(self, text: str) -> List[AspectSentiment]:
        # Handle empty input
        if not text or not text.strip():
            return []

        prompt = self._generate_prompt(text)

        try:
            raw_output = self._call_ollama(prompt)
        except RuntimeError as e:
            if self.verbose:
                print(f"Failed to get response from Ollama: {e}")
            return []

        results = self._parse_output(raw_output, text)

        if not results and self.verbose:
            print("Warning: Could not parse any valid aspects from LLM output")

        return results


# if __name__ == "__main__":
#     print("Testing LLM-Based ABSA")
#     print("=" * 60)
#
#     analyzer = LLMABSA(model_name="llama3", verbose=True)
#
#     test_sentences = [
#         "The pizza was delicious but the service was terrible.",
#         "Good food and friendly staff.",
#         "The bad pizza made me sick.",
#         "Excellent service with quick delivery.",
#         "I did not like the slow service.",
#         "The service wasn't terrible.",
#         "The battery life is amazing but the screen is just okay.",
#         "I'm not impressed with the camera quality.",
#     ]
#
#     for sentence in test_sentences:
#         print(f"\n{'=' * 60}")
#         print(f"Input: {sentence}")
#         print(f"{'-' * 60}")
#
#         try:
#             aspect_results = analyzer.analyze(sentence)
#
#             if aspect_results:
#                 for r in aspect_results:
#                     print(f"  Aspect: '{r.aspect}'")
#                     print(f"  Sentiment: {r.sentiment}")
#                     print(f"  Confidence: {r.confidence:.3f}")
#                     print(f"  Span: {r.text_span}")
#                     print()
#             else:
#                 print("  No aspects detected\n")
#
#         except Exception as e:
#             print(f"  Error: {e}\n")