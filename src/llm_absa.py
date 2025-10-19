# Finally, it's giving me something
# Not quite finished, but it's working
# I'll finish it up later
# Respectfully, I'm in tears and need some good crying myself to sleep


import re
from typing import List
from base import ABSAAnalyzer, AspectSentiment
import ollama

class LLMABSA(ABSAAnalyzer):
    def __init__(self, model_name="llama3"):
        self.model_name = model_name

    def _generate_prompt(self, text: str) -> str:
        prompt = (
            "You are performing Aspect-Based Sentiment Analysis (ABSA).\n"
            "DO NOT greet or explain anything. DO NOT ask for more input.\n"
            "Identify all aspects in the following sentence and their sentiment.\n"
            "Use only: positive, negative, or neutral.\n"
            "Give a confidence score between 0.0 and 1.0.\n"
            "Respond ONLY with lines in this format:\n"
            "Aspect: <aspect>, Sentiment: <positive/negative/neutral>, Confidence: <0.0-1.0>\n\n"
            f"Sentence: \"{text}\"\n"
            "You MUST output only lines starting with 'Aspect:' and nothing else."
        )
        return prompt

    def _call_ollama(self, prompt: str) -> str:
        for attempt in range(3):
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response['message']['content'].strip()
            except Exception as e:
                print(f"Ollama generation failed (attempt {attempt+1}/3): {e}")
        raise RuntimeError("Ollama failed after multiple retries")

    def analyze(self, text: str) -> List[AspectSentiment]:
        results = []
        prompt = self._generate_prompt(text)
        raw_output = self._call_ollama(prompt)

        print("\n--- Raw Ollama Output ---")
        print(raw_output)
        print("--------------------------")

        # Flexible regex to handle minor variations
        pattern = re.compile(
            r"Aspect\s*[:\-]\s*(.+?)\s*[,;]\s*Sentiment\s*[:\-]\s*(positive|negative|neutral)\s*[,;]\s*Confidence\s*[:\-]\s*([0-9]*\.?[0-9]+)",
            re.IGNORECASE
        )

        for line in raw_output.splitlines():
            match = pattern.search(line)
            if match:
                aspect_text = match.group(1).strip()
                sentiment = match.group(2).lower()
                confidence = float(match.group(3))
                start = text.lower().find(aspect_text.lower())
                end = start + len(aspect_text) if start >= 0 else 0
                results.append(
                    AspectSentiment(
                        aspect=aspect_text,
                        sentiment=sentiment,
                        confidence=confidence,
                        text_span=(start, end)
                    )
                )

        if not results:
            print("Warning: Could not parse any valid aspects from LLM output")

        return results


# Test
if __name__ == "__main__":
    analyzer = LLMABSA()
    test_sentences = [
        "The pizza was delicious but the service was terrible.",
        "Good food and friendly staff.",
        "The bad pizza made me sick.",
        "Excellent service with quick delivery.",
        "I did not like the slow service.",
        "The service wasn't terrible."
    ]

    for sentence in test_sentences:
        print(f"\n{'=' * 50}")
        print(f"Testing: {sentence}")
        aspect_results = analyzer.analyze(sentence)
        for r in aspect_results:
            print(f"Aspect: {r.aspect}, Sentiment: {r.sentiment}, Confidence: {r.confidence:.4f}, Span: {r.text_span}")