from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class AspectSentiment:
    """
    Data structure to store aspect–sentiment pairs.
    """
    aspect: str
    sentiment: str  # 'positive', 'negative', or 'neutral'
    confidence: float  # score between 0 and 1
    text_span: Optional[Tuple[int, int]] = None  # character positions (start, end)


class ABSAAnalyzer:
    """
    Base interface for all ABSA implementations.
    """
    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Analyze text and extract aspect–sentiment pairs.
        """
        raise NotImplementedError("Subclasses must implement this method.")
