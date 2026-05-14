import re
import math
from typing import List, Dict, Any

class FraudDetector:
    def __init__(self):
        # Extended spam keywords
        self.spam_keywords = [
            'work from home', 'make money fast', 'easy money', 
            'no experience needed', 'get rich quick', 'guaranteed income', 
            'pyramid scheme', 'multi-level marketing', 'mlm', 
            'commission only', 'unlimited earning potential', 
            'be your own boss', 'start immediately', 'no interview required', 
            'urgent hiring', 'cash payment'
        ]
        
        self.negative_words = ['urgent', 'immediate', 'guaranteed', 'free', 'easy', 'quick', 'spam']
        self.positive_words = ['professional', 'team', 'growth', 'career', 'development', 'skills']

    def analyze(self, title: str, description: str) -> Dict[str, Any]:
        title = title.lower()
        description = description.lower()
        content = f"{title} {description}"
        
        spam_matches = []
        spam_score = 0.0
        
        # Keyword based heuristics
        for keyword in self.spam_keywords:
            if keyword in content:
                spam_matches.append(keyword)
                spam_score += 0.15
        
        # Punctuation/Capitals heuristic analysis
        caps_ratio = sum(1 for c in content if c.isupper()) / max(len(content), 1)
        if caps_ratio > 0.3 and len(content) > 50:
            spam_score += 0.15
            spam_matches.append("Excessive capitalization")
            
        punct_ratio = len(re.findall(r'[!?]{2,}', content)) / max(len(content), 1)
        if punct_ratio > 0.05:
            spam_score += 0.1
            spam_matches.append("Excessive punctuation")
            
        # Description length
        if len(description) < 50:
            spam_score += 0.1
            spam_matches.append("Description too short")
            
        # Sentiment heuristic
        neg_count = sum(1 for w in self.negative_words if w in content)
        pos_count = sum(1 for w in self.positive_words if w in content)
        
        sentiment = "neutral"
        if neg_count > pos_count * 2 and neg_count > 3:
            sentiment = "spam"
            spam_score += 0.2
        elif neg_count > pos_count:
            sentiment = "negative"
        elif pos_count > neg_count:
            sentiment = "positive"
            
        # Language Quality (sentence avg length)
        sentences = [s.strip() for s in re.split(r'[.!?]+', description) if s.strip()]
        avg_sentence_len = sum(len(s) for s in sentences) / max(len(sentences), 1)
        
        lang_quality = 0.7
        if avg_sentence_len < 20:
            lang_quality -= 0.2
        if avg_sentence_len > 100:
            lang_quality -= 0.1
            
        fraud_probability = min(spam_score, 1.0)
        is_suspicious = fraud_probability >= 0.5
        
        reason = "Content analysis completed"
        if len(spam_matches) > 0:
            reason = f"Detected {len(spam_matches)} spam indicators"
            
        return {
            "fraud_probability": round(fraud_probability, 4),
            "is_suspicious": is_suspicious,
            "sentiment": sentiment,
            "spam_patterns_detected": spam_matches,
            "language_quality_score": round(max(0, lang_quality), 4),
            "reason": reason
        }

# Singleton instance
fraud_detector = FraudDetector()
