"""Data loading and preparation for Reddit discussions."""

import json
from typing import List, Dict, Tuple
from pathlib import Path
import numpy as np


class RedditDataLoader:
    """Load and prepare Reddit discussion data."""

    @staticmethod
    def load_from_json(filepath: str) -> Tuple[List[str], List[Dict]]:
        """
        Load Reddit discussions from JSON file.

        Expected JSON format:
        [
            {
                "text": "discussion text...",
                "upvotes": 100,
                "awards": 5,
                "timestamp": 1234567890,
                "url": "https://reddit.com/r/...",
                "subreddit": "subreddit_name"
            }
        ]

        Args:
            filepath: Path to JSON file

        Returns:
            Tuple of (texts, metadata)
        """
        with open(filepath, 'r') as f:
            data = json.load(f)

        texts = []
        metadata = []

        for item in data:
            texts.append(item.get("text", ""))
            metadata.append({
                "upvotes": item.get("upvotes", 0),
                "awards": item.get("awards", 0),
                "timestamp": item.get("timestamp", 0),
                "url": item.get("url", ""),
                "subreddit": item.get("subreddit", "")
            })

        return texts, metadata

    @staticmethod
    def save_to_json(texts: List[str], metadata: List[Dict], filepath: str):
        """Save Reddit discussions to JSON."""
        data = []
        for text, meta in zip(texts, metadata):
            data.append({"text": text, **meta})

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def create_sample_dataset() -> Tuple[List[str], List[Dict]]:
        """Create sample Reddit discussion dataset for demonstration."""
        sample_data = [
            {
                "text": "Python is great for data science because it has numpy, pandas, and scikit-learn. The syntax is clean and readable, making it easier to learn for beginners.",
                "upvotes": 342,
                "awards": 12,
                "subreddit": "learnprogramming",
                "url": "https://reddit.com/r/learnprogramming/comments/abc123"
            },
            {
                "text": "I'd recommend starting with Python if you're new to programming. It's forgiving, has great documentation, and there's a huge community. Try doing small projects first.",
                "upvotes": 521,
                "awards": 8,
                "subreddit": "learnprogramming",
                "url": "https://reddit.com/r/learnprogramming/comments/def456"
            },
            {
                "text": "For data science, Python dominates because of the ML ecosystem. TensorFlow, PyTorch, scikit-learn - all Python. You'd be hard-pressed to do serious ML without it.",
                "upvotes": 198,
                "awards": 5,
                "subreddit": "datascience",
                "url": "https://reddit.com/r/datascience/comments/ghi789"
            },
            {
                "text": "JavaScript is essential if you want to build web applications. Node.js makes backend development possible in JS, and frameworks like React dominate frontend.",
                "upvotes": 456,
                "awards": 15,
                "subreddit": "learnprogramming",
                "url": "https://reddit.com/r/learnprogramming/comments/jkl012"
            },
            {
                "text": "Best programming language to learn in 2024? Honestly, it depends on your goals. Web dev? JavaScript/TypeScript. Data science? Python. Systems? Rust or Go.",
                "upvotes": 723,
                "awards": 22,
                "subreddit": "learnprogramming",
                "url": "https://reddit.com/r/learnprogramming/comments/mno345"
            },
            {
                "text": "Git is essential for any programmer. Even solo projects benefit from version control. Use GitHub, GitLab, or Gitea to store your code.",
                "upvotes": 234,
                "awards": 7,
                "subreddit": "learnprogramming",
                "url": "https://reddit.com/r/learnprogramming/comments/pqr678"
            },
            {
                "text": "Docker makes deployment so much easier. Containerization ensures your app runs the same way in dev, staging, and production. Highly recommend learning it.",
                "upvotes": 489,
                "awards": 11,
                "subreddit": "devops",
                "url": "https://reddit.com/r/devops/comments/stu901"
            },
            {
                "text": "Machine learning isn't as scary as it seems. Start with Kaggle competitions, understand the math behind algorithms, and practice with real datasets.",
                "upvotes": 367,
                "awards": 9,
                "subreddit": "MachineLearning",
                "url": "https://reddit.com/r/MachineLearning/comments/vwx234"
            },
            {
                "text": "SQL is still king for databases. Learn SQL first before NoSQL. Most production systems use relational databases, and SQL skills are always in demand.",
                "upvotes": 612,
                "awards": 18,
                "subreddit": "learnprogramming",
                "url": "https://reddit.com/r/learnprogramming/comments/yza567"
            },
            {
                "text": "DevOps is becoming essential knowledge. CI/CD pipelines, infrastructure as code, monitoring - all critical. Tools like Kubernetes are game changers.",
                "upvotes": 445,
                "awards": 14,
                "subreddit": "devops",
                "url": "https://reddit.com/r/devops/comments/bcd890"
            }
        ]

        texts = [item["text"] for item in sample_data]
        metadata = [{k: v for k, v in item.items() if k != "text"} for item in sample_data]

        return texts, metadata

    @staticmethod
    def create_benchmark_queries() -> List[Dict]:
        """Create benchmark queries with relevant document indices."""
        return [
            {
                "query": "What programming language should I learn first?",
                "relevant_indices": [0, 1, 4]
            },
            {
                "query": "Best languages for machine learning and data science",
                "relevant_indices": [0, 2, 7]
            },
            {
                "query": "How to get started with web development?",
                "relevant_indices": [1, 3, 4]
            },
            {
                "query": "DevOps tools and practices for deployment",
                "relevant_indices": [6, 9]
            },
            {
                "query": "Database and SQL for backend development",
                "relevant_indices": [8]
            }
        ]
