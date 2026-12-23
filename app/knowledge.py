"""Knowledge base: markdown help-centre articles, chunked + TF-IDF retrieval."""
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge"


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.chunks = []  # {title, text, source}
        for path in sorted(kb_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            title, body = raw.split("\n", 1)
            title = title.lstrip("# ").strip()
            # chunk by sentence groups of ~2 sentences for tighter citations
            sentences = [s.strip() for s in body.replace("\n", " ").split(". ") if s.strip()]
            for i in range(0, len(sentences), 2):
                text = ". ".join(sentences[i:i + 2]).strip()
                if text and not text.endswith("."):
                    text += "."
                if text:
                    self.chunks.append({"title": title, "text": text, "source": path.name})
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [f"{c['title']}. {c['text']}" for c in self.chunks])

    def search(self, query: str, top_k: int = 3):
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [{"title": self.chunks[i]["title"], "text": self.chunks[i]["text"],
                 "source": self.chunks[i]["source"], "score": round(float(scores[i]), 4)}
                for i in ranked if scores[i] > 0]
