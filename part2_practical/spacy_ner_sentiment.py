import spacy
from spacy.matcher import PhraseMatcher

nlp = spacy.load("en_core_web_sm")
reviews = ["I love this product!", "Terrible quality, very disappointed."]

# NER
for review in reviews:
    doc = nlp(review)
    print([(ent.text, ent.label_) for ent in doc.ents])

# Rule-based sentiment
positive = ["love", "great", "excellent"]
negative = ["terrible", "bad", "disappointed"]
matcher = PhraseMatcher(nlp.vocab)
patterns = [nlp.make_doc(word) for word in positive + negative]
matcher.add("Sentiment", patterns)

for review in reviews:
    doc = nlp(review)
    matches = matcher(doc)
    sentiment = "Positive" if any(doc[start:end].text in positive for _, start, end in matches) else "Negative"
    print(f"Review: {review} → Sentiment: {sentiment}")
