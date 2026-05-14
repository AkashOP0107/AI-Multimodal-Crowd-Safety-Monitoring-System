from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample data
items = [
    "I love action movies",
    "Romantic movies are great",
    "I enjoy watching horror films",
    "Comedy movies are fun"
]

# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(items)

# User input
user_input = input("Enter your preference: ")

# Convert input to vector
user_vec = vectorizer.transform([user_input])

# Compute similarity
similarity = cosine_similarity(user_vec, vectors)

# Find best match
index = similarity.argmax()

print("Recommended item:", items[index])