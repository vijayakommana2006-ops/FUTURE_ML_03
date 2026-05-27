from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
# Job Description
job_description = """
Python Machine Learning Data Analysis SQL Communication
"""
# Candidate Resumes
resumes = [
    "Python Machine Learning SQL Data Analysis",
    "Java Web Development HTML CSS",
    "Python Data Science Communication Machine Learning",
    "C++ Networking Operating Systems"
]
# Candidate Names
candidates = [
    "Candidate 1",
    "Candidate 2",
    "Candidate 3",
    "Candidate 4"
]
# Convert text into vectors
documents = [job_description] + resumes
vectorizer = CountVectorizer()
matrix = vectorizer.fit_transform(documents)
# Similarity scores
similarity = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
scores = []
print("\n===== RESUME SCREENING RESULTS =====\n")
for i in range(len(candidates)):
    score = round(similarity[i] * 100, 2)
    scores.append(score)
    print(candidates[i])
    print("Matching Score :", score, "%")
# Graph
plt.bar(candidates, scores)
plt.title("Candidate Resume Matching Scores")
plt.xlabel("Candidates")
plt.ylabel("Matching Score (%)")
# Save graph image
plt.savefig("Resume-Graph.png")
# Show graph
plt.show()