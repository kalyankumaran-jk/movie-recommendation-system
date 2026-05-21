import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies_data.csv")

# Remove empty values
movies.dropna(inplace=True)

# Convert text into vectors
cv = CountVectorizer(stop_words='english')

vectors = cv.fit_transform(movies['overview']).toarray()

# Calculate similarity
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie):

    movie_index = movies[movies['original_title'].str.lower() == movie.lower()].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movie_list:
        recommended_movies.append(movies.iloc[i[0]].original_title)

    return recommended_movies

# Website title
st.title("🎬 Movie Recommendation System")

# Dropdown
selected_movie = st.selectbox(
    "Choose a movie",
    movies['original_title'].values
)

# Button
if st.button("Recommend"):

    recommendations = recommend(selected_movie)

    st.subheader("Recommended Movies:")

    for movie in recommendations:
        st.write(movie)