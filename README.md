# Movie Recommendation & Rating Prediction System

A multi-approach movie recommendation engine built in Python using **IMDB & TMDB movie metadata** across **English (`en`), Hindi (`hi`), and Tamil (`ta`)** films.  
It combines content-based filtering, user preference and mood filtering, association rule mining (FP-Growth), and supervised rating-category classification in a single end-to-end Jupyter/Colab notebook.

---

## Features

- **Content-Based Recommendations (TF-IDF + Cosine Similarity):** Suggests top-N similar movies based on combined plot overview, genres, cast, director, and music composer metadata using unigram + bigram TF-IDF features.
- **Preference-Based Filtering:** Filter movies by any combination of genre, actor, director, language, and minimum rating.
- **Mood-Based Recommendations:** Maps user moods to genres and returns the highest-rated matches (`happy` → Comedy, `sad` → Drama, `excited` → Action, `romantic` → Romance, `thriller` → Thriller).
- **Association Rule Mining (FP-Growth):** Discovers frequent co-occurring patterns across genres, top cast members, directors, and languages to recommend movies via `mlxtend` rules ranked by **lift**.
- **Movie Rating Category Prediction:** Predicts whether a movie is `Average` (< 7), `Good` (7–7.9), or `Excellent` (≥ 8) using **Multinomial Naive Bayes** and **Logistic Regression** trained on **SMOTE-balanced** TF-IDF vectors.
- **Movie Details Lookup:** Displays title, genres, director, cast, language, and final rating for any matched movie.
- **Model Export:** Serializes the processed dataset, similarity matrix, rules, vectorizer, and classifier as `.pkl` files with `joblib` for downstream deployment (e.g., Streamlit/Flask).

---

## Dataset

- **Source:** [IMDB and TMDB Movie Metadata Big Dataset (1M)](https://www.kaggle.com/datasets/shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m) on Kaggle (`shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m`).
- **Loaded CSV:** `IMDB TMDB Movie Metadata Big Dataset (1M).csv` (**46,817 rows × 42 columns**).
- **Rating fallback logic (`get_final_rating`):** Uses the first available rating in priority order:
  1. `IMDB_Rating`
  2. `vote_average`
  3. `AverageRating`
  4. `Meta_score / 10`
- **Filtering applied:**
  - Keeps rows with a valid `final_rating` and an `overview` longer than 20 characters.
  - Filters to English (`en`), Hindi (`hi`), and Tamil (`ta`) titles.
  - Result: **29,484 movies × 8 core columns** (`title`, `overview`, `genres_list`, `Cast_list`, `Director`, `Music_Composer`, `original_language`, `final_rating`).

### Rating Category Distribution (Before Balancing)

| Category | Rule | Count |
| --- | --- | ---: |
| `Average` | `final_rating < 7` | 23,132 |
| `Good` | `7 <= final_rating < 8` | 5,514 |
| `Excellent` | `final_rating >= 8` | 838 |

After an 80/20 stratified train/test split and `SMOTE(random_state=42)` on the training TF-IDF matrix (`23,587 × 5,000`), each class is balanced to **18,506 samples** (**55,518 total**).

---

## How It Works

```text
IMDB/TMDB CSV
     │
     ▼
Preprocessing & Filtering (final_rating, overview > 20 chars, en/hi/ta)
     │
     ├──► Combined `tags` text ──► TF-IDF (1,2-grams, 5000 features) ──► Cosine Similarity ──► recommend()
     │
     ├──► Metadata filters ──► recommend_by_preferences() / mood_recommendation() / movie_details()
     │
     ├──► Item transactions (genres + top 3 cast + director + language)
     │         └──► FP-Growth (min_support=0.05) + Association Rules (confidence >= 0.6) ──► fp_recommend()
     │
     └──► Stratified Split + TF-IDF (unigrams) + SMOTE
               └──► Multinomial Naive Bayes & Logistic Regression ──► predict_movie_category()
```

---

## Example Usage & Sample Outputs

### 1. Similar Movies (Content-Based)
```python
recommend("Inception", top_n=5)
```
```text
Top 5 movies similar to 'Inception':
1. Taken (Similarity: 0.327)
2. Interstellar (Similarity: 0.269)
3. Harry Potter and the Half-Blood Prince (Similarity: 0.258)
4. The Amazing Spider-Man (Similarity: 0.239)
5. Robin Hood (Similarity: 0.162)
```

### 2. Filter by User Preferences
```python
recommend_by_preferences(genre="Action", min_rating=8, language="en")
```
```text
Recommended Movies:
Inception
The Dark Knight
The Avengers
Deadpool
Avengers: Infinity War
```

### 3. Mood-Based Recommendation
```python
mood_recommendation("excited")
```
```text
User Mood: excited
Recommended Genre: Action

Recommended Movies:
What's New Scooby-Doo? Vol. 4: Merry Scary Holiday
The Dark Knight
The Lord of the Rings: The Return of the King
The Lord of the Rings: The Fellowship of the Ring
Inception
```

### 4. FP-Growth Pattern-Based Recommendation
Built from **21,887 transactions** and **50,054 unique items** (`min_support=0.05`, `confidence >= 0.6`, sorted by `lift`).
```python
fp_recommend(['Comedy', 'Family'])
```
```text
User Input: ['Comedy', 'Family']

Top Matching Rule:
IF ['Family'] THEN ['en', 'Comedy']

Recommended Movies:
Deadpool
Forrest Gump
The Wolf of Wall Street
Inside Out
Up
```

### 5. Rating Category Classification

| Model | Accuracy | Macro Avg F1 | Weighted Avg F1 |
| --- | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | 42.1% (`0.4211`) | 0.37 | 0.43 |
| **Logistic Regression** (`C=2`, `max_iter=2000`, `lbfgs`) | **51.7%** (`0.5168`) | **0.43** | **0.52** |

*Note: Metrics above reflect the saved notebook evaluation output (test support: 805 samples — Average: 440, Good: 286, Excellent: 79).*

```python
predict_movie_category("Inception", model_type='nb')  # Predicted Category: Average
predict_movie_category("Inception", model_type='lr')  # Predicted Category: Excellent
```

---

## Exported Artifacts

Running the final cell saves 5 `joblib` files for reuse in a web app or API:

| File | Description |
| --- | --- |
| `movie_database.pkl` | Cleaned DataFrame containing titles and movie metadata |
| `cosine_sim.pkl` | Pairwise cosine similarity matrix |
| `fp_growth_rules.pkl` | FP-Growth association rules with antecedents/consequents as lists |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `logistic_model.pkl` | Trained Logistic Regression rating classifier |

---

## Tech Stack

- **Language:** Python 3
- **Data & ML:** `pandas`, `scikit-learn`, `imbalanced-learn` (`SMOTE`)
- **Pattern Mining:** `mlxtend` (`TransactionEncoder`, `fpgrowth`, `association_rules`)
- **Dataset Access & Persistence:** `kagglehub`, `joblib`
- **Environment:** Google Colab / Jupyter Notebook

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies**
   ```bash
   pip install pandas scikit-learn imbalanced-learn mlxtend kagglehub joblib jupyter
   ```

3. **Run the notebook**
   - Open `movie_recommendation.ipynb` in Jupyter Notebook or Google Colab.
   - Ensure the Kaggle dataset CSV (`IMDB TMDB Movie Metadata Big Dataset (1M).csv`) is in the same directory as the notebook (or load it directly from the `path` returned by `kagglehub.dataset_download(...)`).
   - Run all cells sequentially.

> **Memory note:** Computing the full dense cosine similarity matrix for ~29,484 movies requires significant RAM (~6.5 GB for `float64`). In lower-memory environments, consider using `sklearn.metrics.pairwise.linear_kernel` on demand or sampling a subset of rows.

---

## Future Improvements

- Build an interactive **Streamlit** or **Flask** frontend using the exported `.pkl` files.
- Keep separate TF-IDF vectorizer variables for the classifier (`tfidf_clf`) and similarity engine (`tfidf_sim`) to avoid overwriting the unigram vectorizer.
- Reset DataFrame index (`df.reset_index(drop=True)`) after filtering so label and positional indices always stay aligned.
- Switch from a dense similarity matrix to sparse top-K retrieval (e.g., `NearestNeighbors` or `linear_kernel` per query) to reduce memory usage.
- Add collaborative filtering or hybrid ranking (combining similarity score with rating/popularity).
