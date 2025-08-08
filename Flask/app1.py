# from lib2to3.pgen2.pgen import DFAState
# import numpy as np
# import pandas as pd
# import seaborn as sb
# import matplotlib.pyplot as plt
# import plotly.offline as py
# import plotly.graph_objs as go
# import seaborn as sns
# import warnings
# warnings.filterwarnings('always')
# warnings.filterwarnings('ignore')
# import nltk
# nltk.download('punkt')
# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize
# from sklearn.metrics.pairwise import linear_kernel
# from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.feature_extraction.text import TfidfVectorizer
# import flask
# from flask import Flask, redirect, render_template, request, url_for
# import pickle

# app = Flask(__name__)

# # Define tfidf_matrix globally
# tfidf_matrix = None

# # Load the updated dataset
# zomato_df = pd.read_csv(r'C:\Users\avina\Desktop\Mansi\pending\Restaurant-Recommendation-System\Flask\restaurant1.csv')

# def get_recommendations(restaurant_name):
#     # Find the details of the input restaurant
#     input_restaurant = zomato_df[zomato_df['name'] == restaurant_name].iloc[0]

#     # Get the first keyword of the cuisine of the input restaurant
#     first_cuisine_keyword = input_restaurant['cuisines'].split()[0]

#     # Filter restaurants with cuisines that start with the first keyword
#     similar_restaurants = zomato_df[zomato_df['cuisines'].apply(lambda x: x.split()[0] == first_cuisine_keyword)]

#     # Sort by Mean Rating (in descending order)
#     top_restaurants = similar_restaurants.sort_values(by='Mean Rating', ascending=False)

#     # Remove duplicates while preserving order
#     top_restaurants = top_restaurants[~top_restaurants.duplicated(subset=['name', 'cuisines', 'cost'], keep='first')]

#     # Convert cost to thousands
#     top_restaurants['cost'] = top_restaurants['cost']
    
#     return top_restaurants.head(10)


# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/recommend', methods=['GET'])
# def recommend():
#     return render_template('recommend.html')

# @app.route('/result', methods=['GET', 'POST'])
# def result():
#     if request.method == 'POST':
#         restaurant_name = request.form.get('restaurant_name')
#         if not restaurant_name:
#             return "Error: No restaurant name provided. Please go back and enter a restaurant name."
#         top_restaurants = get_recommendations(restaurant_name)
#         if isinstance(top_restaurants, str):
#             # If top_restaurants is a string, it's an error message
#             return top_restaurants
#         top_restaurants_list = top_restaurants.to_dict('records')
#         return render_template('result.html', recommended_restaurants=top_restaurants_list)
#     else:
#         return redirect(url_for('home'))

# if __name__ == '__main__':
#     app.run(debug=True)




import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import plotly.offline as py
import plotly.graph_objs as go
import seaborn as sns
import warnings
warnings.filterwarnings('always')
warnings.filterwarnings('ignore')
import nltk
nltk.download('punkt')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.metrics.pairwise import linear_kernel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
import flask
from flask import Flask, redirect, render_template, request, url_for
import pickle

# Initialize Flask application
app = Flask(__name__)

# Define tfidf_matrix globally.
# Note: tfidf_matrix is imported but not used in the current get_recommendations logic.
# If you plan to use TF-IDF for content-based recommendations, this matrix would be
# computed here after loading the data and used in a more sophisticated
# recommendation function.
tfidf_matrix = None

# Load the dataset
# IMPORTANT: Ensure this path is correct on your system.
zomato_df = pd.read_csv(r'C:\Users\avina\Desktop\Mansi\completed\Restaurant-Recommendation-System\Flask\restaurant1.csv')

def get_recommendations(restaurant_name):
    """
    Generates restaurant recommendations based on cuisine keyword and Mean Rating.

    Args:
        restaurant_name (str): The name of the restaurant to get recommendations for.

    Returns:
        pandas.DataFrame: A DataFrame of up to 10 recommended restaurants,
                          or an empty DataFrame if the input restaurant is not found.
    """
    # Find the details of the input restaurant
    # Use .copy() to avoid SettingWithCopyWarning if you modify this DataFrame later
    input_restaurant_df = zomato_df[zomato_df['name'] == restaurant_name].copy()

    # Handle case where the input restaurant name is not found
    if input_restaurant_df.empty:
        print(f"Restaurant '{restaurant_name}' not found in the dataset.")
        return pd.DataFrame() # Return an empty DataFrame

    input_restaurant = input_restaurant_df.iloc[0]

    # Get the first keyword of the cuisine of the input restaurant
    # Ensure 'cuisines' column exists and contains string values
    if 'cuisines' not in input_restaurant or not isinstance(input_restaurant['cuisines'], str):
        print(f"Cuisines information missing or invalid for '{restaurant_name}'.")
        return pd.DataFrame()

    first_cuisine_keyword = input_restaurant['cuisines'].split()[0]

    # Filter restaurants with cuisines that start with the first keyword
    # Ensure 'cuisines' column exists and contains string values for all rows
    similar_restaurants = zomato_df[
        zomato_df['cuisines'].apply(lambda x: isinstance(x, str) and x.split()[0] == first_cuisine_keyword)
    ].copy() # Use .copy() to ensure you're working on a copy

    # Handle case where no similar restaurants are found based on cuisine keyword
    if similar_restaurants.empty:
        print(f"No similar restaurants found based on cuisine keyword '{first_cuisine_keyword}'.")
        return pd.DataFrame()

    # Sort by 'Mean Rating' in descending order
    # Ensure 'Mean Rating' column exists
    if 'Mean Rating' not in similar_restaurants.columns:
        print("Error: 'Mean Rating' column not found in the dataset.")
        return pd.DataFrame()

    top_restaurants = similar_restaurants.sort_values(by='Mean Rating', ascending=False)

    # Remove duplicates while preserving order
    # Define subset for duplication check more robustly
    deduplication_subset = ['name', 'cuisines', 'cost']
    # Filter out columns not present in the DataFrame before using them in subset
    existing_subset = [col for col in deduplication_subset if col in top_restaurants.columns]
    if existing_subset:
        top_restaurants = top_restaurants[~top_restaurants.duplicated(subset=existing_subset, keep='first')]
    else:
        print("Warning: No suitable columns for deduplication found. Skipping deduplication.")


    # The line below was redundant and did nothing.
    # If you intended to convert 'cost' to thousands, you would do:
    # top_restaurants['cost'] = top_restaurants['cost'] / 1000
    # Otherwise, this line can be safely removed.

    return top_restaurants.head(10)

@app.route('/')
def home():
    """Renders the home page."""
    return render_template('index.html')

@app.route('/recommend', methods=['GET'])
def recommend():
    """Renders the recommendation input page."""
    return render_template('recommend.html')

@app.route('/result', methods=['GET', 'POST'])
def result():
    """
    Processes the recommendation request and displays results.
    Handles POST requests with restaurant name and redirects GET requests to home.
    """
    if request.method == 'POST':
        restaurant_name = request.form.get('restaurant_name')
        if not restaurant_name:
            # Render result.html with an error message if no name is provided
            return render_template('result.html', recommended_restaurants=[],
                                   error_message="Error: No restaurant name provided. Please go back and enter a restaurant name.")

        # Get recommendations using the function
        top_restaurants = get_recommendations(restaurant_name)

        # Check if the returned DataFrame is empty (meaning no recommendations found or error)
        if top_restaurants.empty:
            return render_template('result.html', recommended_restaurants=[],
                                   error_message=f"No recommendations found for '{restaurant_name}'. Please check the name or try a different one.")
        
        # Convert DataFrame to a list of dictionaries for easy rendering in HTML
        top_restaurants_list = top_restaurants.to_dict('records')
        return render_template('result.html', recommended_restaurants=top_restaurants_list)
    else:
        # Redirect to home if accessed via GET
        return redirect(url_for('home'))

if __name__ == '__main__':
    # Run the Flask application
    # debug=True allows for automatic reloading on code changes and provides a debugger
    app.run(debug=True)

