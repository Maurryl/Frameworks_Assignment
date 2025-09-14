import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from collections import Counter
import os

# Set a style for matplotlib plots
plt.style.use('fivethirtyeight')

# The full dataset is very large. We'll use the metadata.csv file.
# Make sure to download this file and place it in the same directory as this script.
DATA_FILE = 'metadata.csv'

# --- Part 1: Data Loading and Basic Exploration ---

@st.cache_data
def load_data(file_path):
    """
    Loads the metadata.csv file into a pandas DataFrame.
    """
    if not os.path.exists(file_path):
        st.error(f"Error: The file '{file_path}' was not found.")
        st.write("Please download the metadata.csv file from the Kaggle link and place it in the same folder.")
        return None
    try:
        df = pd.read_csv(file_path, low_memory=False)
        return df
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        return None

def explore_data(df):
    """
    Performs basic data exploration and displays it in Streamlit.
    """
    st.header("Part 1: Data Loading & Basic Exploration")
    st.subheader("Data Dimensions")
    st.write(f"Number of rows: **{df.shape[0]}**")
    st.write(f"Number of columns: **{df.shape[1]}**")

    st.subheader("First 5 Rows of the DataFrame")
    st.write(df.head())

    st.subheader("Data Types and Missing Values")
    buffer = pd.DataFrame(df.isnull().sum(), columns=['Missing Values'])
    buffer['Data Type'] = df.dtypes
    st.write(buffer)

    st.subheader("Basic Statistics for Numerical Columns")
    st.write(df.describe())

# --- Part 2: Data Cleaning and Preparation ---

@st.cache_data
def clean_data(df):
    """
    Handles missing values and prepares data for analysis.
    """
    # Create a copy to avoid SettingWithCopyWarning
    cleaned_df = df.copy()

    # Handling missing values in key columns
    cleaned_df['abstract'].fillna('', inplace=True)
    cleaned_df['publish_time'].fillna('1900-01-01', inplace=True)
    cleaned_df['journal'].fillna('Unknown Journal', inplace=True)
    cleaned_df.dropna(subset=['title'], inplace=True)

    # Convert publish_time to datetime and extract year
    cleaned_df['publish_time'] = pd.to_datetime(cleaned_df['publish_time'], errors='coerce')
    cleaned_df['year'] = cleaned_df['publish_time'].dt.year

    # Filter out invalid years
    cleaned_df = cleaned_df[cleaned_df['year'].notna()]
    cleaned_df['year'] = cleaned_df['year'].astype(int)

    # Create new columns for analysis
    cleaned_df['abstract_word_count'] = cleaned_df['abstract'].apply(lambda x: len(str(x).split()))

    return cleaned_df

# --- Part 3: Data Analysis and Visualization ---

def analyze_and_visualize(df):
    """
    Performs analysis and generates visualizations.
    """
    st.header("Part 3: Data Analysis & Visualization")

    # Analysis 1: Publications by Year
    st.subheader("Publications Over Time")
    year_counts = df['year'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(x=year_counts.index, y=year_counts.values, marker='o', ax=ax)
    ax.set_title("Number of Publications by Year")
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Number of Papers")
    st.pyplot(fig)
    st.write("This line plot shows how the number of research papers has changed over time. We can observe a significant increase in publications around the peak of the pandemic.")

    # Analysis 2: Top Journals
    st.subheader("Top 10 Publishing Journals")
    top_journals = df['journal'].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax)
    ax.set_title("Top 10 Journals by Publication Count")
    ax.set_xlabel("Number of Papers")
    ax.set_ylabel("Journal")
    st.pyplot(fig)
    st.write("This bar chart highlights the journals that have contributed the most to the CORD-19 research corpus.")

    # Analysis 3: Word Cloud of Titles
    st.subheader("Most Frequent Words in Paper Titles")
    all_titles = ' '.join(df['title'].tolist()).lower()
    # Simple tokenization and filtering
    words = re.findall(r'\b\w+\b', all_titles)
    stopwords = set(['the', 'and', 'a', 'of', 'in', 'with', 'for', 'on', 'is', 'an', 'to', 'from', 'as', 'by', 'at', 'or'])
    filtered_words = [word for word in words if word not in stopwords and len(word) > 2]
    
    word_freq = Counter(filtered_words)
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(word_freq)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis("off")
    ax.set_title("Word Cloud of Paper Titles")
    st.pyplot(fig)
    st.write("The word cloud visually represents the most common terms found in the titles of the research papers, providing a quick summary of the key themes.")

    # Analysis 4: Distribution of paper counts by source
    st.subheader("Distribution of Papers by Source")
    source_counts = df['source_x'].value_counts()
    fig, ax = plt.subplots(figsize=(10, 8))
    source_counts.plot.pie(autopct='%1.1f%%', startangle=90, ax=ax)
    ax.set_title("Distribution of Papers by Source")
    ax.set_ylabel('') # Hide the y-label for pie chart clarity
    st.pyplot(fig)
    st.write("This pie chart shows the breakdown of publications by their source, such as different research challenges or databases.")

# --- Part 4: Streamlit Application ---

def main():
    """
    Main function to build the Streamlit app.
    """
    st.title("CORD-19 Data Explorer")
    st.write("A simple, interactive exploration of the COVID-19 research paper metadata.")

    st.sidebar.header("Navigation")
    page = st.sidebar.selectbox("Choose a section:", ["Data", "Analysis & Visualizations"])

    df = load_data(DATA_FILE)

    if df is not None:
        if page == "Data":
            explore_data(df)

        elif page == "Analysis & Visualizations":
            cleaned_df = clean_data(df)
            st.header("Part 2: Data Cleaning & Preparation")
            st.subheader("Sample of Cleaned Data")
            st.write(cleaned_df.head())
            st.write("The data has been cleaned to handle missing values and prepare date fields for analysis.")
            
            analyze_and_visualize(cleaned_df)
            
            st.subheader("Interactive Data Sample")
            st.write("Use the slider below to filter the data by year.")
            
            min_year = int(cleaned_df['year'].min())
            max_year = int(cleaned_df['year'].max())
            year_selection = st.slider(
                "Select publication year",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year)
            )
            
            filtered_df = cleaned_df[
                (cleaned_df['year'] >= year_selection[0]) &
                (cleaned_df['year'] <= year_selection[1])
            ]
            
            st.write(f"Displaying {len(filtered_df)} papers from the selected range.")
            st.dataframe(filtered_df[['title', 'journal', 'publish_time', 'year', 'abstract']].head(50))


if __name__ == "__main__":
    main()
