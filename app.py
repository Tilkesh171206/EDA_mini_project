import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np # Added numpy for numerical operations
from collections import Counter

# Set Streamlit page configuration
st.set_page_config(
    page_title="Netflix Content Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Utility Function for Counting Split Values ---
def get_top_entities(df, column_name, top_n=10):
    """Splits, cleans, and counts entities (like director, cast, country, genre)."""
    # Use only non-null values
    df_temp = df.dropna(subset=[column_name])
    
    # Split, stack, and strip whitespace
    all_entities = df_temp[column_name].str.split(', ', expand=True).stack().str.strip()
    
    # Filter out 'Not Listed' or 'Unknown' placeholder values
    if column_name in ['director', 'cast']:
        counts = all_entities[all_entities != 'Not Listed'].value_counts().head(top_n)
    elif column_name == 'country':
        counts = all_entities[all_entities != 'Unknown'].value_counts().head(top_n)
    else:
        counts = all_entities.value_counts().head(top_n)
        
    return counts.reset_index(name='Count')

# --- Data Loading and Cleaning Function ---
@st.cache_data
def load_data(file_path):
    """Loads and preprocesses the Netflix titles data."""
    try:
        df = pd.read_csv(file_path)

        # 1. Initial Data Cleaning 
        df.dropna(subset=['rating', 'duration', 'date_added'], inplace=True)
        df['country'].fillna('Unknown', inplace=True)
        df['director'].fillna('Not Listed', inplace=True)
        df['cast'].fillna('Not Listed', inplace=True)

        # 2. Data Type Conversion and Feature Engineering
        df['date_added'] = df['date_added'].str.strip()
        df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce', format='mixed') 
        df.dropna(subset=['date_added'], inplace=True)
        df['year_added'] = df['date_added'].dt.year.astype(int)

        # FIX: Handling Duration based on Type
        movie_df = df[df['type'] == 'Movie'].copy()
        tv_df = df[df['type'] == 'TV Show'].copy()

        # Process Movies (e.g., '90 min')
        if not movie_df.empty:
            movie_df[['duration_value', 'duration_unit']] = movie_df['duration'].str.split(' ', expand=True)
            movie_df['duration_value'] = pd.to_numeric(movie_df['duration_value'], errors='coerce').fillna(0).astype(int)

        # Process TV Shows (e.g., '2 Seasons')
        if not tv_df.empty:
            tv_df[['duration_value', 'duration_unit']] = tv_df['duration'].str.split(' ', expand=True)
            tv_df['duration_value'] = pd.to_numeric(tv_df['duration_value'], errors='coerce').fillna(0).astype(int)
        
        df = pd.concat([movie_df, tv_df], ignore_index=True)
        df.dropna(subset=['duration_value'], inplace=True)
        df['duration_value'] = df['duration_value'].astype(int)
        
        return df

    except FileNotFoundError:
        st.error("Fatal Error: netflix_titles.csv not found. Please ensure the file is in the same directory as the app.py.")
        st.stop()
        return pd.DataFrame()

# Load the data
df = load_data( 'netflix_titles.csv')

# --- Header ---
st.title("🎬 Enhanced Netflix Content Exploratory Data Analysis")
st.markdown("An interactive dashboard to explore the Netflix Movie and TV Show library with advanced visualizations.")

# --- Sidebar Filters ---
st.sidebar.header("Filter Content")

# Type filter
content_type = st.sidebar.selectbox(
    "Select Content Type:",
    options=['All', 'Movie', 'TV Show'],
    index=0
)

# Rating Filter
all_ratings = ['All'] + sorted(df['rating'].unique().tolist())
selected_rating = st.sidebar.multiselect(
    "Select Rating(s):",
    options=all_ratings[1:], # Exclude 'All' from the options list
    default=all_ratings[1:] # Select all by default
)

# Apply filters
filtered_df = df.copy()
if content_type != 'All':
    filtered_df = filtered_df[filtered_df['type'] == content_type]

if selected_rating:
    filtered_df = filtered_df[filtered_df['rating'].isin(selected_rating)]

st.sidebar.markdown(f"Total Filtered Titles: *{len(filtered_df):,}*")

# Stop app if no data remains after filtering
if filtered_df.empty:
    st.warning("No titles match the selected filters.")
    st.stop()


# ====================================================================
# --- 1. Overview and Key Metrics ---
# ====================================================================
with st.container():
    st.subheader("Data Overview & Key Metrics")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Titles in Dataset", f"{len(df):,}")
    col2.metric("Titles in Filter", f"{len(filtered_df):,}")
    col3.metric("Max Release Year", f"{df['release_year'].max()}")
    col4.metric("Avg Movie Runtime (min)", f"{filtered_df[filtered_df['type'] == 'Movie']['duration_value'].mean():.1f}" if not filtered_df[filtered_df['type'] == 'Movie'].empty else "N/A")

st.markdown("---")


# ====================================================================
# --- 2. Distribution and Temporal Analysis ---
# ====================================================================
with st.container():
    col_dist, col_time = st.columns(2)

    # 2a. Content Type Distribution (Pie Chart)
    with col_dist:
        st.subheader("Content Type Distribution")
        type_counts = filtered_df['type'].value_counts().reset_index()
        type_counts.columns = ['Type', 'Count']

        fig_type = px.pie(
            type_counts,
            names='Type',
            values='Count',
            title='Movie vs. TV Show Distribution',
            color_discrete_sequence=['#E50914', '#221F1F'] # Netflix colors
        )
        fig_type.update_traces(textinfo='percent+label', marker=dict(line=dict(color='#000000', width=1)))
        st.plotly_chart(fig_type, use_container_width=True)

    # 2b. Temporal Analysis - Titles Added Over Time (Line Chart)
    with col_time:
        st.subheader("Content Added to Netflix Over Time")
        annual_additions = filtered_df.groupby('year_added').size().reset_index(name='Count')

        fig_time = px.line(
            annual_additions,
            x='year_added',
            y='Count',
            markers=True,
            title=f'Number of {content_type if content_type != "All" else "Titles"} Added by Year',
            color_discrete_sequence=['#b20710']
        )
        if not annual_additions.empty:
            fig_time.update_xaxes(title='Year Added', tick0=annual_additions['year_added'].min(), dtick=1)
        else:
            fig_time.update_xaxes(title='Year Added')
            
        fig_time.update_yaxes(title='Number of Titles')
        st.plotly_chart(fig_time, use_container_width=True)

st.markdown("---")


# ====================================================================
# --- 3. Heatmap and Rating Distribution ---
# ====================================================================
st.subheader("Advanced Distribution Analysis")
col_heat, col_rating = st.columns(2)

# 3a. Release Year vs. Added Year Heatmap (NEW VISUAL)
with col_heat:
    st.subheader("Release Year vs. Year Added (Content Vintage)")
    
    # Aggregate data for the heatmap
    heatmap_data = filtered_df.groupby(['release_year', 'year_added']).size().reset_index(name='Count')
    
    # Filter out extreme years for better visualization (e.g., pre-1940 releases)
    min_year = max(1940, heatmap_data['release_year'].min())
    heatmap_data = heatmap_data[heatmap_data['release_year'] >= min_year]

    if not heatmap_data.empty:
        fig_heat = px.density_heatmap(
            heatmap_data,
            x='year_added',
            y='release_year',
            z='Count',
            title='Count of Titles by Release Year and Year Added',
            color_continuous_scale='Reds' # Using a sequential color scale
        )
        fig_heat.update_xaxes(title="Year Added to Netflix", tickmode='linear')
        fig_heat.update_yaxes(title="Original Release Year", tickmode='linear')
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("No data available for the Heatmap based on current filters.")

# 3b. Rating Distribution
with col_rating:
    st.subheader("Distribution of TV Ratings")

    rating_counts = filtered_df['rating'].value_counts().reset_index()
    rating_counts.columns = ['Rating', 'Count']

    fig_rating = px.bar(
        rating_counts,
        x='Rating',
        y='Count',
        title='Rating Distribution by Title Count',
        color='Rating',
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    st.plotly_chart(fig_rating, use_container_width=True)

st.markdown("---")


# ====================================================================
# --- 4. Content Production Analysis (Country & Genre) ---
# ====================================================================
col_country, col_genre = st.columns(2)

# 4a. Top 10 Content Producing Countries
with col_country:
    st.subheader("Top 10 Content Producing Countries")
    
    country_counts = get_top_entities(filtered_df, 'country', 10)

    fig_country = px.bar(
        country_counts,
        y='index',
        x='Count',
        orientation='h',
        title='Top Countries (Excluding Unknown)',
        color_discrete_sequence=['#55A8AD']
    )
    fig_country.update_layout(yaxis={'categoryorder': 'total ascending'}, yaxis_title="Country")
    st.plotly_chart(fig_country, use_container_width=True)

# 4b. Top 10 Genres/Categories
with col_genre:
    st.subheader("Top 10 Genres/Categories")

    genre_counts = get_top_entities(filtered_df, 'listed_in', 10)

    fig_genre = px.bar(
        genre_counts,
        y='index',
        x='Count',
        orientation='h',
        title='Top Categories by Title Count',
        color_discrete_sequence=['#b20710']
    )
    fig_genre.update_layout(yaxis={'categoryorder': 'total ascending'}, yaxis_title="Genre")
    st.plotly_chart(fig_genre, use_container_width=True)

st.markdown("---")


# ====================================================================
# --- 5. Director, Cast, and Duration Analysis (NEW SECTIONS) ---
# ====================================================================
st.subheader("Deep Dive: People and Duration")
col_people, col_duration = st.columns(2)

# 5a. Top Directors (NEW VISUAL)
with col_people:
    st.subheader("Top 10 Directors")
    director_counts = get_top_entities(filtered_df, 'director', 10)
    
    fig_director = px.bar(
        director_counts,
        y='index',
        x='Count',
        orientation='h',
        title='Most Prolific Directors',
        color_discrete_sequence=['#221F1F']
    )
    fig_director.update_layout(yaxis={'categoryorder': 'total ascending'}, yaxis_title="Director")
    st.plotly_chart(fig_director, use_container_width=True)

# 5b. Duration/Seasons Distribution (NEW VISUAL)
with col_duration:
    if content_type == 'Movie' or content_type == 'All':
        st.subheader("Movie Runtime Distribution (Minutes)")
        movie_duration_df = filtered_df[filtered_df['type'] == 'Movie']
        
        if not movie_duration_df.empty:
            fig_hist = px.histogram(
                movie_duration_df,
                x='duration_value',
                nbins=50,
                title='Movie Runtime (Minutes)',
                color_discrete_sequence=['#E50914']
            )
            fig_hist.update_xaxes(title="Runtime in Minutes")
            fig_hist.update_yaxes(title="Number of Movies")
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No movie data to display duration distribution.")
    
    if content_type == 'TV Show' or content_type == 'All':
        st.subheader("TV Show Season Count")
        tv_season_df = filtered_df[filtered_df['type'] == 'TV Show']
        
        if not tv_season_df.empty:
            season_counts = tv_season_df['duration_value'].value_counts().sort_index().reset_index()
            season_counts.columns = ['Seasons', 'Count']
            
            fig_seasons = px.bar(
                season_counts,
                x='Seasons',
                y='Count',
                title='Distribution of TV Show Seasons',
                color_discrete_sequence=['#221F1F']
            )
            fig_seasons.update_xaxes(title="Number of Seasons", tickmode='linear', dtick=1)
            fig_seasons.update_yaxes(title="Number of TV Shows")
            st.plotly_chart(fig_seasons, use_container_width=True)
        else:
            st.info("No TV show data to display season distribution.")


# ====================================================================
# --- 6. Raw Data Viewer ---
# ====================================================================
st.markdown("---")
st.subheader("Raw Data and Data Dictionary")

# Create an expander (collapsible section) for the Data Dictionary
with st.expander("View Data Dictionary"):
    st.markdown("""
        The dataset contains information on movies and TV shows available on Netflix.
        
        | Column | Description |
        | :--- | :--- |
        | *show_id* | Unique ID for every show/movie. |
        | *type* | Movie or TV Show. |
        | *title* | Title of the movie or show. |
        | *director* | Director of the content. |
        | *cast* | Main actors/actresses. |
        | *country* | Country(s) where the content was produced. |
        | *date_added* | Date the content was added to Netflix. |
        | *release_year* | Original release year of the content. |
        | *rating* | TV rating (e.g., TV-MA, PG-13). |
        | *duration* | Length of content (e.g., 90 min, 2 Seasons). |
        | *listed_in* | Genres/Categories. |
        | *description* | Synopsis of the content. |
    """)

# Checkbox to toggle the display of the filtered raw data
if st.checkbox('Show Filtered Raw Data'):
    st.markdown(f"*First 10,000 Rows of Filtered Data ({len(filtered_df)} total):*")
    st.dataframe(filtered_df.head(10000))

# --- Footer ---
st.caption("Dashboard created using Streamlit and Plotly.")