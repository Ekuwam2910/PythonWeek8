import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

# Load the data
@st.cache_data
def load_data():
    df = pd.read_csv(
        "metadata.csv",
        usecols=["title", "abstract", "publish_time", "journal"],
        dtype={"title": str, "abstract": str, "publish_time": str, "journal": str},
        low_memory=False
    )
    # Drop rows where title or publish_time is missing
    df = df.dropna(subset=["title", "publish_time"])
    return df

df = load_data()

# Convert publish_time to year safely
df["year"] = pd.to_datetime(df["publish_time"], errors="coerce").dt.year
df = df.dropna(subset=["year"])

# Sidebar filters
st.sidebar.header("Filters")
year_range = st.sidebar.slider("Select Year Range", int(df["year"].min()), int(df["year"].max()), (2020, 2021))

filtered_df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]

st.subheader("Sample Data")
st.write(filtered_df.head())

# Publications over time
st.subheader("Publications by Year")
year_counts = filtered_df["year"].value_counts().sort_index()
st.bar_chart(year_counts)

# Top journals
st.subheader("Top Journals Publishing COVID-19 Research")
top_journals = filtered_df["journal"].dropna().value_counts().head(10)
st.bar_chart(top_journals)

# Word cloud of abstracts
st.subheader("Word Cloud of Paper Abstracts")
text = " ".join(filtered_df["abstract"].dropna().astype(str))
if text.strip():
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots()
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)
else:
    st.write("No abstracts available to generate a word cloud.")
