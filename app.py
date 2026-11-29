"""Streamlit dashboard for the content-based music recommendation engine."""

import os
import tempfile
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

from recommendation_engine.feature_extractor import (
    extract_features,
    load_headless_model,
)
from recommendation_engine.recommend import (
    MODEL_PATH,
    build_knn_index,
    get_fma_track_path,
    load_vector_database,
)


PROJECT_ROOT = Path(__file__).resolve().parent
GENRES = [
    "Electronic",
    "Experimental",
    "Folk",
    "Hip-Hop",
    "Instrumental",
    "International",
    "Pop",
    "Rock",
]

st.set_page_config(
    page_title="SonicMatch | Audio Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1020; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; }
    .hero { padding: 1.5rem 0 1rem; }
    .eyebrow { color: #38bdf8; font-size: .78rem; font-weight: 700;
               letter-spacing: .14em; text-transform: uppercase; }
    .hero h1 { margin: .25rem 0; font-size: 3rem; }
    .hero p { color: #9ca3af; max-width: 760px; font-size: 1.05rem; }
    .metric-card { background: #151d31; border: 1px solid #26324d;
                   border-radius: 12px; padding: 1rem; margin-bottom: .8rem; }
    .rec-card { background: #111827; border: 1px solid #26324d;
                border-radius: 12px; padding: 1rem 1.2rem; margin: .6rem 0; }
    .rec-title { color: #f9fafb; font-size: 1.05rem; font-weight: 700; }
    .muted { color: #9ca3af; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the audio intelligence models...")
def load_backend():
    embeddings, track_ids = load_vector_database()
    knn = build_knn_index(embeddings, 11)
    classifier = tf.keras.models.load_model(MODEL_PATH)
    embedding_model = load_headless_model(MODEL_PATH)
    return knn, classifier, embedding_model, track_ids


def predict_genre(filepath: str):
    _, classifier, _, _ = load_backend()
    probabilities = classifier.predict(extract_features(filepath), verbose=0)[0]
    index = int(np.argmax(probabilities))
    return GENRES[index], float(probabilities[index]), probabilities


def get_recommendations(filepath: str, top_k: int = 5):
    knn, _, embedding_model, track_ids = load_backend()
    features = extract_features(filepath)
    query_embedding = embedding_model.predict(features, verbose=0)[0]

    distances, indices = knn.kneighbors(query_embedding.reshape(1, -1))
    recommendations = []
    for distance, index in zip(distances[0], indices[0]):
        track_id = int(track_ids[index])
        if distance < 0.0001:
            continue
        recommendations.append(
            {
                "track": str(track_id),
                "distance": float(distance),
                "path": get_fma_track_path(track_id),
            }
        )
        if len(recommendations) == top_k:
            break
    return recommendations


def render_spectrogram(filepath: str):
    y, sample_rate = librosa.load(filepath, sr=22050, duration=30)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sample_rate, n_fft=2048, hop_length=512, n_mels=128
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    figure, axis = plt.subplots(figsize=(11, 3.4))
    figure.patch.set_facecolor("#111827")
    image = librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        hop_length=512,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=axis,
    )
    axis.set_facecolor("#111827")
    axis.set_title("Mel-spectrogram | sonic fingerprint", color="white")
    axis.tick_params(colors="#d1d5db")
    axis.set_xlabel("Time (s)", color="#d1d5db")
    axis.set_ylabel("Frequency (Hz)", color="#d1d5db")
    figure.colorbar(image, ax=axis, format="%+2.0f dB")
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def main():
    with st.sidebar:
        st.markdown("## 🎧 SonicMatch")
        st.caption("Audio intelligence for sync, games, and editorial workflows.")
        st.divider()
        top_k = st.slider("Recommendations", min_value=1, max_value=10, value=5)
        st.info(
            "Find sonic neighbors from raw audio textures, not popularity, tags, "
            "or play-counts."
        )

    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Content-based audio intelligence</div>
          <h1>Find the sound, not the song.</h1>
          <p>Drop in a reference track and surface independent music with a
          mathematically similar sonic fingerprint.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    upload = st.file_uploader(
        "Upload a reference track",
        type=["wav", "mp3", "ogg"],
        help="Supported formats: WAV, MP3, and OGG.",
    )
    if upload is None:
        st.markdown("### Start with a reference track")
        st.caption("Your audio is analyzed locally by the recommendation engine.")
        return

    suffix = Path(upload.name).suffix.lower() or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
        temporary_file.write(upload.getvalue())
        query_path = temporary_file.name

    try:
        with st.spinner("Extracting sonic features and searching the embedding space..."):
            genre, confidence, probabilities = predict_genre(query_path)
            recommendations = get_recommendations(query_path, top_k=top_k)

        st.audio(upload.getvalue(), format=upload.type)
        left, right = st.columns([1.35, 1], gap="large")
        with left:
            st.subheader("Seed track analysis")
            render_spectrogram(query_path)
        with right:
            st.subheader("Model readout")
            st.markdown(
                f'<div class="metric-card"><div class="muted">Predicted genre</div>'
                f'<strong style="font-size:1.5rem">{genre}</strong><br>'
                f'<span class="muted">{confidence:.1%} confidence</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(confidence, text=f"{genre} confidence")
            st.caption("Top genre probabilities")
            for index in np.argsort(probabilities)[::-1][:3]:
                st.write(f"{GENRES[index]} — {probabilities[index]:.1%}")

        st.divider()
        st.subheader(f"Nearest sonic neighbors ({len(recommendations)})")
        if not recommendations:
            st.warning("No playable neighbors were found in the vector database.")
            return

        for rank, recommendation in enumerate(recommendations, start=1):
            track_path = recommendation["path"]
            exists = os.path.isfile(track_path)
            st.markdown(
                f'<div class="rec-card"><div class="rec-title">'
                f'#{rank}  FMA Track {recommendation["track"]}</div>'
                f'<div class="muted">Embedding distance (cosine): '
                f'{recommendation["distance"]:.4f} · Seed genre: {genre} '
                f'({confidence:.1%})</div></div>',
                unsafe_allow_html=True,
            )
            if exists:
                with st.container():
                    st.audio(track_path, format="audio/mpeg")
            else:
                st.caption(f"Audio file unavailable: {track_path}")
    except Exception as error:
        st.error(f"Recommendation failed: {error}")
    finally:
        try:
            os.unlink(query_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
