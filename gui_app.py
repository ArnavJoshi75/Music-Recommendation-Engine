import os
import json
import shutil
import threading
from datetime import datetime

import customtkinter as ctk
import pygame
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from tkinter import filedialog, messagebox

# Import Machine Learning inference logic from our existing scripts
from recommendation_engine.recommend import (
    load_vector_database,
    build_knn_index,
    get_query_embedding,
    load_headless_model,
    MODEL_PATH,
    FMA_SMALL_DIR,
    PROJECT_ROOT
)
from recommendation_engine.feature_extractor import extract_features
import tensorflow as tf

# ---------------------------------------------------------------------------
# Global Settings
# ---------------------------------------------------------------------------
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("green")

SAVED_RUNS_FOLDER = os.path.join(PROJECT_ROOT, "saved_runs")
os.makedirs(SAVED_RUNS_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Audio Controller
# ---------------------------------------------------------------------------
class AudioPlayer:
    """Singleton-ish audio player using pygame.mixer for native audio."""
    def __init__(self):
        pygame.mixer.init()
        self.current_file = None

    def play(self, file_path):
        if not file_path or not os.path.isfile(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        if self.current_file == file_path and pygame.mixer.music.get_busy():
            self.stop()
        else:
            # Loading a new track replaces the mixer stream, preventing overlap.
            pygame.mixer.music.load(file_path)
            pygame.mixer.music.play()
            self.current_file = file_path

    def pause(self):
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.pause()

    def resume(self):
        if self.current_file:
            pygame.mixer.music.unpause()

    def stop(self):
        pygame.mixer.music.stop()
        self.current_file = None

# ---------------------------------------------------------------------------
# Native Application Class
# ---------------------------------------------------------------------------
class RecommendationApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Window setup
        self.title("Neural Music Match")
        self.geometry("1100x800")
        self.minsize(900, 700)
        
        # State
        self.audio_player = AudioPlayer()
        self.current_run_id = None
        self.current_query_path = None
        self.current_results = []
        self.current_genre_probs = None
        self.genre_names = ['Electronic', 'Experimental', 'Folk', 'Hip-Hop', 'Instrumental', 'International', 'Pop', 'Rock']
        self.play_buttons = []
        self.spectrogram_figure = None
        self.spectrogram_canvas = None
        
        # Load ML Models asynchronously
        self.embeddings = None
        self.track_ids = None
        self.knn = None
        self.model = None
        self.full_model = None
        threading.Thread(target=self.load_models, daemon=True).start()
        
        # Layout weights
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        
        self.build_sidebar()
        self.build_main_area()
        self.load_history()
        self.poll_audio_state()

    def poll_audio_state(self):
        is_playing = pygame.mixer.music.get_busy()
        current_playing_file = self.audio_player.current_file if is_playing else None
        
        for btn, path in self.play_buttons:
            if btn.winfo_exists():
                if is_playing and path == current_playing_file:
                    btn.configure(text="■ Stop")
                else:
                    btn.configure(text="▶ Listen")
        
        self.after(100, self.poll_audio_state)

    def load_models(self):
        try:
            self.embeddings, self.track_ids = load_vector_database()
            self.knn = build_knn_index(self.embeddings, 10)
            self.model = load_headless_model(MODEL_PATH)
            self.full_model = tf.keras.models.load_model(MODEL_PATH)
            # Update UI from main thread
            self.after(0, lambda: self.upload_btn.configure(text="Upload Query Track (.mp3 / .wav)", state="normal"))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Model Error", f"Failed to load models:\n{e}"))

    def build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(2, weight=1)
        
        self.logo_label = ctk.CTkLabel(self.sidebar, text="Saved History", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        self.history_scroll = ctk.CTkScrollableFrame(self.sidebar, fg_color="transparent")
        self.history_scroll.grid(row=2, column=0, sticky="nsew", padx=10, pady=10)

    def build_main_area(self):
        self.main_area = ctk.CTkFrame(self, fg_color="transparent")
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=30, pady=30)
        self.main_area.grid_rowconfigure(5, weight=1)
        self.main_area.grid_columnconfigure(0, weight=1)
        
        # Row 0: Header
        self.header = ctk.CTkLabel(self.main_area, text="Neural Music Match", font=ctk.CTkFont(size=32, weight="bold"))
        self.header.grid(row=0, column=0, sticky="nw")
        
        # Row 1: Upload Button
        self.upload_btn = ctk.CTkButton(self.main_area, text="Loading ML Models...", 
                                        font=ctk.CTkFont(size=15), height=50, state="disabled", command=self.upload_audio)
        self.upload_btn.grid(row=1, column=0, pady=(20, 0), sticky="ew")
        
        # Row 2: Query Info Frame
        self.query_frame = ctk.CTkFrame(self.main_area)
        self.query_frame.grid(row=2, column=0, pady=(20, 0), sticky="new")
        self.query_frame.grid_columnconfigure(1, weight=1)
        
        self.query_label = ctk.CTkLabel(self.query_frame, text="No track selected", font=ctk.CTkFont(size=14))
        self.query_label.grid(row=0, column=0, padx=15, pady=10, sticky="w")
        
        self.play_query_btn = ctk.CTkButton(self.query_frame, text="▶ Play", width=120, state="disabled",
                                            command=self.play_input)
        self.play_query_btn.grid(row=0, column=1, padx=15, pady=10, sticky="e")
        
        # Row 3: Live Mel-spectrogram
        self.spectrogram_frame = ctk.CTkFrame(self.main_area)
        self.spectrogram_frame.grid(row=3, column=0, pady=(10, 0), sticky="ew")
        self.spectrogram_frame.grid_columnconfigure(0, weight=1)
        self.spectrogram_placeholder = ctk.CTkLabel(
            self.spectrogram_frame,
            text="The Mel-spectrogram will appear after a track is loaded.",
            text_color="gray",
        )
        self.spectrogram_placeholder.grid(row=0, column=0, padx=15, pady=35)

        # Row 4: Genre Stats Frame
        self.stats_frame = ctk.CTkFrame(self.main_area, fg_color="transparent")
        self.stats_frame.grid(row=4, column=0, pady=(10, 0), sticky="ew")
        for i in range(4): self.stats_frame.grid_columnconfigure(i, weight=1)
        
        # Row 5: Results Scroll Area
        self.results_scroll = ctk.CTkScrollableFrame(self.main_area, fg_color="transparent")
        self.results_scroll.grid(row=5, column=0, pady=(20,20), sticky="nsew")
        self.results_scroll.grid_columnconfigure(0, weight=1)
        
        # Row 6: Global media controls and actions
        self.actions_frame = ctk.CTkFrame(self.main_area, fg_color="transparent")
        self.actions_frame.grid(row=6, column=0, sticky="ew")

        self.play_input_btn = ctk.CTkButton(
            self.actions_frame, text="▶ Play Input", width=120,
            state="disabled", command=self.play_input
        )
        self.play_input_btn.pack(side="left", padx=(0, 8))
        self.pause_btn = ctk.CTkButton(
            self.actions_frame, text="Ⅱ Pause", width=100,
            command=self.pause_audio
        )
        self.pause_btn.pack(side="left", padx=(0, 8))
        self.stop_btn = ctk.CTkButton(
            self.actions_frame, text="■ Stop", width=100,
            command=self.stop_audio
        )
        self.stop_btn.pack(side="left", padx=(0, 20))
        
        self.save_btn = ctk.CTkButton(self.actions_frame, text="Save to History", state="disabled", command=self.save_run)
        self.save_btn.pack(side="left", padx=(0, 10))
        
        self.clear_btn = ctk.CTkButton(self.actions_frame, text="Clear", fg_color="transparent", border_width=2, 
                                       text_color=("gray10", "#DCE4EE"), command=self.clear_current)
        self.clear_btn.pack(side="left")

    def _show_playback_error(self, error):
        messagebox.showerror("Playback Error", str(error))

    def play_input(self):
        if not self.current_query_path:
            return
        try:
            self.audio_player.play(self.current_query_path)
        except (FileNotFoundError, pygame.error) as error:
            self._show_playback_error(error)

    def pause_audio(self):
        self.audio_player.pause()

    def stop_audio(self):
        self.audio_player.stop()

    def upload_audio(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.mp3 *.wav")])
        if not file_path:
            return
            
        self.clear_current()
        self.current_query_path = file_path
        self.query_label.configure(text=f"Query: {os.path.basename(file_path)}")
        self.play_query_btn.configure(state="normal")
        self.play_input_btn.configure(state="normal")
        self.play_buttons = [(self.play_query_btn, self.current_query_path)]
        
        self.upload_btn.configure(text="Extracting Audio Features & Predicting Genre...", state="disabled")
        threading.Thread(target=self.run_inference, args=(file_path,), daemon=True).start()

    def run_inference(self, file_path):
        try:
            # 1. Extract features (Spectrogram)
            spectrogram = extract_features(file_path)
            
            # 2. Get genre probabilities from full model
            genre_probs = self.full_model.predict(spectrogram, verbose=0)[0]
            
            # 3. Get embeddings from headless model and search KNN
            query_embedding = self.model.predict(spectrogram, verbose=0)[0]
            distances, indices = self.knn.kneighbors(query_embedding.reshape(1, -1))
            
            distances = distances[0]
            indices = indices[0]
            similarities = 1.0 - distances
            
            results = []
            for dist, sim, idx in zip(distances, similarities, indices):
                if sim > 0.9999: continue
                matched_tid = self.track_ids[idx]
                tid_str = f"{matched_tid:06d}"
                fma_path = os.path.join(FMA_SMALL_DIR, tid_str[:3], tid_str + ".mp3")
                
                results.append({
                    'track_id': matched_tid,
                    'similarity': float(sim),
                    'path': fma_path
                })
                if len(results) >= 5: break
                
            self.after(0, self.display_results, results, False, genre_probs.tolist(), spectrogram)
            
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Inference Error", str(e)))
            self.after(0, lambda: self.upload_btn.configure(text="Upload Query Track (.mp3 / .wav)", state="normal"))

    def display_results(self, results, is_saved=False, genre_probs=None, spectrogram=None):
        self.current_results = results
        self.current_genre_probs = genre_probs
        self.upload_btn.configure(text="Upload Query Track (.mp3 / .wav)", state="normal")
        self.play_buttons = [(self.play_query_btn, self.current_query_path)]
        if self.current_query_path:
            self.play_input_btn.configure(state="normal")
        
        if not is_saved:
            self.save_btn.configure(state="normal", text="Save to History")
        else:
            self.save_btn.configure(state="disabled", text="Saved!")

        self.display_spectrogram(spectrogram)

        # --- Draw Genre Stats ---
        for child in self.stats_frame.winfo_children():
            child.destroy()
            
        if genre_probs:
            stats_lbl = ctk.CTkLabel(self.stats_frame, text="Predicted Genre Probabilities:", font=ctk.CTkFont(weight="bold"))
            stats_lbl.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))
            
            for i, (genre, prob) in enumerate(zip(self.genre_names, genre_probs)):
                row = 1 + (i // 4) * 2
                col = i % 4
                
                lbl = ctk.CTkLabel(self.stats_frame, text=f"{genre}: {prob*100:.1f}%", font=ctk.CTkFont(size=11))
                lbl.grid(row=row, column=col, sticky="w", padx=5)
                
                prog = ctk.CTkProgressBar(self.stats_frame, height=8)
                prog.grid(row=row+1, column=col, sticky="ew", padx=5, pady=(0, 10))
                prog.set(prob)
                
                # Highlight the highest probability with a different color
                if prob == max(genre_probs):
                    prog.configure(progress_color="#3b82f6") # Blue accent

        # --- Draw Recommendations ---
        for child in self.results_scroll.winfo_children():
            child.destroy()
            
        for i, rec in enumerate(results):
            frame = ctk.CTkFrame(self.results_scroll)
            frame.grid(row=i, column=0, pady=10, sticky="ew")
            frame.grid_columnconfigure(1, weight=1)
            
            sim_pct = rec['similarity'] * 100
            
            lbl = ctk.CTkLabel(frame, text=f"#{i+1} — FMA Track {rec['track_id']} ({sim_pct:.1f}% Match)", 
                               font=ctk.CTkFont(size=14, weight="bold"))
            lbl.grid(row=0, column=0, padx=20, pady=(15, 5), sticky="w")
            
            play_btn = ctk.CTkButton(
                frame, text="▶ Listen", width=100,
                command=lambda p=rec['path']: self.play_result(p)
            )
            play_btn.grid(row=0, column=2, padx=20, pady=15, rowspan=2)
            self.play_buttons.append((play_btn, rec['path']))
            
            prog = ctk.CTkProgressBar(frame)
            prog.grid(row=1, column=0, columnspan=2, padx=20, pady=(0, 20), sticky="ew")
            prog.set(rec['similarity'])

    def play_result(self, file_path):
        try:
            self.audio_player.play(file_path)
        except (FileNotFoundError, pygame.error) as error:
            self._show_playback_error(error)

    def display_spectrogram(self, spectrogram):
        if spectrogram is None:
            return

        if self.spectrogram_canvas is not None:
            self.spectrogram_canvas.get_tk_widget().destroy()
        if self.spectrogram_figure is not None:
            self.spectrogram_figure.clear()

        self.spectrogram_figure = Figure(figsize=(8, 2.2), dpi=100, facecolor="#212121")
        axis = self.spectrogram_figure.add_subplot(111)
        axis.imshow(spectrogram[0, :, :, 0].T, aspect="auto", origin="lower", cmap="magma")
        axis.set_title("Live Mel-spectrogram", color="white")
        axis.set_xlabel("Time", color="white")
        axis.set_ylabel("Mel frequency", color="white")
        axis.tick_params(colors="white")
        for spine in axis.spines.values():
            spine.set_color("#666666")
        self.spectrogram_figure.tight_layout()

        if self.spectrogram_placeholder.winfo_exists():
            self.spectrogram_placeholder.destroy()
        self.spectrogram_canvas = FigureCanvasTkAgg(
            self.spectrogram_figure, master=self.spectrogram_frame
        )
        self.spectrogram_canvas.draw()
        self.spectrogram_canvas.get_tk_widget().grid(row=0, column=0, sticky="ew")

    def save_run(self):
        if not self.current_query_path or not self.current_results: return
        
        dialog = ctk.CTkInputDialog(text="Enter a name for this run:", title="Save History")
        name = dialog.get_input()
        if not name: return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c if c.isalnum() else "_" for c in name).strip("_")
        if not safe_name: safe_name = "run"
        
        folder_name = f"{timestamp}_{safe_name}"
        dest_folder = os.path.join(SAVED_RUNS_FOLDER, folder_name)
        os.makedirs(dest_folder, exist_ok=True)
        
        new_audio_path = os.path.join(dest_folder, os.path.basename(self.current_query_path))
        shutil.copy2(self.current_query_path, new_audio_path)
        
        run_data = {
            'saved_name': name,
            'query_path': new_audio_path,
            'recommendations': self.current_results,
            'genre_probs': self.current_genre_probs,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(os.path.join(dest_folder, 'results.json'), 'w') as f:
            json.dump(run_data, f)
            
        self.save_btn.configure(state="disabled", text="Saved!")
        self.current_query_path = new_audio_path
        self.load_history()

    def load_history(self):
        for child in self.history_scroll.winfo_children():
            child.destroy()
            
        if not os.path.exists(SAVED_RUNS_FOLDER): return
        
        for folder in sorted(os.listdir(SAVED_RUNS_FOLDER), reverse=True):
            json_path = os.path.join(SAVED_RUNS_FOLDER, folder, 'results.json')
            if os.path.exists(json_path):
                with open(json_path, 'r') as f:
                    data = json.load(f)
                
                item = ctk.CTkFrame(self.history_scroll, fg_color=("gray75", "gray15"))
                item.pack(fill="x", pady=5)
                
                lbl = ctk.CTkLabel(item, text=data['saved_name'], font=ctk.CTkFont(weight="bold"))
                lbl.pack(anchor="w", padx=10, pady=(10, 0))
                
                item.bind("<Button-1>", lambda e, d=data: self.load_saved_run(d))
                lbl.bind("<Button-1>", lambda e, d=data: self.load_saved_run(d))
                
                del_btn = ctk.CTkButton(item, text="Delete", fg_color="#ef4444", hover_color="#b91c1c", 
                                        width=50, height=24, font=ctk.CTkFont(size=11, weight="bold"),
                                        command=lambda f=folder: self.delete_history(f))
                del_btn.pack(anchor="e", padx=10, pady=10)

    def load_saved_run(self, data):
        self.clear_current()
        self.current_query_path = data['query_path']
        self.query_label.configure(text=f"Query: {os.path.basename(self.current_query_path)}")
        self.play_query_btn.configure(state="normal")
        self.play_input_btn.configure(state="normal")
        self.display_results(data['recommendations'], is_saved=True, genre_probs=data.get('genre_probs'))

    def delete_history(self, folder):
        if messagebox.askyesno("Delete", "Are you sure you want to completely delete this saved run?"):
            shutil.rmtree(os.path.join(SAVED_RUNS_FOLDER, folder))
            self.load_history()
            self.clear_current()

    def clear_current(self):
        self.audio_player.stop()
        self.current_query_path = None
        self.current_results = []
        self.current_genre_probs = None
        self.play_buttons = []
        self.query_label.configure(text="No track selected")
        self.play_query_btn.configure(state="disabled")
        self.play_input_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled", text="Save to History")

        if self.spectrogram_canvas is not None:
            self.spectrogram_canvas.get_tk_widget().destroy()
            self.spectrogram_canvas = None
        if self.spectrogram_figure is not None:
            self.spectrogram_figure.clear()
            self.spectrogram_figure = None
        if not self.spectrogram_placeholder.winfo_exists():
            self.spectrogram_placeholder = ctk.CTkLabel(
                self.spectrogram_frame,
                text="The Mel-spectrogram will appear after a track is loaded.",
                text_color="gray",
            )
            self.spectrogram_placeholder.grid(row=0, column=0, padx=15, pady=35)
        
        for child in self.stats_frame.winfo_children():
            child.destroy()
        for child in self.results_scroll.winfo_children():
            child.destroy()

if __name__ == "__main__":
    app = RecommendationApp()
    app.mainloop()
