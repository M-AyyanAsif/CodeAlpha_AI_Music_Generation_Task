import streamlit as st
import os
import torch
import numpy as np
import base64
import tempfile
import random
from music21 import converter, instrument, note, chord, stream
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim

# ==========================================
# 🧠 AI & MIDI CORE FUNCTIONS
# ==========================================
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=256, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.l1 = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.d1 = nn.Dropout(drop)
        self.l2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.d2 = nn.Dropout(drop)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU(), nn.Linear(128, vocab_size))
        
    def forward(self, x):
        x = self.emb(x)
        h, _ = self.l1(x); h = self.d1(h)
        h, _ = self.l2(h); h = self.d2(h)
        return self.fc(h[:, -1, :])

def load_midi_from_uploads(uploaded_files):
    notes = []
    for f in uploaded_files:
        temp_path = os.path.join(tempfile.gettempdir(), f.name)
        with open(temp_path, "wb") as tf:
            tf.write(f.read())
        try:
            score = converter.parse(temp_path)
            for elem in score.recurse():
                if isinstance(elem, note.Note):
                    notes.append(str(elem.pitch))
                elif isinstance(elem, chord.Chord):
                    notes.append('.'.join(str(p) for p in elem.pitches))
        except Exception as e:
            st.warning(f"⚠️ Failed to parse {f.name}: {e}")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    return notes

def preprocess_notes(notes, seq_len=30):
    if len(notes) < seq_len + 5:
        return None, None, None, None, 0
    vocab = sorted(set(notes))
    n2i = {n: i for i, n in enumerate(vocab)}
    i2n = {i: n for i, n in enumerate(vocab)}
    X, y = [], []
    for i in range(len(notes) - seq_len):
        X.append([n2i[n] for n in notes[i:i + seq_len]])
        y.append(n2i[notes[i + seq_len]])
    return (torch.tensor(X, dtype=torch.long), 
            torch.tensor(y, dtype=torch.long), 
            i2n, n2i, len(vocab))

def train_model(model, X, y, epochs, batch_size, progress_bar):
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
    crit, opt = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=0.001)
    for ep in range(epochs):
        model.train(); loss_sum = 0
        for xb, yb in loader:
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            loss_sum += loss.item()
        progress_bar.progress((ep + 1) / epochs, text=f"Epoch {ep+1}/{epochs} | Loss: {loss_sum/len(loader):.4f}")
    return model

def generate_music(model, X, i2n, n_notes, temp):
    model.eval()
    start = random.randint(0, len(X) - 1)
    seq = X[start].clone()
    out = []
    with torch.no_grad():
        for _ in range(n_notes):
            logits = model(seq.unsqueeze(0))
            probs = torch.softmax(logits / temp, dim=-1).squeeze().numpy()
            probs = np.maximum(probs, 0); probs /= probs.sum()
            idx = np.random.choice(len(probs), p=probs)
            out.append(i2n[idx])
            seq = torch.cat([seq[1:], torch.tensor([idx], dtype=torch.long)])
    return out

def create_midi_stream(generated):
    s = stream.Stream()
    s.append(instrument.Piano())
    offset = 0
    for item in generated:
        try:
            elem = chord.Chord([note.Note(p) for p in item.split('.')]) if '.' in item else note.Note(item)
            elem.quarterLength = 0.5
            elem.offset = offset
            s.append(elem)
            offset += 0.5
        except:
            continue
    return s

def midi_to_base64(midi_stream):
    temp_path = os.path.join(tempfile.gettempdir(), "ai_gen_temp.mid")
    midi_stream.write('midi', fp=temp_path)
    with open(temp_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    os.remove(temp_path)
    return b64

# ==========================================
# 🌐 STREAMLIT UI
# ==========================================
st.set_page_config(page_title="AI Music Generator", page_icon="🎹", layout="wide")
st.title("🎹 AI Music Generation Studio")
st.markdown("Upload MIDI files → Train LSTM → Generate & Play New Music")

# Initialize Session State
if "notes" not in st.session_state: st.session_state.notes = []
if "model" not in st.session_state: st.session_state.model = None
if "X" not in st.session_state: st.session_state.X = None
if "vocab_size" not in st.session_state: st.session_state.vocab_size = 0
if "i2n" not in st.session_state: st.session_state.i2n = None
if "gen_b64" not in st.session_state: st.session_state.gen_b64 = None

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Configuration")
    epochs = st.slider("Training Epochs", 5, 30, 10, help="Higher = better patterns, but slower")
    batch_size = st.selectbox("Batch Size", [32, 64, 128], index=1)
    temp = st.slider("Creativity (Temperature)", 0.2, 1.0, 0.6, 0.05, help="0.2=Predictable, 0.8=Experimental")
    n_notes = st.slider("Output Length", 50, 500, 200, 10)
    st.divider()
    st.caption("💡 Tip: Upload at least 2-3 MIDI files for better results.")

# 1. Upload Section
uploaded = st.file_uploader("📁 Upload MIDI files (.mid/.midi)", accept_multiple_files=True, type=["mid", "midi"])

if uploaded and st.button("🚀 Load & Process MIDI", use_container_width=True):
    with st.spinner("🔍 Parsing MIDI files..."):
        notes = load_midi_from_uploads(uploaded)
        if len(notes) < 35:
            st.error("❌ Not enough musical data. Please upload longer/more MIDI files.")
        else:
            st.session_state.notes = notes
            st.success(f"✅ Extracted {len(notes)} notes successfully!")
            st.session_state.model = None  # Reset model on new data
            st.session_state.gen_b64 = None

# 2. Preprocess & Train
if st.session_state.notes:
    X, y, i2n, n2i, vocab_size = preprocess_notes(st.session_state.notes)
    st.session_state.X, st.session_state.i2n, st.session_state.vocab_size = X, i2n, vocab_size

    st.divider()
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🤖 Model Training")
        if st.session_state.model is None:
            st.info("Model not trained yet. Click below to start.")
            if st.button("🎓 Start Training", use_container_width=True, type="primary"):
                prog = st.progress(0, text="Initializing...")
                model = MusicLSTM(vocab_size)
                trained = train_model(model, X, y, epochs, batch_size, prog)
                st.session_state.model = trained
                st.success("✅ Training complete!")
        else:
            st.success("📦 Model trained & ready.")
            if st.button("🔄 Retrain from scratch", type="secondary"):
                st.session_state.model = None
                st.rerun()

    # 3. Generate Section
    with col2:
        st.subheader("🎼 Generate Music")
        if st.session_state.model and st.button("🎧 Generate Composition", use_container_width=True, type="primary"):
            with st.spinner("🎶 AI is composing..."):
                gen = generate_music(st.session_state.model, X, i2n, n_notes, temp)
                midi_obj = create_midi_stream(gen)
                st.session_state.gen_b64 = midi_to_base64(midi_obj)
                st.success("✅ Composition ready!")

    # 4. Playback & Download (FIXED HTML PLAYER)
    if st.session_state.gen_b64:
        st.divider()
        st.subheader("🎵 Playback & Download")
        
        b64 = st.session_state.gen_b64
        # ✅ Uses html-midi-player (WebAudio based) for real browser playback
        player_html = f"""
        <div style="text-align:center; padding: 25px; background: #0f172a; border-radius: 16px; margin: 10px 0; border: 1px solid #334155;">
            <p style="color:#94a3b8; margin-bottom: 15px; font-size: 14px;">🎹 Web MIDI Player</p>
            <script src="https://cdn.jsdelivr.net/npm/html-midi-player@1.5.0/dist/midi-player.min.js"></script>
            <midi-player 
                src="data:audio/midi;base64,{b64}" 
                sound-font 
                style="width: 100%; max-width: 500px; margin: 0 auto; display: block;">
            </midi-player>
            <p style="color:#64748b; margin-top: 10px; font-size: 12px;">
                ⏱️ Duration: ~{round(len(st.session_state.notes) / 2, 1)}s (varies by tempo)
            </p>
        </div>
        """
        st.components.v1.html(player_html, height=260)
        
        st.download_button(
            label="📥 Download AI Music (.mid)",
            data=base64.b64decode(b64),
            file_name="ai_generated_music.mid",
            mime="audio/midi",
            use_container_width=True
        )
        st.info("💡 If the player doesn't load, download the file and open it in **VLC Media Player** or convert to MP3 online.")

# Footer
st.markdown("---")
st.caption("Built with PyTorch + Music21 + Streamlit | Python 3.14 Compatible | No external audio files required")