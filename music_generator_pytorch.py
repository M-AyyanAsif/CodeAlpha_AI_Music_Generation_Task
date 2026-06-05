import os, numpy as np, torch, torch.nn as nn, torch.optim as optim, random
from torch.utils.data import TensorDataset, DataLoader
from music21 import converter, instrument, note, chord, stream, tempo, metadata

# ==========================================
# 🎁 AUTO-CREATE SAMPLE MIDI
# ==========================================
def create_sample_midis():
    os.makedirs("midi_data", exist_ok=True)
    
    def save_midi(filename, pitch_list, durations=None):
        s = stream.Stream()
        s.metadata = metadata.Metadata(title=filename)
        s.append(instrument.Piano())
        s.append(tempo.MetronomeMark(number=120))
        for i, pitch in enumerate(pitch_list):
            dur = durations[i] if durations and i < len(durations) else 0.5
            elem = chord.Chord(pitch) if isinstance(pitch, (list, tuple)) else note.Note(pitch)
            elem.quarterLength = dur
            s.append(elem)
        s.write('midi', fp=f"midi_data/{filename}")
        print(f"🎵 Created: midi_data/{filename}")
    
    # Thode lambe patterns taake >60 notes milein
    save_midi("scale.mid", ['C4','D4','E4','F4','G4','A4','B4','C5'] * 3)
    save_midi("chords.mid", [['C4','E4','G4'], ['G3','B3','D4'], ['A3','C4','E4'], ['F3','A3','C4']] * 4, durations=[1.0]*16)
    save_midi("pattern.mid", ['C4','E4','G4','E4', 'D4','F4','A4','F4'] * 4)
    print("✅ Sample MIDI files ready!\n")

# ==========================================
# 1. MIDI LOADER
# ==========================================
def load_midi(folder):
    notes = []
    print(f"[1/5] Loading MIDI from '{folder}'...")
    for f in os.listdir(folder):
        if f.endswith(('.mid','.midi')):
            try:
                filepath = os.path.join(folder, f)
                score = converter.parse(filepath)
                for elem in score.recurse():
                    if isinstance(elem, note.Note):
                        notes.append(str(elem.pitch))
                    elif isinstance(elem, chord.Chord):
                        notes.append('.'.join(str(p) for p in elem.pitches))
            except Exception as ex:
                print(f"⚠️ Skipped {f}: {ex}")
    print(f"✅ Extracted {len(notes)} notes.")
    return notes

# ==========================================
# 2. PREPROCESSING
# ==========================================
def preprocess(notes, seq_len=30):  # ✅ 30 set kiya taake 52 notes bhi kaam karein
    min_needed = seq_len + 5
    if len(notes) < min_needed:
        print(f"❌ Need at least {min_needed} notes, got {len(notes)}. Add more .mid files.")
        return None, None, None, None, 0
        
    vocab = sorted(set(notes))
    n2i = {n:i for i,n in enumerate(vocab)}
    i2n = {i:n for i,n in enumerate(vocab)}
    X, y = [], []
    for i in range(len(notes) - seq_len):
        X.append([n2i[n] for n in notes[i:i+seq_len]])
        y.append(n2i[notes[i+seq_len]])
    X = torch.tensor(X, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)
    print(f"✅ Prepared {len(X)} sequences. Vocab: {len(vocab)}")
    return X, y, i2n, n2i, len(vocab)

# ==========================================
# 3. PYTORCH LSTM MODEL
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
        x = self.emb(x); h,_ = self.l1(x); h = self.d1(h)
        h,_ = self.l2(h); h = self.d2(h)
        return self.fc(h[:, -1, :])

# ==========================================
# 4. TRAINING
# ==========================================
def train(model, X, y, epochs=15, batch=64):
    loader = DataLoader(TensorDataset(X, y), batch_size=batch, shuffle=True)
    crit, opt = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=0.001)
    print("[3/5] Training...")
    for ep in range(epochs):
        model.train(); loss_sum = 0
        for xb, yb in loader:
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            loss_sum += loss.item()
        print(f"  Epoch {ep+1}/{epochs} | Loss: {loss_sum/len(loader):.4f}")
    torch.save(model.state_dict(), "music_model.pth")
    print("✅ Model saved.")

# ==========================================
# 5. GENERATION + EXPORT
# ==========================================
def generate(model, X, i2n, n_notes=200, temp=0.6):
    model.eval(); start = random.randint(0, len(X)-1); seq = X[start].clone(); out = []
    print("[4/5] Generating...")
    with torch.no_grad():
        for _ in range(n_notes):
            logits = model(seq.unsqueeze(0))
            probs = torch.softmax(logits/temp, dim=-1).squeeze().numpy()
            probs = np.maximum(probs, 0); probs /= probs.sum()
            idx = np.random.choice(len(probs), p=probs)
            out.append(i2n[idx])
            seq = torch.cat([seq[1:], torch.tensor([idx], dtype=torch.long)])
    return out

def save_midi_file(generated, filename="ai_music.mid"):
    s = stream.Stream(); s.append(instrument.Piano())
    offset = 0
    for item in generated:
        try:
            elem = chord.Chord([note.Note(p) for p in item.split('.')]) if '.' in item else note.Note(item)
            elem.quarterLength = 0.5; elem.offset = offset
            s.append(elem); offset += 0.5
        except: continue
    s.write('midi', fp=filename)
    print(f"[5/5] ✅ Saved: {filename}")

# ==========================================
# 🚀 MAIN
# ==========================================
if __name__ == "__main__":
    MIDI_DIR = "midi_data"
    if not os.path.exists(MIDI_DIR) or len([f for f in os.listdir(MIDI_DIR) if f.endswith('.mid')]) < 3:
        print("🎁 Creating sample MIDI files...\n")
        create_sample_midis()
        
    notes = load_midi(MIDI_DIR)
    result = preprocess(notes, seq_len=30)  # ✅ Dynamic threshold ke saath call
    if result[0] is None: exit()
    X, y, i2n, n2i, vocab_size = result
    
    model = MusicLSTM(vocab_size)
    if os.path.exists("music_model.pth"):
        try:
            model.load_state_dict(torch.load("music_model.pth", weights_only=True, map_location='cpu'))
            print("📦 Loaded model.")
        except: print("⚠️ Training fresh...")
        
    if not os.path.exists("music_model.pth"):
        train(model, X, y, epochs=15, batch=64)
        
    gen = generate(model, X, i2n, n_notes=200, temp=0.6)
    save_midi_file(gen)
    print("\n🎉 DONE! Open 'ai_music.mid' in any player 🎧")