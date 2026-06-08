# 🎹 AI Music Generation Platform

A complete, interactive website application that uses Deep Learning (LSTM) to analyze MIDI music files and generate new, original musical compositions. Built with **PyTorch**, **Music21**, and **Streamlit**, and fully compatible with **Python 3.13**.



https://github.com/user-attachments/assets/3b85d507-fb56-4f17-af3d-1f603ce9517a



## ✨ Functions
- 📁 **Drag & Drop MIDI Upload**: Accepts multiple `.mid`/`.midi` files
- 🧠 **LSTM Neural Network**: Learns musical patterns, chords, and note sequences
- ⚡ **Real-time Training**: Live progress tracking with configurable epochs & batch size
- 🎛️ **Creative Controls**: Adjust temperature (randomness), output length, and model depth
- 🎧 **In-Browser Playback**: WebAudio-based MIDI player (no plugins required)
- 📥 **One-Click Download**: Export generated compositions as standard `.mid` files
- 🔋 **Session Caching**: Trained models persist across page refreshes for fast iteration

## 🛠️ Tech Stack
| Component | Library |
|-----------|---------|
| AI Backend | PyTorch (LSTM) |
| Music Processing | `music21` |
| Real Web Interface | `streamlit` |
| Data Handling | `numpy` |
| Python Version | 3.10 - 3.13 ✅ |

## 📦 Installation

1. **Clone or Download** this repository
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv music_venv
   music_venv\Scripts\activate  # Windows
   # source music_venv/bin/activate  # macOS/Linux
