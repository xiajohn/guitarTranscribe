#!/usr/bin/env python3
"""Real-time guitar transcription using Basic Pitch ML model"""

# ============================================================================
# SETUP AND IMPORTS
# ============================================================================
import os
import sys
import warnings
import logging

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import sounddevice as sd

# Add basic-pitch to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'basic-pitch'))
from basic_pitch.inference import Model
import basic_pitch.note_creation as infer
from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP, AUDIO_N_SAMPLES

# ============================================================================
# CONFIGURATION
# ============================================================================
TFLITE_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), 
    'basic-pitch/basic_pitch/saved_models/icassp_2022/nmp.tflite'
)

# Noise filtering thresholds
ENERGY_THRESHOLD = 0.02
ONSET_THRESHOLD = 0.6
FRAME_THRESHOLD = 0.4
AMPLITUDE_THRESHOLD = 0.4
MIN_NOTE_LENGTH_MS = 127

# Guitar settings
GUITAR_MIDI_MIN = 40  # E2
GUITAR_MIDI_MAX = 88  # E6
GUITAR_FREQ_MIN = 82.0
GUITAR_FREQ_MAX = 1318.0

# ============================================================================
# GLOBAL STATE
# ============================================================================
audio_buffer = []
phrase_notes = []
last_midi = None
last_energy = 0
buffer_size = 22050  # 1 second
basic_pitch_model = None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def midi_to_note_name(midi):
    """Convert MIDI number to note name (e.g., 60 -> C4)"""
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi // 12) - 1
    note = notes[midi % 12]
    return f"{note}{octave}"


def midi_to_fretboard(midi):
    """Get all possible fretboard positions for a MIDI note"""
    # Standard tuning: E4(64), B3(59), G3(55), D3(50), A2(45), E2(40)
    open_strings = [64, 59, 55, 50, 45, 40]
    
    positions = []
    for string_num, open_midi in enumerate(open_strings):
        if open_midi <= midi <= open_midi + 12:
            fret = midi - open_midi
            positions.append((string_num, fret))
    
    return positions


def print_phrase_tab(phrase_notes):
    """Print guitar tab for the phrase"""
    string_names = ['e', 'B', 'G', 'D', 'A', 'E']
    tabs = {i: [] for i in range(6)}
    
    for midi, positions, is_hammer in phrase_notes:
        string_num, fret = positions[0]
        for i in range(6):
            if i == string_num:
                tabs[i].append(f"{fret}h" if is_hammer else f"{fret}")
            else:
                tabs[i].append("-")
    
    result = []
    for i in range(6):
        line = f"{string_names[i]}|" + "-".join(tabs[i]) + "|"
        result.append(line)
    
    return '\n'.join(result)

# ============================================================================
# CORE DETECTION LOGIC
# ============================================================================

def load_model():
    """Load Basic Pitch model (suppressing output)"""
    import contextlib
    with open(os.devnull, 'w') as devnull:
        with contextlib.redirect_stderr(devnull):
            with contextlib.redirect_stdout(devnull):
                return Model(TFLITE_MODEL_PATH)


def prepare_audio(audio_chunk):
    """Prepare audio for Basic Pitch model"""
    # Pad or trim to expected size
    if len(audio_chunk) < AUDIO_N_SAMPLES:
        audio_chunk = np.pad(audio_chunk, (0, AUDIO_N_SAMPLES - len(audio_chunk)))
    else:
        audio_chunk = audio_chunk[:AUDIO_N_SAMPLES]
    
    # Convert to float32 with shape (1, n_samples, 1)
    audio_chunk = audio_chunk.astype(np.float32)
    return np.expand_dims(np.expand_dims(audio_chunk, axis=0), axis=-1)


def detect_hammer_on(note_events):
    """Detect if the last note is a hammer-on"""
    if len(note_events) < 2:
        return False
    
    prev_note = note_events[-2]
    curr_note = note_events[-1]
    
    time_gap = curr_note[0] - prev_note[1]
    pitch_diff = curr_note[2] - prev_note[2]
    
    # Hammer-on: quick succession, ascending pitch
    return (time_gap < 0.05 and 1 <= pitch_diff <= 5)


def detect_notes(audio_chunk, sample_rate):
    """Detect notes using Basic Pitch"""
    global basic_pitch_model
    
    try:
        # Load model if needed
        if basic_pitch_model is None:
            basic_pitch_model = load_model()
        
        # Prepare audio
        audio_input = prepare_audio(audio_chunk)
        
        # Run inference
        model_output = basic_pitch_model.predict(audio_input)
        
        # Convert to notes
        min_note_len = int(np.round(MIN_NOTE_LENGTH_MS / 1000 * (sample_rate / FFT_HOP)))
        midi_data, note_events = infer.model_output_to_notes(
            {k: v[0] for k, v in model_output.items()},
            onset_thresh=ONSET_THRESHOLD,
            frame_thresh=FRAME_THRESHOLD,
            min_note_len=min_note_len,
            min_freq=GUITAR_FREQ_MIN,
            max_freq=GUITAR_FREQ_MAX,
            multiple_pitch_bends=False,
            melodia_trick=True,
            midi_tempo=120,
        )
        
        # Filter weak notes
        note_events = [n for n in note_events if n[3] > AMPLITUDE_THRESHOLD]
        
        if note_events:
            latest_note = note_events[-1]
            midi_note = int(latest_note[2])
            is_hammer = detect_hammer_on(note_events)
            return (midi_note, is_hammer)
        
        return (None, False)
    
    except Exception:
        return (None, False)

# ============================================================================
# DISPLAY
# ============================================================================

def display_phrase(note_name, midi, is_hammer, phrase_notes):
    """Display the current phrase"""
    print("\033[2J\033[H")  # Clear screen
    print("🎸 Real-Time Guitar Transcription")
    print("=" * 50)
    
    hammer_text = " 🔨 HAMMER-ON" if is_hammer else ""
    print(f"\nLast Note: {note_name} (MIDI {midi}){hammer_text}\n")
    
    if phrase_notes:
        print(f"Phrase (last {len(phrase_notes)} notes):\n")
        print(print_phrase_tab(phrase_notes))
    
    print("\n" + "=" * 50)
    print("Press Ctrl+C to stop")

# ============================================================================
# AUDIO CALLBACK
# ============================================================================

def audio_callback(indata, frames, time_info, status):
    """Process incoming audio"""
    global audio_buffer, phrase_notes, last_midi, last_energy
    
    # Get mono audio
    audio = indata[:, 0].copy()
    
    # Update buffer
    audio_buffer.extend(audio)
    if len(audio_buffer) > buffer_size:
        audio_buffer = audio_buffer[-buffer_size:]
    
    # Calculate energy
    energy = np.sqrt(np.mean(audio ** 2))
    energy_increase = energy - last_energy
    last_energy = energy
    
    # Reset on silence
    if energy <= 0.01:
        last_midi = None
        return
    
    # Detect notes if loud enough
    if energy > ENERGY_THRESHOLD and len(audio_buffer) >= buffer_size:
        midi, is_hammer = detect_notes(np.array(audio_buffer), 22050)
        
        if midi and GUITAR_MIDI_MIN <= midi <= GUITAR_MIDI_MAX:
            # Check if new note
            is_onset = energy_increase > 0.005
            is_new_note = (midi != last_midi) or is_onset
            
            if is_new_note:
                positions = midi_to_fretboard(midi)
                if positions:
                    # Add to phrase
                    phrase_notes.append((midi, positions, is_hammer))
                    if len(phrase_notes) > 10:
                        phrase_notes.pop(0)
                    
                    last_midi = midi
                    
                    # Display
                    note_name = midi_to_note_name(midi)
                    display_phrase(note_name, midi, is_hammer, phrase_notes)

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("🎸 Real-Time Guitar Transcription")
    print("=" * 50)
    print("Play your guitar near the microphone")
    print("Press Ctrl+C to stop\n")
    
    devices = sd.query_devices()
    print("Using microphone:", devices[sd.default.device[0]]['name'])
    print()
    
    try:
        with sd.InputStream(
            device=None,
            channels=1,
            samplerate=22050,
            blocksize=4096,
            callback=audio_callback
        ):
            print("Listening... (play something!)\n")
            input()
    except KeyboardInterrupt:
        print("\n\nStopped!")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    main()
