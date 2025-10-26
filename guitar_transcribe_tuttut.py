import os
import sys
import warnings
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import sounddevice as sd
import soundfile as sf
import pretty_midi

sys.path.insert(0, 'tuttut')
from tuttut.logic.tab import Tab
from tuttut.logic.theory import Tuning
from basic_pitch.inference import predict

ENERGY_THRESHOLD = 0.02

audio_buffer = []
recording = False
all_midi_notes = []

def update_display():
    print("\033[2J\033[H")
    print("🎸 Real-Time Guitar Tab")
    print("="*50)
    
    if not all_midi_notes:
        print("Waiting for audio...")
        return
    
    # Create MIDI from accumulated notes
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=24)  # Acoustic guitar
    
    for note_data in all_midi_notes:
        instrument.notes.append(note_data)
    
    midi.instruments.append(instrument)
    
    # Use tuttut to generate tab
    weights = {'b': 1, 'height': 1, 'length': 1, 'n_changed_strings': 1}
    tab = Tab("live", Tuning(), midi, weights=weights)
    
    # Print tab
    tab_str = tab.to_string()
    for line in tab_str:
        print(line)

def audio_callback(indata, frames, time_info, status):
    global audio_buffer, recording, all_midi_notes
    
    audio = indata[:, 0].copy()
    energy = np.sqrt(np.mean(audio ** 2))
    
    if energy > ENERGY_THRESHOLD:
        recording = True
        audio_buffer.extend(audio)
    elif recording and energy <= ENERGY_THRESHOLD:
        if len(audio_buffer) > 11025:
            # Process audio to MIDI
            temp_audio = "temp.wav"
            temp_midi = "temp.mid"
            
            try:
                sf.write(temp_audio, np.array(audio_buffer), 22050)
                model_output, midi_data, note_events = predict(temp_audio)
                midi_data.write(temp_midi)
                
                # Extract notes
                f = pretty_midi.PrettyMIDI(temp_midi)
                for inst in f.instruments:
                    for note in inst.notes:
                        # Adjust timing - use actual time offset
                        time_offset = all_midi_notes[-1].end if all_midi_notes else 0.0
                        new_note = pretty_midi.Note(
                            velocity=note.velocity,
                            pitch=note.pitch,
                            start=note.start + time_offset,
                            end=note.end + time_offset
                        )
                        all_midi_notes.append(new_note)
                
                update_display()
                
            finally:
                for f in [temp_audio, temp_midi]:
                    if os.path.exists(f):
                        os.remove(f)
        
        audio_buffer = []
        recording = False

def main():
    print("🎸 Real-Time Guitar Tab with tuttut")
    print("="*50)
    print("Play notes - they will be added to the tab")
    print("Press Ctrl+C to stop\n")
    
    try:
        with sd.InputStream(
            channels=1,
            samplerate=22050,
            blocksize=4096,
            callback=audio_callback
        ):
            print("Listening...\n")
            input()
    except KeyboardInterrupt:
        print("\n\nStopped!")

if __name__ == "__main__":
    main()
