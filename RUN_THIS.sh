#!/bin/bash
# Kill any stuck processes first
pkill -f "python3.*realtime" 2>/dev/null || true
pkill -f "python3.*guitar" 2>/dev/null || true

# Run the guitar transcription
python3 guitar_transcribe.py
