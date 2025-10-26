#!/bin/bash
pkill -f "python.*guitar_transcribe_tuttut" 2>/dev/null || true
source venv/bin/activate
python3.11 guitar_transcribe_tuttut.py
