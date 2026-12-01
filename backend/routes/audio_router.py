"""Audio upload and FFT analysis routes."""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, HTTPException, UploadFile
from scipy.fft import rfft, rfftfreq

router = APIRouter(prefix="/api", tags=["4. Audio Analysis"])

SAMPLE_RATE = 16000
DURATION = 5


def analyze_audio(audio: np.ndarray, sample_rate: int) -> dict:
    peak_amplitude = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))

    fft_values = np.abs(rfft(audio))
    frequencies = rfftfreq(len(audio), 1 / sample_rate)

    dominant_index = int(np.argmax(fft_values))
    dominant_frequency = float(frequencies[dominant_index])

    return {
        "peak_amplitude": peak_amplitude,
        "rms": rms,
        "dominant_frequency": dominant_frequency,
        "samples": audio.tolist(),
        "sample_rate": sample_rate,
        "total_samples": len(audio),
        "duration": len(audio) / sample_rate,
    }


@router.get("/health")
def audio_health_check():
    return {
        "success": True,
        "message": "Audio API is running",
    }


@router.post("/audio/analyze")
def analyze_uploaded_audio(file: UploadFile = File(...)):
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "input_audio")
            output_path = os.path.join(temp_dir, "output.wav")

            with open(input_path, "wb") as audio_file:
                audio_file.write(file.file.read())

            result = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i", input_path,
                    "-ar", str(SAMPLE_RATE),
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    output_path,
                ],
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise HTTPException(
                    status_code=400,
                    detail="Unable to decode uploaded audio",
                )

            audio, sample_rate = sf.read(
                output_path,
                dtype="float32",
            )

            if audio.size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded audio is empty",
                )

            analysis = analyze_audio(audio, sample_rate)

            return {
                "success": True,
                "message": "Audio analyzed successfully",
                "data": analysis,
            }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
