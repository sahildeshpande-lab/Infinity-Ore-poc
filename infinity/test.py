import sounddevice as sd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
 
# Configuration
DURATION = 5
SAMPLE_RATE = 16000
CHANNELS = 1
DEVICE_NAME = "WH-CH520"
 
 
def find_microphone():
    """Find Sony WH-CH520 input device."""
 
    devices = sd.query_devices()
 
    print("\nAvailable audio input devices:\n")
 
    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            print(f"{index}: {device['name']}")
 
            if DEVICE_NAME.lower() in device["name"].lower():
                return index
 
    return None
 
 
def record_audio(device_id):
    """Record audio from Sony microphone."""
 
    print("\nSpeak something into your Sony headphones...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=device_id
    )
 
    sd.wait()
 
    print("Recording completed!")
 
    return audio.flatten()
 
 
def analyze_audio(audio):
    """Calculate audio metrics."""
 
    # Amplitude
    peak_amplitude = float(np.max(np.abs(audio)))
 
    rms_amplitude = float(
        np.sqrt(np.mean(audio ** 2))
    )
 
    # Frequency analysis using FFT
    fft_values = np.abs(rfft(audio))
    frequencies = rfftfreq(
        len(audio),
        d=1 / SAMPLE_RATE
    )
 
    dominant_frequency = float(
        frequencies[np.argmax(fft_values)]
    )
 
    print("\nAudio Analysis")
    print("--------------------------")
    print("Total samples:", len(audio))
    print("Sample rate:", SAMPLE_RATE)
    print("Peak amplitude:", peak_amplitude)
    print("RMS amplitude:", rms_amplitude)
    print("Dominant frequency:", dominant_frequency, "Hz")
 
    return frequencies, fft_values
 
 
def show_waveform(audio):
    """Display recorded waveform."""
 
    time_axis = np.arange(len(audio)) / SAMPLE_RATE
 
    plt.figure(figsize=(12, 4))
    plt.plot(time_axis, audio)
 
    plt.title("Sony WH-CH520 - Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
 
    plt.show()
 
 
def main():
 
    device_id = find_microphone()
 
    if device_id is None:
        print("\nSony WH-CH520 microphone not found!")
        print("Check Bluetooth and Windows input settings.")
        return
 
    print("\nSony microphone found. Device ID:", device_id)
 
    audio = record_audio(device_id)
 
    analyze_audio(audio)
 
    show_waveform(audio)
 
 
if __name__ == "__main__":
    main()