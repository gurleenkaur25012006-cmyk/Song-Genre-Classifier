import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

FEATURE_NAMES = [
    "tempo",
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_rolloff_mean", "spectral_rolloff_std",
    "spectral_bandwidth_mean", "spectral_bandwidth_std",
    "zero_crossing_rate_mean", "zero_crossing_rate_std",
    "rms_mean", "rms_std",
    "chroma_mean", "chroma_std",
    "mfcc_1_mean", "mfcc_1_std",
    "mfcc_2_mean", "mfcc_2_std",
    "mfcc_3_mean", "mfcc_3_std",
    "mfcc_4_mean", "mfcc_4_std",
    "mfcc_5_mean", "mfcc_5_std",
    "mfcc_6_mean", "mfcc_6_std",
    "mfcc_7_mean", "mfcc_7_std",
    "mfcc_8_mean", "mfcc_8_std",
    "mfcc_9_mean", "mfcc_9_std",
    "mfcc_10_mean", "mfcc_10_std",
    "spectral_contrast_mean", "spectral_contrast_std",
    "harmonic_mean", "percussive_mean",
    "onset_strength_mean",
]

def extract_features(y, sr):
    """Extract audio features from a waveform."""
    features = {}

    # Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features["tempo"] = float(tempo)

    # Spectral centroid
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features["spectral_centroid_mean"] = np.mean(sc)
    features["spectral_centroid_std"] = np.std(sc)

    # Spectral rolloff
    sr_feat = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features["spectral_rolloff_mean"] = np.mean(sr_feat)
    features["spectral_rolloff_std"] = np.std(sr_feat)

    # Spectral bandwidth
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features["spectral_bandwidth_mean"] = np.mean(sb)
    features["spectral_bandwidth_std"] = np.std(sb)

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features["zero_crossing_rate_mean"] = np.mean(zcr)
    features["zero_crossing_rate_std"] = np.std(zcr)

    # RMS Energy
    rms = librosa.feature.rms(y=y)[0]
    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = np.mean(chroma)
    features["chroma_std"] = np.std(chroma)

    # MFCCs (first 10)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=10)
    for i in range(10):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfccs[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfccs[i])

    # Spectral contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features["spectral_contrast_mean"] = np.mean(contrast)
    features["spectral_contrast_std"] = np.std(contrast)

    # Harmonic & percussive
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    features["harmonic_mean"] = np.mean(np.abs(y_harmonic))
    features["percussive_mean"] = np.mean(np.abs(y_percussive))

    # Onset strength
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    features["onset_strength_mean"] = np.mean(onset_env)

    return np.array([features[f] for f in FEATURE_NAMES])


def extract_from_file(filepath):
    """Load an audio file and extract features."""
    y, sr = librosa.load(filepath, duration=30, sr=22050, mono=True)
    return extract_features(y, sr)
