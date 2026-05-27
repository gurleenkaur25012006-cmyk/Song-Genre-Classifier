"""
Train a Random Forest classifier on synthetic audio features
modeled after GTZAN dataset statistics per genre.
"""
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from features import FEATURE_NAMES

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]

# Feature index reference (must match FEATURE_NAMES order)
# [tempo, sc_mean, sc_std, rolloff_mean, rolloff_std, bw_mean, bw_std,
#  zcr_mean, zcr_std, rms_mean, rms_std, chroma_mean, chroma_std,
#  mfcc_1..10 mean+std, contrast_mean, contrast_std, harmonic, percussive, onset]

GENRE_PARAMS = {
    #          tempo  sc_m   sc_s  ro_m   ro_s  bw_m   bw_s  zcr_m  zcr_s  rms_m  rms_s  chr_m  chr_s
    "blues":   [90,   1700,  350,  3800,  600,  2000,  300,  0.07,  0.03,  0.10,  0.04,  0.42,  0.12],
    "classical":[65,  1500,  400,  3000,  700,  1800,  350,  0.04,  0.02,  0.06,  0.03,  0.40,  0.11],
    "country": [110,  1900,  400,  4200,  700,  2100,  350,  0.09,  0.03,  0.11,  0.04,  0.45,  0.13],
    "disco":   [120,  2400,  450,  5200,  800,  2500,  400,  0.11,  0.04,  0.13,  0.05,  0.44,  0.12],
    "hiphop":  [95,   2200,  500,  4800,  900,  2300,  450,  0.10,  0.04,  0.12,  0.05,  0.43,  0.13],
    "jazz":    [100,  1600,  450,  3400,  800,  1900,  400,  0.06,  0.03,  0.08,  0.03,  0.44,  0.13],
    "metal":   [150,  2800,  550,  6000,  1000, 2800,  500,  0.15,  0.05,  0.18,  0.06,  0.38,  0.11],
    "pop":     [115,  2100,  420,  4600,  750,  2200,  380,  0.10,  0.04,  0.12,  0.04,  0.45,  0.12],
    "reggae":  [85,   1800,  380,  3900,  650,  2000,  330,  0.08,  0.03,  0.09,  0.04,  0.46,  0.13],
    "rock":    [130,  2300,  500,  5000,  900,  2400,  430,  0.12,  0.04,  0.14,  0.05,  0.41,  0.12],
}

MFCC_PARAMS = {
    #           [m1,   m2,   m3,   m4,   m5,   m6,   m7,   m8,   m9,   m10]  (means), std ~30 each
    "blues":   [-150,  90,  -20,   15,   -5,   10,   -3,    8,   -3,    6],
    "classical":[-200, 110, -30,   20,   -8,   12,   -4,    9,   -4,    7],
    "country": [-140,  80,  -18,   12,   -4,    9,   -2,    7,   -2,    5],
    "disco":   [-120,  70,  -15,   10,   -3,    8,   -2,    6,   -2,    5],
    "hiphop":  [-110,  65,  -12,    8,   -2,    7,   -1,    5,   -1,    4],
    "jazz":    [-160, 100,  -25,   18,   -6,   11,   -3,    8,   -3,    6],
    "metal":   [-100,  60,  -10,    7,   -2,    6,   -1,    5,   -1,    4],
    "pop":     [-125,  72,  -16,   11,   -3,    8,   -2,    6,   -2,    5],
    "reggae":  [-135,  78,  -18,   13,   -4,    9,   -2,    7,   -2,    5],
    "rock":    [-115,  68,  -14,    9,   -3,    7,   -2,    6,   -2,    4],
}


def generate_synthetic_dataset(n_per_genre=200, noise_scale=1.0, seed=42):
    """Generate synthetic feature vectors per genre."""
    rng = np.random.default_rng(seed)
    X, y = [], []

    for genre in GENRES:
        p = GENRE_PARAMS[genre]
        m = MFCC_PARAMS[genre]
        for _ in range(n_per_genre):
            # Base params with noise
            tempo         = rng.normal(p[0],  p[0]*0.08*noise_scale)
            sc_mean       = rng.normal(p[1],  p[2]*noise_scale)
            sc_std        = abs(rng.normal(p[2], p[2]*0.2*noise_scale))
            ro_mean       = rng.normal(p[3],  p[4]*noise_scale)
            ro_std        = abs(rng.normal(p[4], p[4]*0.2*noise_scale))
            bw_mean       = rng.normal(p[5],  p[6]*noise_scale)
            bw_std        = abs(rng.normal(p[6], p[6]*0.2*noise_scale))
            zcr_mean      = abs(rng.normal(p[7], p[8]*noise_scale))
            zcr_std       = abs(rng.normal(p[8], p[8]*0.2*noise_scale))
            rms_mean      = abs(rng.normal(p[9], p[10]*noise_scale))
            rms_std       = abs(rng.normal(p[10], p[10]*0.2*noise_scale))
            chr_mean      = abs(rng.normal(p[11], p[12]*noise_scale))
            chr_std       = abs(rng.normal(p[12], p[12]*0.2*noise_scale))

            # MFCCs
            mfcc_feats = []
            for i, mv in enumerate(m):
                mfcc_feats.append(rng.normal(mv, 30*noise_scale))  # mean
                mfcc_feats.append(abs(rng.normal(15, 5*noise_scale)))  # std

            # Contrast
            contrast_mean = rng.normal(20 + p[0]*0.05, 5*noise_scale)
            contrast_std  = abs(rng.normal(8, 2*noise_scale))

            # Harmonic / percussive
            harmonic   = abs(rng.normal(p[9]*0.7, 0.02*noise_scale))
            percussive = abs(rng.normal(p[9]*0.4, 0.02*noise_scale))

            # Onset strength
            onset = abs(rng.normal(p[0]*0.04, 0.5*noise_scale))

            row = ([tempo, sc_mean, sc_std, ro_mean, ro_std, bw_mean, bw_std,
                    zcr_mean, zcr_std, rms_mean, rms_std, chr_mean, chr_std]
                   + mfcc_feats
                   + [contrast_mean, contrast_std, harmonic, percussive, onset])
            X.append(row)
            y.append(genre)

    return np.array(X, dtype=np.float32), np.array(y)


def train_and_evaluate():
    """Full train + evaluate pipeline. Returns all artifacts."""
    print("Generating synthetic dataset...")
    X, y = generate_synthetic_dataset(n_per_genre=300)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("Training Random Forest...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train_s, y_train)

    # Cross-val
    cv_scores = cross_val_score(clf, X_train_s, y_train, cv=5, scoring="accuracy")

    y_pred = clf.predict(X_test_s)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=GENRES)

    results = {
        "clf": clf,
        "scaler": scaler,
        "X_train": X_train_s,
        "X_test": X_test_s,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "cv_scores": cv_scores,
        "report": report,
        "cm": cm,
        "feature_importances": clf.feature_importances_,
        "test_accuracy": report["accuracy"],
    }

    # Save model
    with open("/home/claude/vibesort/model.pkl", "wb") as f:
        pickle.dump({"clf": clf, "scaler": scaler}, f)

    print(f"Test accuracy: {report['accuracy']:.3f}")
    print(f"CV mean: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    return results


if __name__ == "__main__":
    train_and_evaluate()
