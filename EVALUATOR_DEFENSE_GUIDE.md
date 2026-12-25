# NEXTRONIC Cerebral Palsy Eye-Gaze AAC — Evaluator & Judging Defense Guide

## 1. AI Classification & How Random Forest Works Internally
- **Why NOT just say "Decision Trees"?** A single Decision Tree has high variance and memorizes noise (overfits when a patient has involuntary head tremor).
- **Exact Internal Mechanism:**
  1. **Bootstrap Aggregating (Bagging):** Each of the 60 trees receives a different random 65% sample of the training rows.
  2. **Random Feature Subspace ($\sqrt{d}$):** At each internal split, the tree considers only a random subset of features, forcing diverse trees rather than relying on one feature.
  3. **Gini Impurity Splitting Criterion:** $G(t) = 1 - \sum_{i=1}^C p_i^2$. Each split chooses the feature & threshold maximizing $\Delta G = G_{\text{parent}} - \frac{N_L}{N} G_L - \frac{N_R}{N} G_R$.
  4. **Probability Averaging:** At inference time, all 60 trees output class probability distributions at their leaf nodes, and the ensemble averages them for calibrated probabilities.
  5. **Compiled Edge Fast-Forest:** We compile the exact trained trees into native Python bytecode (`models/fast_forest_*.py`), eliminating scikit-learn wrapper overhead and dropping inference latency to **< 0.3 ms/sample** on Raspberry Pi 4.

## 2. Loss Functions — Why We Chose Them & How They Helped
- **Multi-Class Log-Loss (Cross-Entropy):** $-\frac{1}{N}\sum \log(\hat{p}_{y_i})$ heavily penalizes *confident wrong predictions*. Monitoring Log-Loss across trees proved convergence without overfitting.
- **Binary Brier Score:** $\frac{1}{N}\sum (\hat{p}_i - y_i)^2$ measures calibration of emergency safety probabilities so Telegram SOS alerts only fire when risk is genuinely high.
- **9-Point Gaze Calibration Loss (Ridge-Regularized OLS RMSE):** $\min_W \|XW - Y\|_2^2 + \lambda \|W\|_2^2$ maps 4 normalized binocular iris features to screen $(x, y)$ coordinates with per-point residual diagnostics.

## 3. Where Is the Alert Code? (Fast Code Navigation for Judges)
- **AAC Emergency & Pain Telegram Alert:** `nextronic_aac_live.py` -> `_on_aac_selection()`
- **MPU6050/MAX Safety Fall & Tremor Alert:** `sensor_safety_engine.py` -> `step_once()` -> `nextronic_aac_live.py` -> `_on_safety_alert()`
- **Blink & Double-Blink State Machine:** `vision_gaze_engine.py` -> `_handle_blink()` & `_vision_loop()`
- **Training & Testing Split (80% Train / 20% Stratified Test):** `train_models.py` -> `train_rf_suite()` & `NEXTRONIC_AI_Training_Colab.ipynb`

## 4. Hybrid Architecture: Local Edge (Pi 4) vs Cloud
- **Local Edge (Raspberry Pi 4 8GB):** Runs ONNX BlazeFace + FaceMesh, 14-Point Eye/Iris Tracking, Fast-Forest ML (<0.3ms), and offline `espeak-ng` TTS. **Why?** Patients with Cerebral Palsy MUST still communicate even if Wi-Fi drops, and eye-tracking cannot suffer 300ms cloud round-trip lag.
- **Cloud Layer:** Handles Telegram Caregiver SOS (`api.telegram.org`), Gemini Live Voice Companion, and remote PDF/Excel report delivery.

## 5. Prior Solutions vs NEXTRONIC Prototype
| Feature | Commercial Eye-Trackers (Tobii Dynavox) | NEXTRONIC Prototype |
|---|---|---|
| Cost | $3,000 – $10,000 USD (~150k–500k EGP) | ~5,500 – 7,000 EGP (Pi 4 + USB Cam + MPU + MAX) |
| Biometric Spasm/Fall Safety | None | Integrated MPU6050 + Optional MAX30102 Fast-Forest AI |
| Caregiver Remote Alerting | Local speaker only | Instant Telegram SOS + PDF/Excel Reports |
| Language & Customization | Fixed costly packs | Instant Bilingual Arabic/English + Web Blink Timing (1–5s) |

## 6. Test Plan, Safety Rules & 10,000 EGP / Large-Scale Roadmap
- **Safety Rules:** (1) Non-diagnostic assistive prototype disclaimer; (2) Optical isolation / low-voltage 3.3V-5V power only; (3) Automatic **Blink Mode fallback** if Gaze calibration loses lock; (4) Adjustable double-blink window (up to 5s) to accommodate spastic motor delays; (5) Emergency SOS always accessible in 2 steps.
- **If given 10,000 EGP upgrade budget:** Add an infrared (IR) night-vision global-shutter camera with safe 850nm IR LED ring (eliminates room lighting sensitivity), custom 3D-printed ergonomic wheelchair mount, UPS LiPo battery pack, and clinical dataset validation with partner rehab centers.
- **Note on Moisture vs Relative Humidity (if asked in general sensor defense):** *Moisture* refers to absolute water content inside a solid/material (e.g., soil or tissue, % by mass/volume), whereas *Relative Humidity (RH%)* is the ratio of actual water vapor partial pressure in air to saturation vapor pressure at the current temperature ($RH = \frac{P_v}{P_{\text{sat}}(T)} \times 100\%$).
