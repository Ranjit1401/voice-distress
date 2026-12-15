# Telephony degradation evaluation

Existing trained WavLM heads evaluated on degraded copies of held-out test audio. No retraining or threshold changes; original audio files untouched.

- Samples: 180 test clips, per state {'angry': 30, 'calm': 30, 'cooperative': 30, 'distressed': 30, 'resigned': 30, 'stressed': 30}, 19 speakers, datasets {'ravdess': 31, 'cremad': 149}.
- Selection: deterministic stratified subset (seed 42); same clips in every condition.
- Distress threshold: 0.5908 (existing validation-calibrated value, unchanged).
- G.711 mu-law: implemented via audioop (real G.711 encode/decode round-trip).
- AMR-NB: not_implemented: ffmpeg executable not found in PATH; no AMR-NB encoder available in this environment. AMR-NB was NOT approximated.

## Metrics by condition

| Condition | CCC Arousal | CCC Valence | UAR | Distress recall | False-alarm rate | n |
|---|---:|---:|---:|---:|---:|---:|
| Original clean audio (16 kHz) | 0.6984 | 0.6535 | 0.7278 | 0.75 | 0.1167 | 180 |
| Resampled 16 kHz -> 8 kHz -> 16 kHz | 0.6448 | 0.5907 | 0.6556 | 0.7167 | 0.1083 | 180 |
| 8 kHz + 300-3400 Hz FIR band-pass | 0.5742 | 0.5583 | 0.5778 | 0.7 | 0.2333 | 180 |
| Band-limited + G.711 mu-law encode/decode | 0.5733 | 0.5463 | 0.5833 | 0.7167 | 0.2333 | 180 |
| Band-limited + white noise @ 20 dB SNR | 0.4524 | 0.5471 | 0.5056 | 0.7833 | 0.2917 | 180 |
| Band-limited + white noise @ 10 dB SNR | 0.2675 | 0.1886 | 0.2833 | 0.95 | 0.7083 | 180 |
| Band-limited + white noise @ 5 dB SNR | 0.2581 | 0.0518 | 0.2611 | 0.9333 | 0.6167 | 180 |
| Band-limited + noise @ 20 dB SNR + G.711 mu-law | 0.4532 | 0.5335 | 0.5222 | 0.8167 | 0.3083 | 180 |
| Band-limited + noise @ 10 dB SNR + G.711 mu-law | 0.2739 | 0.186 | 0.2833 | 0.9667 | 0.6917 | 180 |
| Band-limited + noise @ 5 dB SNR + G.711 mu-law | 0.2583 | 0.0533 | 0.2611 | 0.9333 | 0.6083 | 180 |

## Streaming check

- Condition: combined_g711_noise10 (bandlimited + noise 10 dB + G.711), upsampled to 16 kHz
- Clips: 6, total 1-second updates: 15, speech updates: 15, errors: 0.
- Latency (speech updates): {'n': 15, 'mean': 176.36, 'p95': 253.06, 'max': 258.71}.
- Note: StreamingEngine.feed assumes 16 kHz chunks (SR=16000); degraded audio was upsampled 8k->16k before feeding, as a gateway would. Native 8 kHz chunk input is not supported by the existing pipeline.

## Limitations

- Subset evaluation (see n per condition), not the full 1,464-clip test split; compare conditions against the `clean` row of this same subset.
- Arousal/valence targets remain the project's proxy mapping from acted emotion categories.
- Noise is deterministic white Gaussian noise at the stated SNRs; no room impulse responses, packet loss, jitter, echo, or real call recordings.
- AMR-NB not evaluated (no encoder available); resampling alone is not a codec simulation and is labelled as such.
- Passing this script does not by itself demonstrate improved telephony robustness or real-time telephony support.

## Reproduce

```powershell
venv\Scripts\python.exe telephony_eval.py --per-state 30 --seed 42 --snrs 20 10 5
```
