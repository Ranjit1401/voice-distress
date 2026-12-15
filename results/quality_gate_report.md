# Audio quality gate — calibration (VAL) and evaluation (TEST)

Module: `src/audio_quality.py`. Integration: `src/streaming.py` (after
3 consecutive poor-quality speech updates the
existing fail-safe latches handoff with reason `audio_quality_low`). Switch:
`VOICE_DISTRESS_QUALITY_GATE` (default ON; `0` / `off` / `false` / `no`
disables). Script: `scripts/evaluation/quality_gate_eval.py`.

## Why

`results/telephony_report.md`: six-state UAR 0.728 clean, 0.283 with
band-limited audio at 10 dB white noise. At that point the model is close
to chance (1/6 = 0.167), so a noisy line should go to a human rather than be
scored.

## Method

- **Quality per update** = the 3 s window the model sees. SNR estimate =
  P90 - P10 of 20 ms frame energies (dB); clipping = fraction of samples with
  |x| >= 0.99. numpy only.
- **Simulated calls:** per speaker, 10 clips (sorted by path) joined with
  0.5 s silence; white noise added over the whole call at 20 / 10 / 5 dB
  (`add_noise_snr`, `noise_rng` from `telephony_eval.py`, seed 42).
  Streaming is mirrored: whole 1 s chunks, speech update only when chunk RMS
  >= 0.003; silence neither counts nor resets the streak.
- **Thresholds chosen on VAL only** (141 calls, 17
  speakers): the highest SNR threshold in 0.5 dB steps that flags under 2% of
  clean val speech updates gives **SNR_MIN_DB = 12.0**;
  clipping limit **0.018** (clean val max clip ratio
  0.0177). The test split was not used to choose
  anything.

VAL at the chosen thresholds:

| Condition | Speech updates | % updates flagged | % calls handed off by gate |
|---|---|---|---|
| clean | 3616 | 1.9% | 1.4% (141 calls) |
| noise20dB | 3787 | 18.1% | 37.6% (141 calls) |
| noise10dB | 4015 | 56.3% | 86.5% (141 calls) |
| noise5dB | 4049 | 79.2% | 99.3% (141 calls) |

VAL sweep (% of speech updates flagged by SNR threshold):

| SNR_MIN | clean | noise20dB | noise10dB | noise5dB |
|---|---|---|---|---|
| 10 dB | 1.1% | 12.2% | 45.9% | 67.9% |
| 12 dB | 1.9% | 18.1% | 56.3% | 79.2% |
| 14 dB | 3.1% | 24.8% | 65.6% | 87.2% |
| 15 dB | 4.1% | 28.9% | 71.3% | 90.8% |
| 16 dB | 4.8% | 32.7% | 76.2% | 93.8% |
| 18 dB | 6.3% | 41.0% | 84.6% | 98.0% |
| 20 dB | 7.4% | 49.7% | 91.3% | 99.6% |

## TEST results (thresholds fixed from VAL)

158 calls, 19 speakers, 4592.5 s of audio.

| Condition | Speech updates | % updates flagged | % calls handed off by gate |
|---|---|---|---|
| clean | 4078 | 1.8% | 0.0% (158 calls) |
| noise20dB | 4143 | 13.0% | 34.8% (158 calls) |
| noise10dB | 4422 | 54.2% | 85.4% (158 calls) |
| noise5dB | 4476 | 79.3% | 99.4% (158 calls) |

SNR-estimate percentiles on test speech updates (P1 / P5 / P50 / P95, dB):
- clean: [10.17, 18.45, 90.02, 105.02]
- noise20dB: [5.05, 8.76, 20.34, 30.62]
- noise10dB: [1.27, 2.53, 11.11, 20.99]
- noise5dB: [0.96, 1.26, 7.02, 16.16]

## Latency (real engine, CPU, first 20 clean test calls)

| | Updates | Mean ms | p50 ms | p95 ms | Max ms |
|---|---|---|---|---|---|
| Gate OFF | 557 | 156.4 | 163.1 | 204.2 | 238.4 |
| Gate ON | 557 | 157.8 | 165.0 | 202.2 | 307.3 |

`assess()` alone: 0.229 ms per update. OFF/ON differences
of a few ms are run-to-run noise; the gate adds well under 1 ms.

## Limitations

- **Synthetic noise only.** White noise on acted, studio-quality clips; no
  real phone-line noise, babble, music or codec artefacts were tested.
- **Narrow, non-speech sound is rated poor.** Steady tones and steady music
  have a narrow frame-energy spread.
- **Venue microphones are untested.** A noisy venue microphone may trigger
  the gate. Set `VOICE_DISTRESS_QUALITY_GATE=0` for the demo if needed.
- **Calls handed off includes "quality" only.** The model-driven distress
  handoff is separate and not counted here.

## Reproduce

```
$env:HF_HUB_OFFLINE=1
.\venv\Scripts\python.exe scripts\evaluation\quality_gate_eval.py --phase val
.\venv\Scripts\python.exe scripts\evaluation\quality_gate_eval.py --phase test
```
(Both refuse to overwrite their outputs; delete them first to re-run.)
