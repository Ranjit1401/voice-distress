import json
import os
import time
import threading
from pathlib import Path
import numpy as np
import torch
import joblib
from transformers import AutoFeatureExtractor, WavLMModel
from .audio_utils import SR, resample_torch, trim_silence
from .audio_quality import QUALITY_BAD_K, assess as assess_quality
from .audit_log import audit_logger, new_session_id
from .decision_layer import CallSession, config_from_results

BASE = Path(__file__).resolve().parent.parent
MODELS, RESULTS = BASE / "models", BASE / "results"
MODEL_NAME = "microsoft/wavlm-base-plus"
WIN_SEC = 3.0        # model ko pichli itni second ki awaaz milti hai
MIN_SEC = 1.0        # isse kam awaaz par update nahi
SILENCE_RMS = 0.003  # naye 1 sec ka volume isse kam = silence, model skip
# Task 3.1: audio-inactivity (stall) timeout, seconds after the last VALID
# audio packet. Clients send ~1 s packets, so 10 s tolerates jitter and
# processing backpressure without being aggressive; ordinary silence
# packets are valid arrivals and reset the timer. Configurable per session
# (StreamingSession(inactivity_timeout_sec=...)) and, for the server, via
# VOICE_DISTRESS_INACTIVITY_TIMEOUT_SEC (see app/server.py).
INACTIVITY_TIMEOUT_SEC = 10.0
# Finals Task 4: audio quality gate (src/audio_quality.py). Default ON;
# VOICE_DISTRESS_QUALITY_GATE=0/off/false/no disables it (e.g. noisy venue).
QUALITY_GATE_ENV = "VOICE_DISTRESS_QUALITY_GATE"


def quality_gate_enabled():
    v = os.environ.get(QUALITY_GATE_ENV, "1").strip().lower()
    return v not in ("0", "off", "false", "no")


def _layers_needed(name):
    return 9 if name == "avg_3_9" else int(name.split("_")[1])


def _pick(pooled, name):
    if name == "avg_3_9":
        return pooled[3:10].mean(axis=0)
    return pooled[int(name.split("_")[1])]

class StreamingSession:
    """Ek client/call ka independent mutable state.

    Buffer, time aur decision session har WebSocket connection ke apne
    hote hain. Pretrained WavLM model aur prediction heads shared
    StreamingEngine par rehte hain (sirf inference), isliye dusre
    client ke start/reset/disconnect se is session par koi asar nahi
    padta.
    """

    def __init__(self, engine, cfg=None, sample_rate=SR,
                 inactivity_timeout_sec=INACTIVITY_TIMEOUT_SEC, clock=None):
        if sample_rate not in (8000, SR):
            raise ValueError(
                f"unsupported sample_rate {sample_rate!r}: expected 8000 or {SR}")
        if (isinstance(inactivity_timeout_sec, bool)
                or not isinstance(inactivity_timeout_sec, (int, float))
                or not np.isfinite(inactivity_timeout_sec)
                or float(inactivity_timeout_sec) <= 0):
            raise ValueError(
                "inactivity_timeout_sec must be a positive finite number")
        self.engine = engine
        self.cfg = cfg if cfg is not None else engine.cfg
        self.sample_rate = int(sample_rate)
        self._lock = threading.RLock()
        # Task 3.1: stall detection state. `clock` is injectable for
        # deterministic tests (default monotonic); monitoring starts only
        # after the first valid audio packet (_last_valid_audio_at set).
        self.inactivity_timeout_sec = float(inactivity_timeout_sec)
        self._clock = clock if clock is not None else time.monotonic
        self._last_valid_audio_at = None
        self._inactivity_interrupted = False
        self._protected_fail_safe = False
        # Task 3: random non-identifying audit identity + transition tracking.
        # `mode_name` is set by the server on a validated start (None for
        # direct/engine-level use); `audit` is injectable for tests.
        self.audit_id = new_session_id()
        self.audit = audit_logger
        self.mode_name = None
        self._last_action = None
        self._last_reason = None
        self._last_protected = False
        # Task 4 quality gate: read once per session (env default ON).
        self.quality_gate = quality_gate_enabled()
        self.reset()


    def reset(self):
        """Nayi call shuru karne par bulao."""
        with self._lock:
            self.buf = np.zeros(0, dtype="float32")
            self._raw_buf = np.zeros(0, dtype="float32")  # 8 kHz input accumulator
            self.t = 0.0
            self.session = CallSession(self.cfg)
            # fresh decision state -> audit transitions start clean
            self._last_action = None
            self._last_reason = None
            self._last_protected = False
            # fresh stall state: monitoring restarts after the next valid packet
            self._last_valid_audio_at = None
            self._inactivity_interrupted = False
            self._protected_fail_safe = False
            self._bad_quality_streak = 0  # consecutive poor-quality speech updates

    # ---- Task 3: structured audit emission (transitions only) ----
    def emit_audit(self, event_type, reason=None, action=None, p_distress=None,
                   confidence=None, fail_safe=False):
        """Emit one audit record for this session. Never raises and never
        touches decision state, so a logging failure cannot disable the
        permanent fail-safe latch. No audio/transcript/identifier fields."""
        try:
            protected = bool(self.session.protected) if self.session is not None else False
            self.audit.emit(session_id=self.audit_id, event_type=event_type,
                            mode=self.mode_name, action=action, reason=reason,
                            p_distress=p_distress, confidence=confidence,
                            fail_safe=fail_safe, latch_active=protected)
        except Exception:
            pass

    def _audit_decision(self, d, p_distress=None, confidence=None):
        """Emit audit events only when the decision *transition* changes.

        First latch: `fail_safe_triggered` (if fail-safe) + `handoff_triggered`.
        Non-latch action/reason changes: `decision_generated`. Once latched,
        further ticks are suppressed (terminal state)."""
        try:
            if d.protected and d.fail_safe:
                self._protected_fail_safe = True
            if self._last_protected and d.protected:
                self._last_action, self._last_reason, self._last_protected = d.action, d.reason, True
                return
            if d.protected and not self._last_protected:
                if d.fail_safe:
                    self.emit_audit("fail_safe_triggered", reason=d.reason,
                                    action=d.action.value, p_distress=p_distress,
                                    confidence=confidence, fail_safe=True)
                self.emit_audit("handoff_triggered", reason=d.reason,
                                action=d.action.value, p_distress=p_distress,
                                confidence=confidence, fail_safe=d.fail_safe)
            elif (d.action is not self._last_action or d.reason != self._last_reason
                  or d.protected != self._last_protected):
                self.emit_audit("decision_generated", reason=d.reason,
                                action=d.action.value, p_distress=p_distress,
                                confidence=confidence, fail_safe=d.fail_safe)
            self._last_action, self._last_reason, self._last_protected = d.action, d.reason, d.protected
        except Exception:
            pass

    # ---- Task 3.1: audio-inactivity (stall) detection ----
    def _note_valid_audio(self):
        """Record arrival of a VALID packet (finite, non-empty, 1-D; silence
        counts). Called only after validation in _feed, so malformed
        packets can never reset the inactivity timer."""
        self._last_valid_audio_at = self._clock()

    def inactivity_remaining(self, now=None):
        """Seconds until stall interruption, or None when not monitoring
        (no valid packet yet, or already interrupted)."""
        if self._last_valid_audio_at is None or self._inactivity_interrupted:
            return None
        now = self._clock() if now is None else now
        return max(0.0, self.inactivity_timeout_sec
                   - (now - self._last_valid_audio_at))

    def check_inactivity(self, now=None):
        """If the timeout has elapsed since the last valid packet, emit
        exactly one `stream_interrupted` audit event (reason
        `audio_inactivity_timeout`, with current latch/fail-safe state)
        and return True. Otherwise (including before the first valid
        packet) return False. Never alters decision/latch state."""
        with self._lock:
            if self._inactivity_interrupted or self._last_valid_audio_at is None:
                return False
            now = self._clock() if now is None else now
            if now - self._last_valid_audio_at < self.inactivity_timeout_sec:
                return False
            self._inactivity_interrupted = True
            self.emit_audit("stream_interrupted",
                            reason="audio_inactivity_timeout",
                            fail_safe=self._protected_fail_safe)
            return True

    def close(self):
        """Release per-session buffers/decision state (disconnect cleanup).
        Other sessions sharing the engine are untouched."""
        with self._lock:
            self.buf = np.zeros(0, dtype="float32")
            self._raw_buf = np.zeros(0, dtype="float32")
            self.t = 0.0
            self.session = None
            self._last_action = None
            self._last_reason = None
            self._last_protected = False

    def set_sample_rate(self, sample_rate):
        """Input ka sample rate explicitly declare karo (8000 ya 16000) aur reset karo.

        Resampling state bhi clear hota hai, isliye ye session start par,
        audio feed karne se pehle bulao. Invalid rate par koi state
        change nahi hota (pehle validate, phir mutate).
        """
        if sample_rate not in (8000, SR):
            raise ValueError(
                f"unsupported sample_rate {sample_rate!r}: expected 8000 or {SR}")
        with self._lock:
            self.sample_rate = int(sample_rate)
            self.reset()

    def feed(self, chunk, sample_rate=None):
        """Har 1 second ki awaaz (float32) par ek baar bulao.

        sample_rate=None ka matlab hai "session ka configured rate use
        karo" (default 16000, backward compatible). Explicit rate jo
        session ke configured rate se match na kare, reject hota hai -
        sample rate kabhi guess nahi kiya jata.
        """
        with self._lock:
            return self._feed(chunk, sample_rate)

    def _feed(self, chunk, sample_rate=None):
        if sample_rate is not None and (sample_rate not in (8000, SR)
                                        or int(sample_rate) != self.sample_rate):
            raise ValueError(
                f"chunk sample_rate {sample_rate!r} does not match session "
                f"sample_rate {self.sample_rate}: expected {self.sample_rate}")
        t0 = time.perf_counter()

        def _done(out):
            out["latency_ms"] = (time.perf_counter() - t0) * 1000
            return out

        def _no_update(state, reason, invalid=False):
            out = {"t": round(self.t, 2), "speech": False, "state": state,
                   "action": "(no update)", "reason": reason,
                   "protected": self.session.protected if self.session else False}
            if invalid:
                out["invalid_audio"] = True
            return _done(out)

        def _latched(state, reason):
            d = self.session.force_fail_safe(reason)
            self._audit_decision(d)  # fail_safe_triggered + handoff_triggered
            out = {"t": round(self.t, 2), "speech": False, "state": state,
                   "action": d.action.value, "reason": d.reason,
                   "protected": True, "invalid_audio": True, "fail_safe": True}
            return _done(out)

        # ---- Task 3: audio validation BEFORE buffer/model (fail-closed) ----
        # Malformed (unconvertible / non-1D) and non-finite audio can never
        # produce a fabricated prediction: non-finite/malformed latches a
        # permanent fail-safe handoff; empty packets are rejected without a
        # prediction and without advancing the clock. Ordinary finite silence
        # (zeros) is NOT invalid audio and takes the silence path below.
        try:
            chunk = np.asarray(chunk, dtype="float32")
        except (TypeError, ValueError):
            self.emit_audit("invalid_audio", reason="malformed_audio_packet",
                            fail_safe=True)
            return _latched("(invalid audio)",
                            "invalid audio -> human (fail-safe)")
        if chunk.ndim != 1:
            self.emit_audit("invalid_audio", reason="malformed_audio_packet",
                            fail_safe=True)
            return _latched("(invalid audio)",
                            "invalid audio -> human (fail-safe)")
        if len(chunk) == 0:
            self.emit_audit("invalid_audio", reason="empty_audio_packet",
                            fail_safe=False)
            return _no_update("(invalid audio)", "empty audio packet",
                              invalid=True)
        if not bool(np.isfinite(chunk).all()):
            self.emit_audit("invalid_audio", reason="non_finite_audio",
                            fail_safe=True)
            return _latched("(invalid audio)",
                            "invalid audio -> human (fail-safe)")

        # Valid packet (incl. ordinary silence): reset inactivity timer.
        # All rejections above return before this point.
        self._note_valid_audio()

        if self.sample_rate == SR:
            self.t += len(chunk) / SR
            self.buf = np.concatenate([self.buf, chunk])[-self.engine.win:]
        else:
            # 8 kHz input: raw samples ko is session ke apne rolling buffer
            # mein jama karke poori window ek saath 16 kHz par resample
            # karo. Chunk boundaries par raw concatenation preserved rehta
            # hai, isliye koi sample lost/duplicate nahi hota aur
            # interpolation boundary ke dono taraf ke samples dekhta hai.
            self.t += len(chunk) / self.sample_rate
            cap = int(WIN_SEC * self.sample_rate)
            self._raw_buf = np.concatenate([self._raw_buf, chunk])[-cap:]
            self.buf = (resample_torch(self._raw_buf, self.sample_rate, SR)
                        if len(self._raw_buf) else np.zeros(0, dtype="float32"))
        out = {"t": round(self.t, 2), "speech": False}

        silent = float(np.sqrt(np.mean(chunk ** 2))) < SILENCE_RMS if len(chunk) else True
        if len(self.buf) < int(MIN_SEC * SR) or silent:
            # Silence / not-enough-audio: no model call, no fabricated
            # prediction, no distress classification without model evidence.
            out.update(state="(silence)", action="(no update)",
                       protected=self.session.protected)
        else:
            q = None
            try:
                # Task 4 quality gate (only when enabled): poor line for
                # QUALITY_BAD_K consecutive speech updates -> fail-safe latch
                # below, without running the model. Silence never reaches here.
                if self.quality_gate:
                    q = assess_quality(self.buf)
                    self._bad_quality_streak = 0 if q.ok else self._bad_quality_streak + 1
                    if (self._bad_quality_streak >= QUALITY_BAD_K
                            and not self.session.protected):
                        d = self.session.force_fail_safe("audio_quality_low")
                        self._audit_decision(d)  # fail_safe_triggered + handoff_triggered
                        out.update(state="(poor line quality)", action=d.action.value,
                                   reason=d.reason, protected=True, fail_safe=True,
                                   quality=q.as_dict(), quality_gate_triggered=True)
                        return _done(out)
                y = trim_silence(self.buf)
                if len(y) < int(0.3 * SR):
                    y = self.buf
                with self.engine._infer_lock:
                    pooled = self.engine._pooled(y)
                    a = float(np.clip(self.engine.m_arousal.predict(_pick(pooled, self.engine.names["arousal"])[None])[0], -1, 1))
                    v = float(np.clip(self.engine.m_valence.predict(_pick(pooled, self.engine.names["valence"])[None])[0], -1, 1))
                    proba = self.engine.m_state.predict_proba(_pick(pooled, self.engine.names["state"])[None])[0]
                    k = int(proba.argmax())
                    p_d = float(proba[self.engine.d_idx].sum())
                    top_state = self.engine.classes[k]
                    top_conf = float(proba[k])
            except Exception:
                # Internal processing failure BEFORE a decision exists:
                # fail closed with the permanent latch. No exception text
                # leaves this layer (no stack traces/secrets to frontend).
                self.emit_audit("processing_error",
                                reason="internal_processing_error", fail_safe=True)
                return _latched("(processing error)",
                                "processing error -> human (fail-safe)")
            # Invalid model outputs (NaN/out-of-range probs) are latched
            # fail-safe inside CallSession.step.
            d = self.session.step(p_d, top_state, top_conf, a, v)
            self._audit_decision(d, p_distress=p_d, confidence=top_conf)
            out.update(speech=True, arousal=a, valence=v, state=top_state,
                       conf=top_conf, p_distress=p_d,
                       action=d.action.value, reason=d.reason, protected=d.protected,
                       fail_safe=d.fail_safe)
            if q is not None:
                out["quality"] = q.as_dict()
        out["latency_ms"] = (time.perf_counter() - t0) * 1000
        return out


class StreamingEngine:
    def __init__(self, win_sec=WIN_SEC):
        torch.set_num_threads(4)
        res = json.load(open(RESULTS / "wavlm_results.json"))
        self.names = {k: res[f"best_layer_{k}"] for k in ["arousal", "valence", "state"]}
        self.top = max(_layers_needed(n) for n in self.names.values())

        self.fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        self.model = WavLMModel.from_pretrained(MODEL_NAME, use_kernels=False).eval()
        self._truncate_and_verify()

        self.m_arousal = joblib.load(MODELS / "wavlm_arousal.joblib")
        self.m_valence = joblib.load(MODELS / "wavlm_valence.joblib")
        self.m_state = joblib.load(MODELS / "wavlm_state.joblib")
        self.classes = list(self.m_state.classes_)
        self.d_idx = [self.classes.index(c) for c in ("distressed", "resigned")]
        self.cfg = config_from_results(str(RESULTS / "wavlm_results.json"))
        self.win = int(win_sec * SR)
        self._infer_lock = threading.Lock()

        self._pooled(np.random.randn(SR * 3).astype("float32") * 0.1)  # warm-up
        self._default_session = StreamingSession(self)

    def _truncate_and_verify(self):
        orig = self.model.encoder.layers
        g = torch.Generator().manual_seed(0)
        x = torch.randn(1, SR * 2, generator=g) * 0.1
        with torch.inference_mode():
            ref = self.model(x, output_hidden_states=True).hidden_states
            self.model.encoder.layers = orig[: self.top]
            try:
                out = self.model(x, output_hidden_states=True).hidden_states
                ok = len(out) == self.top + 1 and all(
                    torch.allclose(out[i], ref[i], atol=1e-4) for i in range(self.top + 1))
            except Exception:
                ok = False
        if ok:
            print(f"[ok] model {self.top} layers tak chhota kiya (outputs same verify hue)")
        else:
            self.model.encoder.layers = orig
            print("[warn] truncation verify fail, poora model use hoga (thoda slow)")

    def _pooled(self, y):
        inputs = self.fe(y, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            hs = self.model(inputs.input_values, output_hidden_states=True).hidden_states
        return torch.stack([h.mean(dim=1).squeeze(0) for h in hs[: self.top + 1]]).numpy()

    def new_session(self, cfg=None, sample_rate=SR,
                    inactivity_timeout_sec=INACTIVITY_TIMEOUT_SEC, clock=None):
        """Ek nayi independent client/call session banao (shared model, alag state).

        sample_rate explicit input declaration hai: 8000 ya 16000
        (default 16000 = purani behaviour). Kuch aur rate ValueError dega.
        inactivity_timeout_sec/clock Task 3.1 stall detection (injectable
        clock for deterministic tests; defaults: 10 s, monotonic).
        """
        return StreamingSession(self, cfg, sample_rate=sample_rate,
                                inactivity_timeout_sec=inactivity_timeout_sec,
                                clock=clock)

    # ---- Backward compatibility: purana eng.buf/t/session/feed/reset API ----
    @property
    def buf(self):
        return self._default_session.buf

    @buf.setter
    def buf(self, value):
        self._default_session.buf = value

    @property
    def t(self):
        return self._default_session.t

    @t.setter
    def t(self, value):
        self._default_session.t = value

    @property
    def session(self):
        return self._default_session.session

    @session.setter
    def session(self, value):
        self._default_session.session = value

    def reset(self):
        """Nayi call shuru karne par bulao (default/back-compat session)."""
        self._default_session.cfg = self.cfg
        self._default_session.reset()

    def feed(self, chunk, sample_rate=None):
        """Har 1 second ki awaaz (float32) par ek baar bulao (default session).

        Default session 16 kHz par configured hai (backward compatible);
        sample_rate ghoshna karne ke liye pehle session.set_sample_rate()
        ya alag new_session(sample_rate=8000) use karo.
        """
        return self._default_session.feed(chunk, sample_rate=sample_rate)
