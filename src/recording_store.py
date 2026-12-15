"""Human recording/annotation store (Task 4): data collection only.

Layout under `data/human_recordings/` (all git-ignored via .gitignore `data/*`):
  audio/<recording_id>.wav        immutable 16 kHz mono PCM16 WAV
  recording_manifest.csv          PUBLIC fields only (no intended condition)
  annotations.csv                 blind human labels, keyed by recording_id
  private_condition_key.csv       intended condition ONLY here; never served

Recording IDs are random (`rec_` + 16 hex). Originals are written with
exclusive create (`xb`) and never overwritten. Labels are stored separately
from audio and never contain model predictions. Intended conditions are
self-directed/elicited delivery prompts, NOT objective ground truth.
"""
import csv
import hashlib
import io
import re
import secrets
import struct
import threading
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

# Extensible matched-text registry: add pairs here without schema changes.
TEXTS = {
    "matched_fine_01": "I am fine. Don't worry about me. Everything is under control.",
}
CONDITIONS = ("calm_delivery", "stressed_delivery")
ANNOTATION_STATES = ("calm", "stressed", "angry", "evasive", "distressed",
                     "resigned", "cooperative", "uncertain")
PERCEIVED_DISTRESS = ("yes", "no", "uncertain")

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # PCM16
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 30.0
MAX_BYTES = 5_000_000

MANIFEST_FIELDS = ("recording_id", "audio_path", "sample_rate", "duration_sec",
                   "text_id", "consent_status", "created_at_utc")
PRIVATE_FIELDS = ("recording_id", "text_id", "intended_condition",
                  "participant_token_hash")
ANNOTATION_FIELDS = ("annotation_id", "recording_id", "annotator_pseudonym",
                     "arousal", "valence", "state", "perceived_distress",
                     "confidence", "reason", "annotation_timestamp_utc")

_ID_RE = re.compile(r"^rec_[0-9a-f]{16}$")
_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")  # secrets.token_hex(16): 128-bit
_PSEUDONYM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class RecordingError(ValueError):
    """Validation/store failure carrying a stable machine-readable code."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _utcnow():
    return datetime.now(timezone.utc).isoformat()


def _new_recording_id():
    return "rec_" + uuid.uuid4().hex[:16]


def _new_annotation_id():
    return "ann_" + uuid.uuid4().hex[:12]


def _hash_participant_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _norm_pseudo(pseudonym):
    return pseudonym.strip().lower() if isinstance(pseudonym, str) else ""


def _valid_pseudonym(pseudonym):
    return (isinstance(pseudonym, str)
            and bool(_PSEUDONYM_RE.match(pseudonym))
            and not (pseudonym.isdigit() and len(pseudonym) >= 7))


def validate_wav(data):
    """Validate 16 kHz mono PCM16 WAV bytes; return duration seconds.

    Rejects empty/corrupt/non-WAV data, wrong rate/channels/width,
    out-of-range durations, and all-silent recordings."""
    if not data:
        raise RecordingError("empty_recording")
    if len(data) > MAX_BYTES:
        raise RecordingError("file_too_large")
    try:
        with wave.open(io.BytesIO(bytes(data)), "rb") as wf:
            if wf.getnchannels() != CHANNELS:
                raise RecordingError("unsupported_channels")
            if wf.getsampwidth() != SAMPLE_WIDTH:
                raise RecordingError("unsupported_sample_width")
            if wf.getframerate() != SAMPLE_RATE:
                raise RecordingError("unsupported_sample_rate")
            if wf.getcomptype() != "NONE":
                raise RecordingError("unsupported_encoding")
            nframes = wf.getnframes()
            if nframes <= 0:
                raise RecordingError("empty_recording")
            duration = nframes / SAMPLE_RATE
            if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
                raise RecordingError("invalid_duration")
            raw = wf.readframes(nframes)
    except RecordingError:
        raise
    except (wave.Error, EOFError, struct.error):
        raise RecordingError("invalid_wav") from None
    if len(raw) != nframes * SAMPLE_WIDTH * CHANNELS:
        raise RecordingError("corrupt_wav")
    if not any(raw):
        raise RecordingError("silent_recording")
    return duration


def _score(payload, key, state):
    v = payload.get(key)
    if v is None:
        if state == "uncertain":
            return ""
        raise RecordingError(f"invalid_{key}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RecordingError(f"invalid_{key}")
    v = float(v)
    if v != v or v in (float("inf"), float("-inf")) or not -1.0 <= v <= 1.0:
        raise RecordingError(f"invalid_{key}")
    return v


class RecordingStore:
    def __init__(self, base_dir, id_factory=None, annotation_id_factory=None):
        self.base = Path(base_dir)
        self.audio_dir = self.base / "audio"
        self.manifest_path = self.base / "recording_manifest.csv"
        self.annotations_path = self.base / "annotations.csv"
        self.private_path = self.base / "private_condition_key.csv"
        self._id_factory = id_factory or _new_recording_id
        self._annotation_id_factory = annotation_id_factory or _new_annotation_id
        self._lock = threading.RLock()
        self.ensure_layout()

    # ---------- layout / csv helpers (lock held by callers) ----------
    def ensure_layout(self):
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        for path, fields in ((self.manifest_path, MANIFEST_FIELDS),
                             (self.annotations_path, ANNOTATION_FIELDS),
                             (self.private_path, PRIVATE_FIELDS)):
            if not path.exists() or path.stat().st_size == 0:
                with path.open("w", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=fields).writeheader()
                continue
            # Migrate older headers (e.g. private key before the Task 4.2
            # participant_token_hash column was added) without dropping rows.
            with path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if list(header) != list(fields):
                self._rewrite(path, fields, self._read(path, fields))

    def _read(self, path, fields):
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as f:
            rows = []
            for r in csv.DictReader(f):
                rows.append({k: (r.get(k) or "") for k in fields})
            return rows

    def _append(self, path, fields, row):
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in fields})

    def _rewrite(self, path, fields, rows):
        tmp = path.with_suffix(".tmp.csv")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})
        tmp.replace(path)

    def _manifest_rows(self):
        return self._read(self.manifest_path, MANIFEST_FIELDS)

    def _find(self, recording_id):
        if not isinstance(recording_id, str) or not _ID_RE.match(recording_id):
            return None
        for r in self._manifest_rows():
            if r["recording_id"] == recording_id:
                return r
        return None

    # ---------- recordings ----------
    def save_recording(self, data, *, text_id, intended_condition, consent,
                       recording_id=None, participant_token=None):
        """Save one recording. If `participant_token` is None, mint a new
        128-bit token, persist only its SHA-256 hash (private key file), and
        return the plaintext token once in the result (`participant_token`)
        for display to the participant. If supplied, validate its format,
        link this recording to the same participant hash, and do NOT return
        the token again. The token is a bearer capability: anyone holding it
        can delete all linked recordings (see delete_by_participant_token)."""
        with self._lock:
            if consent is not True and consent not in ("true", "granted"):
                raise RecordingError("consent_required")
            if text_id not in TEXTS:
                raise RecordingError("unknown_text_id")
            if intended_condition not in CONDITIONS:
                raise RecordingError("invalid_condition")
            issued_token = None
            if participant_token is None:
                issued_token = secrets.token_hex(16)
                token_hash = _hash_participant_token(issued_token)
            elif isinstance(participant_token, str) and _TOKEN_RE.match(participant_token):
                token_hash = _hash_participant_token(participant_token)
            else:
                raise RecordingError("invalid_participant_token")
            duration = validate_wav(data)
            rid = recording_id or self._id_factory()
            if not isinstance(rid, str) or not _ID_RE.match(rid):
                raise RecordingError("invalid_recording_id")
            path = self.audio_dir / f"{rid}.wav"
            try:
                with path.open("xb") as f:  # exclusive: never overwrite
                    f.write(bytes(data))
            except FileExistsError:
                raise RecordingError("recording_exists") from None
            row = {
                "recording_id": rid,
                "audio_path": f"data/human_recordings/audio/{rid}.wav",
                "sample_rate": SAMPLE_RATE,
                "duration_sec": round(duration, 3),
                "text_id": text_id,
                "consent_status": "granted",
                "created_at_utc": _utcnow(),
            }
            try:
                self._append(self.manifest_path, MANIFEST_FIELDS, row)
                self._append(self.private_path, PRIVATE_FIELDS, {
                    "recording_id": rid, "text_id": text_id,
                    "intended_condition": intended_condition,
                    "participant_token_hash": token_hash})
            except Exception:
                path.unlink(missing_ok=True)
                raise
            result = dict(row)
            if issued_token is not None:
                result["participant_token"] = issued_token  # shown once only
            return result

    def list_recordings(self):
        """Internal manifest projection (not exposed by any endpoint after
        Task 4.2): never includes intended condition or token data."""
        with self._lock:
            return [{k: r[k] for k in MANIFEST_FIELDS}
                    for r in self._manifest_rows()]

    def next_unannotated(self, pseudonym):
        """Server-side blind queue: one uniformly random recording not yet
        annotated by this (normalized) pseudonym, or None when the queue is
        empty for them. Pseudonyms are unauthenticated: changing pseudonym
        can bypass this exclusion (documented demo limitation)."""
        with self._lock:
            if not _valid_pseudonym(pseudonym):
                raise RecordingError("invalid_annotator_id")
            target = _norm_pseudo(pseudonym)
            done = {r["recording_id"] for r in
                    self._read(self.annotations_path, ANNOTATION_FIELDS)
                    if _norm_pseudo(r["annotator_pseudonym"]) == target}
            eligible = [r["recording_id"] for r in self._manifest_rows()
                        if r["recording_id"] not in done]
            return secrets.choice(eligible) if eligible else None

    def audio_path_for(self, recording_id):
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            return self.audio_dir / f"{recording_id}.wav"

    # ---------- annotations ----------
    def add_annotation(self, recording_id, payload):
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            if not isinstance(payload, dict):
                raise RecordingError("invalid_annotation")
            pseudonym = payload.get("annotator_pseudonym")
            if (not isinstance(pseudonym, str)
                    or not _PSEUDONYM_RE.match(pseudonym)
                    or (pseudonym.isdigit() and len(pseudonym) >= 7)):
                raise RecordingError("invalid_annotator_id")
            state = payload.get("state")
            if state not in ANNOTATION_STATES:
                raise RecordingError("invalid_state")
            distress = payload.get("perceived_distress")
            if distress not in PERCEIVED_DISTRESS:
                raise RecordingError("invalid_perceived_distress")
            confidence = payload.get("confidence")
            if (isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or confidence != confidence
                    or confidence in (float("inf"), float("-inf"))
                    or not 0.0 <= float(confidence) <= 1.0):
                raise RecordingError("invalid_confidence")
            reason = payload.get("reason") or ""
            if (not isinstance(reason, str) or len(reason) > 280
                    or _CONTROL_RE.search(reason)):
                raise RecordingError("invalid_reason")
            arousal = _score(payload, "arousal", state)
            valence = _score(payload, "valence", state)
            # Duplicate guard + write are atomic under self._lock (held for
            # the whole method): concurrent submissions cannot both pass.
            existing_rows = self._read(self.annotations_path, ANNOTATION_FIELDS)
            target = _norm_pseudo(pseudonym)
            if any(r["recording_id"] == recording_id
                   and _norm_pseudo(r["annotator_pseudonym"]) == target
                   for r in existing_rows):
                raise RecordingError("duplicate_annotation")
            existing = {r["annotation_id"] for r in existing_rows}
            ann_id = self._annotation_id_factory()
            while ann_id in existing:
                ann_id = self._annotation_id_factory()
            row = {
                "annotation_id": ann_id,
                "recording_id": recording_id,
                "annotator_pseudonym": pseudonym,
                "arousal": arousal, "valence": valence,
                "state": state, "perceived_distress": distress,
                "confidence": float(confidence),
                "reason": reason.strip(),
                "annotation_timestamp_utc": _utcnow(),
            }
            self._append(self.annotations_path, ANNOTATION_FIELDS, row)
            return self._parsed_annotation(row)

    @staticmethod
    def _parsed_annotation(row):
        out = dict(row)
        for k in ("arousal", "valence", "confidence"):
            v = row.get(k, "")
            out[k] = None if v == "" else float(v)
        return out

    def list_annotations(self, recording_id):
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            return [self._parsed_annotation(r) for r in
                    self._read(self.annotations_path, ANNOTATION_FIELDS)
                    if r["recording_id"] == recording_id]

    # ---------- deletion (participant-initiated) ----------
    def _delete_locked(self, recording_id):
        self._rewrite(self.manifest_path, MANIFEST_FIELDS,
                      [r for r in self._manifest_rows()
                       if r["recording_id"] != recording_id])
        self._rewrite(self.private_path, PRIVATE_FIELDS,
                      [r for r in self._read(self.private_path, PRIVATE_FIELDS)
                       if r["recording_id"] != recording_id])
        self._rewrite(self.annotations_path, ANNOTATION_FIELDS,
                      [r for r in self._read(self.annotations_path, ANNOTATION_FIELDS)
                       if r["recording_id"] != recording_id])
        (self.audio_dir / f"{recording_id}.wav").unlink(missing_ok=True)
        return True

    def delete_recording(self, recording_id):
        """Remove audio + manifest + private-key + annotation rows."""
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            return self._delete_locked(recording_id)

    def delete_by_participant_token(self, token):
        """Delete every recording linked to this participant token.

        Only the token's SHA-256 hash is compared (never stored plaintext).
        Malformed and unknown tokens raise the identical generic
        `invalid_participant_token` error so existence is not revealed.
        The token is a bearer capability: anyone holding it can delete the
        linked recordings — keep it private. Returns recordings deleted."""
        with self._lock:
            if not isinstance(token, str) or not _TOKEN_RE.match(token):
                raise RecordingError("invalid_participant_token")
            token_hash = _hash_participant_token(token)
            ids = [r["recording_id"] for r in
                   self._read(self.private_path, PRIVATE_FIELDS)
                   if r.get("participant_token_hash") == token_hash]
            if not ids:
                raise RecordingError("invalid_participant_token")
            deleted = 0
            for rid in ids:
                if self._find(rid) is not None:
                    self._delete_locked(rid)
                    deleted += 1
            return deleted
