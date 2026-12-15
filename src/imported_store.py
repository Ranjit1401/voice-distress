"""Imported-set blind annotation store (separate from the browser store).

Serves the importer output in `data/human_recordings_imported/`:
  audio/<rec_id>.wav        16 kHz mono PCM16, ids `r` + 8 hex (preserved)
  manifest_public.csv       PUBLIC fields only (rec_id, language, ...)
  private_key.csv           speaker/style/source mapping; read server-side
                            ONLY for own-voice exclusion, never returned
  annotations.csv           blind labels for this set (created lazily)
  private_annotator_speakers.csv
                            PRIVATE annotator-pseudonym -> speaker-code
                            mapping (columns: annotator_pseudonym,
                            speaker_code). Never served by any route.
                            Created/maintained out-of-band by the study
                            owners; this module never invents entries.
                            speaker_code may be NOT_IN_DATASET for an
                            annotator whose voice is in no clip.

Own-voice exclusion is fail-closed: a pseudonym with no mapping entry (or a
missing/malformed mapping or private key) is refused by the queue and by
annotation submission, rather than risking an annotator labelling their own
voice. Clips whose speaker is unknown are likewise never queued.
Queue responses expose only the recording id.
"""
import csv
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from src.recording_store import (
    ANNOTATION_FIELDS,
    ANNOTATION_STATES,
    PERCEIVED_DISTRESS,
    RecordingError,
    RecordingStore,
    _CONTROL_RE,
    _new_annotation_id,
    _norm_pseudo,
    _score,
    _valid_pseudonym,
)

IMPORTED_ID_RE = re.compile(r"^r[0-9a-f]{8}$")
_SPEAKER_RE = re.compile(r"^S\d{2}$")
_PRIVATE_FIELDS = ("rec_id", "speaker_code", "language", "sentence_id",
                   "style", "source_file", "duration_s", "qc_flags")
MAPPING_FIELDS = ("annotator_pseudonym", "speaker_code")
# Explicit sentinel: this annotator's voice is in none of the imported clips.
NOT_IN_DATASET = "NOT_IN_DATASET"


class ImportedStore:
    """Blind annotation over the imported set. Reads only; the only file it
    ever writes is its own annotations.csv (header created on first append).
    The manifest, private key, backups, and WAVs are never modified."""

    def __init__(self, base_dir):
        self.base = Path(base_dir)
        self.audio_dir = self.base / "audio"
        self.manifest_path = self.base / "manifest_public.csv"
        self.private_path = self.base / "private_key.csv"
        self.annotations_path = self.base / "annotations.csv"
        self.mapping_path = self.base / "private_annotator_speakers.csv"
        self._lock = threading.RLock()

    # ---------- internal readers (lock held by callers) ----------
    def _manifest_ids(self):
        if not self.manifest_path.exists():
            raise RecordingError("imported_dataset_unavailable")
        with self.manifest_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "rec_id" not in reader.fieldnames:
                raise RecordingError("imported_dataset_unavailable")
            ids, seen = [], set()
            for r in reader:
                rid = (r.get("rec_id") or "").strip()
                if IMPORTED_ID_RE.match(rid) and rid not in seen:
                    seen.add(rid)
                    ids.append(rid)
            return ids

    def _speaker_by_id(self):
        if not self.private_path.exists():
            raise RecordingError("imported_dataset_unavailable")
        with self.private_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "rec_id" not in reader.fieldnames \
                    or "speaker_code" not in reader.fieldnames:
                raise RecordingError("imported_dataset_unavailable")
            out = {}
            for r in reader:
                rid = (r.get("rec_id") or "").strip()
                code = (r.get("speaker_code") or "").strip().upper()
                if IMPORTED_ID_RE.match(rid) and _SPEAKER_RE.match(code):
                    out[rid] = code
            return out

    def _annotator_speakers(self, norm_pseudonym):
        """Speaker codes excluded for this pseudonym (fail-closed).

        An explicit NOT_IN_DATASET entry (and nothing else for that
        pseudonym) means the annotator's voice is in no clip: returns an
        empty exclusion set. Missing file, bad header, unknown pseudonym,
        or a pseudonym mixing NOT_IN_DATASET with speaker codes is refused."""
        if not self.mapping_path.exists():
            raise RecordingError("annotator_mapping_missing")
        with self.mapping_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if list(reader.fieldnames or []) != list(MAPPING_FIELDS):
                raise RecordingError("invalid_annotator_mapping")
            mapping = {}
            for r in reader:
                pseudo = _norm_pseudo(r.get("annotator_pseudonym") or "")
                code = (r.get("speaker_code") or "").strip().upper()
                if not pseudo or not (_SPEAKER_RE.match(code)
                                      or code == NOT_IN_DATASET):
                    raise RecordingError("invalid_annotator_mapping")
                mapping.setdefault(pseudo, set()).add(code)
        codes = mapping.get(norm_pseudonym)
        if not codes:
            raise RecordingError("annotator_mapping_missing")
        if NOT_IN_DATASET in codes:
            if len(codes) > 1:
                raise RecordingError("invalid_annotator_mapping")
            return set()
        return codes

    def _read_annotations(self):
        if not self.annotations_path.exists():
            return []
        with self.annotations_path.open(newline="", encoding="utf-8") as f:
            return [{k: (r.get(k) or "") for k in ANNOTATION_FIELDS}
                    for r in csv.DictReader(f)]

    def _append_annotation(self, row):
        new_file = (not self.annotations_path.exists()
                    or self.annotations_path.stat().st_size == 0)
        with self.annotations_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDS)
            if new_file:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in ANNOTATION_FIELDS})

    def _find(self, recording_id):
        if not isinstance(recording_id, str) \
                or not IMPORTED_ID_RE.match(recording_id):
            return None
        return recording_id if recording_id in set(self._manifest_ids()) else None

    # ---------- queue ----------
    def next_unannotated(self, pseudonym):
        """One uniformly random imported clip not yet annotated by this
        pseudonym and not spoken by them, or None when nothing eligible
        remains. Fail-closed on mapping/private-key problems."""
        with self._lock:
            if not _valid_pseudonym(pseudonym):
                raise RecordingError("invalid_annotator_id")
            target = _norm_pseudo(pseudonym)
            excluded_speakers = self._annotator_speakers(target)
            speakers = self._speaker_by_id()
            done = {r["recording_id"] for r in self._read_annotations()
                    if _norm_pseudo(r["annotator_pseudonym"]) == target}
            eligible = [rid for rid in self._manifest_ids()
                        if rid not in done
                        and speakers.get(rid) is not None
                        and speakers[rid] not in excluded_speakers]
            return secrets.choice(eligible) if eligible else None

    # ---------- audio ----------
    def audio_path_for(self, recording_id):
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            path = self.audio_dir / f"{recording_id}.wav"
            # Traversal-safe: the id regex already forbids separators; also
            # verify the resolved file stays directly inside audio/.
            if path.resolve().parent != self.audio_dir.resolve():
                raise RecordingError("not_found")
            if not path.is_file():
                raise RecordingError("not_found")
            return path

    # ---------- annotations (validation mirrors RecordingStore) ----------
    def add_annotation(self, recording_id, payload):
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            if not isinstance(payload, dict):
                raise RecordingError("invalid_annotation")
            pseudonym = payload.get("annotator_pseudonym")
            if (not isinstance(pseudonym, str)
                    or not _valid_pseudonym(pseudonym)):
                raise RecordingError("invalid_annotator_id")
            # Own-voice guard (fail-closed), enforced at submission too so a
            # directly-posted id cannot bypass the queue exclusion.
            target = _norm_pseudo(pseudonym)
            excluded_speakers = self._annotator_speakers(target)
            speakers = self._speaker_by_id()
            if speakers.get(recording_id) is None \
                    or speakers[recording_id] in excluded_speakers:
                raise RecordingError("own_voice_excluded")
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
            existing_rows = self._read_annotations()
            if any(r["recording_id"] == recording_id
                    and _norm_pseudo(r["annotator_pseudonym"]) == target
                    for r in existing_rows):
                raise RecordingError("duplicate_annotation")
            existing = {r["annotation_id"] for r in existing_rows}
            ann_id = _new_annotation_id()
            while ann_id in existing:
                ann_id = _new_annotation_id()
            row = {
                "annotation_id": ann_id,
                "recording_id": recording_id,
                "annotator_pseudonym": pseudonym,
                "arousal": arousal, "valence": valence,
                "state": state, "perceived_distress": distress,
                "confidence": float(confidence),
                "reason": reason.strip(),
                "annotation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            self._append_annotation(row)
            return RecordingStore._parsed_annotation(row)

    def list_annotations(self, recording_id):
        with self._lock:
            if self._find(recording_id) is None:
                raise RecordingError("not_found")
            return [RecordingStore._parsed_annotation(r)
                    for r in self._read_annotations()
                    if r["recording_id"] == recording_id]
