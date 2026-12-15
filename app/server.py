"""Demo server: browser se audio (WebSocket) -> StreamingEngine -> live result."""
# ---- Ye lines SABSE PEHLE aani chahiye (torch/numpy import se pehle) ----
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("KMP_BLOCKTIME", "2000")
os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
# --------------------------------------------------------------------------

import asyncio
import json
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataclasses import replace

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.decision_layer import Config
from src.imported_store import ImportedStore
from src.recording_store import MAX_BYTES as RECORDING_MAX_BYTES
from src.recording_store import RecordingError, RecordingStore
from src.streaming import INACTIVITY_TIMEOUT_SEC, StreamingEngine

POOL = ThreadPoolExecutor(max_workers=4, initializer=lambda: torch.set_num_threads(4))
_printed = [False]

app = FastAPI()
eng = StreamingEngine()
_print_lock = threading.Lock()  # sirf pehli baar ki diagnostic print ke liye


def _load_modes():
    # Safety-first is the ONLY mode (finals: "Balanced" removed). Thresholds
    # come from operating_point.json "default (Step 10)" (thr_extreme 0.85,
    # thr_high 0.5908 = the audited call-level config); smoothing/latching are
    # pinned to the deployed defaults smooth_w=3, latch_k=3
    # (operating_point.json itself is a frozen evaluation artifact, never modified).
    try:
        op = json.load(open(ROOT / "results" / "operating_point.json"))
        by_name = {o["name"]: o["config"] for o in op["all"]}
        return {"safety": replace(Config(**by_name["default (Step 10)"]), smooth_w=3, latch_k=3)}
    except Exception as e:
        print("[warn] operating_point.json se modes nahi bane, default config use hoga:", e)
        return {"safety": eng.cfg}  # eng.cfg: thr_high 0.5908, smooth_w=3, latch_k=3


MODES = _load_modes()


def _configured_inactivity_timeout():
    """Task 3.1 stall timeout (seconds since last VALID audio packet).

    Default INACTIVITY_TIMEOUT_SEC (10 s in src/streaming.py); override via
    VOICE_DISTRESS_INACTIVITY_TIMEOUT_SEC. Invalid/non-positive values fall
    back to the default rather than disabling stall detection."""
    try:
        v = float(os.environ.get("VOICE_DISTRESS_INACTIVITY_TIMEOUT_SEC",
                                 INACTIVITY_TIMEOUT_SEC))
    except (TypeError, ValueError):
        return INACTIVITY_TIMEOUT_SEC
    return v if math.isfinite(v) and v > 0 else INACTIVITY_TIMEOUT_SEC


AUDIO_INACTIVITY_TIMEOUT_SEC = _configured_inactivity_timeout()

# Task 4: local human-recording collection store (data/human_recordings/, git-ignored).
RECORDINGS = RecordingStore(ROOT / "data" / "human_recordings")
# Imported-set blind annotation (separate store; see src/imported_store.py).
# Lazy reads only: instantiation writes nothing to the imported folder.
IMPORTED_RECORDINGS = ImportedStore(ROOT / "data" / "human_recordings_imported")


def _validate_start(mode, sample_rate):
    """Fail-closed startup validation (Task 3): no silent substitution.

    Returns the validated int sample rate. Raises ValueError with a fixed,
    safe message (never exception text) before any session state changes."""
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("invalid_mode")
    if (isinstance(sample_rate, bool)
            or not isinstance(sample_rate, (int, float))
            or (isinstance(sample_rate, float) and not math.isfinite(sample_rate))
            or int(sample_rate) != sample_rate
            or int(sample_rate) not in (8000, 16000)):
        raise ValueError("invalid_sample_rate: expected 8000 or 16000")
    return int(sample_rate)


def _start(session, mode, sample_rate=16000):
    # Validate EVERYTHING before mutating any state: a rejected start leaves
    # a previously started session untouched (its clock/config continue).
    # sample_rate absent at the protocol layer defaults to 16000 (existing
    # protocol); an explicitly invalid mode/rate is rejected, never
    # silently substituted with another mode.
    rate = _validate_start(mode, sample_rate)
    session.set_sample_rate(rate)
    session.cfg = MODES[mode]
    session.mode_name = mode
    session.reset()


def _feed(session, chunk):
    torch.set_num_threads(4)   # worker thread ke andar hi set karo
    if not _printed[0]:
        with _print_lock:
            if not _printed[0]:
                print("[info] worker threads:", torch.get_num_threads(),
                      "| KMP_BLOCKTIME =", os.environ.get("KMP_BLOCKTIME"),
                      "| OMP_WAIT_POLICY =", os.environ.get("OMP_WAIT_POLICY"))
                _printed[0] = True
    return session.feed(chunk)


@app.get("/")
def index():
    html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


# ---- Task 4/4.2: recording collection + blind annotation (local demo) ----
# No static mount exists for data/, so audio is served only by recording ID
# below and the private condition key has no route at all. Intended
# conditions are self-directed delivery prompts, not ground truth, and
# annotation responses never contain condition or model predictions.
# Task 4.2: the full manifest listing endpoint was removed; annotators get
# one server-random unlabelled recording ID via /api/annotation-queue.
# `consent=true` is client self-attestation, not cryptographic proof.

def _recording_error_response(e):
    status = {"consent_required": 403, "not_found": 404,
              "recording_exists": 409, "duplicate_annotation": 409,
              "invalid_participant_token": 404,
              "file_too_large": 413}.get(e.code, 400)
    return JSONResponse({"error": e.code}, status_code=status)


@app.post("/api/recordings")
async def create_recording(request: Request, text_id: str = ""):
    # Intended condition + optional participant token travel in HEADERS
    # (never the URL, so they cannot land in access logs). Consent remains
    # a required query flag from the consent-gated UI (self-attestation).
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if int(length) > RECORDING_MAX_BYTES:
                return JSONResponse({"error": "file_too_large"}, status_code=413)
        except ValueError:
            pass
    data = await request.body()
    try:
        row = RECORDINGS.save_recording(
            data, text_id=text_id,
            intended_condition=request.headers.get("x-intended-condition", ""),
            consent=request.query_params.get("consent") == "true",
            participant_token=request.headers.get("x-participant-token") or None)
    except RecordingError as e:
        return _recording_error_response(e)
    return row


@app.get("/api/annotation-queue")
def annotation_queue(request: Request):
    """One server-random recording not yet annotated by this pseudonym.

    Returns ONLY {"recording_id": ...} (or an explicit empty queue).
    Pseudonyms are not authenticated: changing pseudonym can bypass the
    exclusion — a documented demo limitation, not a security boundary."""
    try:
        rid = RECORDINGS.next_unannotated(
            request.headers.get("x-annotator-pseudonym", ""))
    except RecordingError as e:
        return _recording_error_response(e)
    if rid is None:
        return {"recording_id": None, "empty": True}
    return {"recording_id": rid}


@app.get("/api/recordings/{recording_id}/audio")
def recording_audio(recording_id: str):
    try:
        path = RECORDINGS.audio_path_for(recording_id)
    except RecordingError as e:
        return _recording_error_response(e)
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/recordings/{recording_id}/annotations")
async def create_annotation(recording_id: str, request: Request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid_annotation"}, status_code=400)
    try:
        row = RECORDINGS.add_annotation(recording_id, payload)
    except RecordingError as e:
        return _recording_error_response(e)
    return row


# No GET route lists annotations: individual rows (pseudonym, labels, reason)
# are never returned over HTTP. Removed deliberately; the UI only POSTs.


# ---- Imported-set blind annotation (separate namespace/store) ----
# Queue returns ONLY {"recording_id": ...}; own-voice exclusion is enforced
# server-side from the private mapping/key and fails closed. There is no
# route for the imported private key, backups, manifests, or source MP3s,
# and no delete route for imported recordings. Localhost demo only.

@app.get("/api/imported/annotation-queue")
def imported_annotation_queue(request: Request):
    try:
        rid = IMPORTED_RECORDINGS.next_unannotated(
            request.headers.get("x-annotator-pseudonym", ""))
    except RecordingError as e:
        return _recording_error_response(e)
    if rid is None:
        return {"recording_id": None, "empty": True}
    return {"recording_id": rid}


@app.get("/api/imported/recordings/{recording_id}/audio")
def imported_recording_audio(recording_id: str):
    try:
        path = IMPORTED_RECORDINGS.audio_path_for(recording_id)
    except RecordingError as e:
        return _recording_error_response(e)
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/imported/recordings/{recording_id}/annotations")
async def create_imported_annotation(recording_id: str, request: Request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid_annotation"}, status_code=400)
    try:
        row = IMPORTED_RECORDINGS.add_annotation(recording_id, payload)
    except RecordingError as e:
        return _recording_error_response(e)
    return row


# No GET route lists imported-set annotations (removed deliberately, as above).


@app.delete("/api/recordings/{recording_id}")
def delete_recording(recording_id: str):
    try:
        RECORDINGS.delete_recording(recording_id)
    except RecordingError as e:
        return _recording_error_response(e)
    return {"deleted": True, "recording_id": recording_id}


@app.post("/api/participant-recordings/delete")
async def delete_participant_recordings(request: Request):
    """Bulk-delete every recording linked to a participant token.

    The token is a bearer capability (anyone holding it can delete the
    linked recordings — keep it private). Unknown and malformed tokens get
    the identical generic 404; existence is never revealed. Only the
    token's SHA-256 hash is compared server-side."""
    try:
        payload = await request.json()
    except Exception:
        payload = None
    token = payload.get("token") if isinstance(payload, dict) else None
    try:
        deleted = RECORDINGS.delete_by_participant_token(token)
    except RecordingError as e:
        return _recording_error_response(e)
    return {"deleted": True, "recordings_deleted": deleted}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    session = eng.new_session()  # is connection ka apna buffer/call state
    session.inactivity_timeout_sec = AUDIO_INACTIVITY_TIMEOUT_SEC
    loop = asyncio.get_running_loop()
    # Task 3 lifecycle state (per-connection only):
    # - `started` gates audio: nothing is classified before a validated start.
    # - `clean_stop` records an explicit {"type":"stop"} so the disconnect
    #   that follows is a clean end, not an interruption.
    # - Limitation (documented, not worked around): after the socket closes
    #   no final decision can be delivered to the caller, and a UI stop that
    #   simply closes the socket is indistinguishable server-side from a
    #   network drop unless the client sends "stop" first. The interruption
    #   is therefore recorded in the server-side audit log only; no handoff
    #   delivery/completion is claimed (no such integration exists).
    # - Task 3.1: while the socket stays open, the receive below waits only
    #   until the session's inactivity deadline; on expiry the session emits
    #   one stream_interrupted audit event, the client gets a generic
    #   interruption status, and the server then closes/terminates.
    started = False
    clean_stop = False
    ended = False
    saw_audio = False
    inactivity_interrupted = False

    def _protected():
        try:
            return bool(session.session.protected)
        except Exception:
            return False

    def _end_audit():
        nonlocal ended
        if ended:
            return
        ended = True
        if inactivity_interrupted:
            # check_inactivity() already emitted the single
            # stream_interrupted event; just close out the ending.
            session.emit_audit("session_ended",
                               reason="audio_inactivity_timeout")
        elif started and saw_audio and not clean_stop:
            session.emit_audit("stream_interrupted",
                               reason="unexpected_disconnect")
        elif clean_stop:
            session.emit_audit("session_ended", reason="client_stop")
        elif started:
            session.emit_audit("session_ended", reason="disconnect")
        else:
            session.emit_audit("session_ended",
                               reason="disconnect_before_start")

    async def _send(payload):
        await websocket.send_text(json.dumps(payload, default=str))

    try:
        while True:
            try:
                msg = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=session.inactivity_remaining())
            except asyncio.TimeoutError:
                if not session.check_inactivity():
                    continue  # spurious/early wakeup: recompute remaining
                inactivity_interrupted = True
                try:
                    await _send({"type": "stream_interrupted",
                                 "reason": "audio_inactivity_timeout",
                                 "speech": False,
                                 "state": "(stream interrupted)",
                                 "action": "(no update)",
                                 "protected": _protected(),
                                 "t": round(session.t, 2),
                                 "latency_ms": 0.0})
                except Exception:
                    pass
                break
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                try:
                    cmd = json.loads(msg["text"])
                except Exception:
                    session.emit_audit("processing_error",
                                       reason="invalid_start_message")
                    await _send({"error": "invalid_start_message"})
                    continue
                if not isinstance(cmd, dict):
                    session.emit_audit("processing_error",
                                       reason="invalid_start_message")
                    await _send({"error": "invalid_start_message"})
                    continue
                ctype = cmd.get("type")
                if ctype == "start":
                    try:
                        await loop.run_in_executor(
                            POOL, _start, session, cmd.get("mode"),
                            cmd.get("sample_rate", 16000))
                    except ValueError as e:
                        safe = str(e) if str(e) in (
                            "invalid_mode",
                            "invalid_sample_rate: expected 8000 or 16000",
                        ) else "invalid_start_message"
                        session.emit_audit(
                            "processing_error",
                            reason="invalid_mode" if safe == "invalid_mode"
                            else "invalid_sample_rate", fail_safe=False)
                        await _send({"error": safe})
                    except Exception:
                        session.emit_audit("processing_error",
                                           reason="startup_failed")
                        await _send({"error": "startup_failed"})
                    else:
                        started, clean_stop, ended = True, False, False
                        session.emit_audit("session_started",
                                           reason="validated_start")
                elif ctype == "stop":
                    if started:
                        clean_stop = True
                        _end_audit()
                        try:
                            session.reset()
                        except Exception:
                            pass
                        started = False
                else:
                    session.emit_audit("processing_error",
                                       reason="invalid_message")
                    await _send({"error": "invalid_message"})
                continue
            data = msg.get("bytes")
            if not started:
                # Fail-closed: no classification on an unstarted session.
                session.emit_audit("invalid_audio",
                                   reason="audio_before_start")
                await _send({"error": "session_not_started",
                             "invalid_audio": True, "speech": False,
                             "state": "(invalid audio)",
                             "action": "(no update)",
                             "protected": _protected(),
                             "t": round(session.t, 2), "latency_ms": 0.0})
                continue
            if not data or len(data) % 4 != 0 or len(data) > 4 * 16000 * 5:
                # Malformed packet: rejected explicitly (never silently
                # dropped, never a fabricated prediction, clock unchanged).
                session.emit_audit("invalid_audio",
                                   reason="malformed_audio_packet")
                await _send({"speech": False, "state": "(invalid audio)",
                             "action": "(no update)",
                             "reason": "malformed audio packet",
                             "protected": _protected(),
                             "invalid_audio": True,
                             "t": round(session.t, 2), "latency_ms": 0.0})
                continue
            saw_audio = True
            chunk = np.frombuffer(data, dtype="<f4")
            try:
                r = await loop.run_in_executor(POOL, _feed, session, chunk)
            except Exception:
                # Streaming normally fail-safes internally; belt-and-braces:
                # latch here too and never leak exception text to the client.
                session.emit_audit("processing_error",
                                   reason="internal_processing_error",
                                   fail_safe=True)
                try:
                    d = session.session.force_fail_safe(
                        "processing error -> human (fail-safe)")
                    session._audit_decision(d)
                except Exception:
                    pass
                r = {"t": round(session.t, 2), "speech": False,
                     "state": "(processing error)",
                     "action": "handoff_to_human",
                     "reason": "processing error -> human (fail-safe)",
                     "protected": True, "latency_ms": 0.0}
            await _send(r)
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            session.emit_audit("processing_error",
                               reason="unexpected_handler_error",
                               fail_safe=False)
        except Exception:
            pass
    finally:
        # Always: audit the ending (interrupted vs clean), then release this
        # connection's buffers/decision state. Other clients are untouched.
        # Audit runs BEFORE close() so latch_active still reflects the
        # ending state; both steps are individually guarded.
        try:
            _end_audit()
        except Exception:
            pass
        try:
            session.close()
        except Exception:
            pass
        session = None
        if inactivity_interrupted:
            # Status already sent above while the socket was open; now
            # terminate the stalled session (no handoff delivery claimed).
            try:
                await websocket.close()
            except Exception:
                pass


if __name__ == "__main__":
    print("Demo ready: http://127.0.0.1:8000  (Chrome ya Edge mein kholo)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning") 