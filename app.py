"""
Auto-Clip + Subtitles Web App

What it does
- Let a user upload a video file (e.g., an MP4 they exported/downloaded from YouTube Studio).
- Detects the most engaging moments using audio energy + speech density + scene-change density.
- Transcribes speech (if any) with Whisper (faster-whisper backend) and builds subtitles (SRT).
- Auto-crops to 9:16 for TikTok/Reels/Shorts, upscales to 1080x1920, normalizes loudness, and burns subtitles.
- Outputs ready-to-post MP4 clips with download buttons.

How to run (one-time setup)
1) Install FFmpeg (required):
   - macOS (brew):  brew install ffmpeg
   - Windows (choco): choco install ffmpeg
   - Linux (apt):     sudo apt-get update && sudo apt-get install -y ffmpeg

2) Create and activate a virtual env (recommended), then install deps:
   python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\\Scripts\\activate)
   pip install -r requirements.txt

3) Launch:
   streamlit run app.py

Notes
- This app assumes the user provides their own file (no downloading from YouTube here).
- The first run of faster-whisper will download a model (~75–150MB for "base"). You can change MODEL_SIZE below.
- For GPUs with CUDA, set WHISPER_DEVICE="cuda" for significant speed-ups.
"""

import io
import os
import math
import json
import tempfile
import subprocess
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import streamlit as st
import librosa
import srt
from faster_whisper import WhisperModel

# Optional but helps with scene changes
try:
    from scenedetect import detect, ContentDetector, SceneManager
    from scenedetect.video_manager import VideoManager
    from scenedetect.stats_manager import StatsManager
    HAVE_SCENEDETECT = True
except Exception:
    HAVE_SCENEDETECT = False

# ----------------------- CONFIG -----------------------
MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base")  # tiny/base/small/medium/large-v3
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")   # "auto" | "cpu" | "cuda"
TARGET_W, TARGET_H = 1080, 1920                               # 9:16 vertical
DEFAULT_CLIP_SECONDS = 20                                     # target length per clip
MAX_OUTPUT_CLIPS = 3

st.set_page_config(page_title="Auto-Clip + Subtitles", page_icon="🎬", layout="wide")
st.title("🎬 Auto-Clip + Subtitles (TikTok/Reels Ready)")
st.caption("Upload a video, find the most engaging parts, burn subtitles, and export vertical clips.")

# ----------------------- HELPERS -----------------------

def run_ffmpeg(args: List[str]) -> subprocess.CompletedProcess:
    cmd = ["ffmpeg", "-y", *args]
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

@dataclass
class ASRSegment:
    start: float
    end: float
    text: str

@dataclass
class Clip:
    start: float
    end: float
    score: float

# ----------------------- AUDIO / ASR -----------------------

def extract_audio(input_path: str, wav_out: str, sr: int = 16000) -> None:
    run_ffmpeg(["-i", input_path, "-ac", "1", "-ar", str(sr), wav_out])

@st.cache_resource(show_spinner=False)
def load_whisper_model():
    return WhisperModel(MODEL_SIZE, device=WHISPER_DEVICE, compute_type="auto")

@st.cache_data(show_spinner=False)
def transcribe_audio(wav_path: str) -> List[ASRSegment]:
    model = load_whisper_model()
    segments, info = model.transcribe(wav_path, vad_filter=True, vad_parameters=dict(min_silence_duration_ms=200))
    out = []
    for seg in segments:
        out.append(ASRSegment(start=float(seg.start), end=float(seg.end), text=seg.text.strip()))
    return out

# ----------------------- ENGAGEMENT SCORING -----------------------

def zscore(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    mu, sigma = np.mean(x), np.std(x) + 1e-9
    return (x - mu) / sigma


def scene_change_density(video_path: str, window: float = 10.0) -> List[Tuple[float, float, float]]:
    """Return list of (window_start, window_end, density) using PySceneDetect if available, else zeros."""
    if not HAVE_SCENEDETECT:
        return []
    # Build scene list
    video_manager = VideoManager([video_path])
    stats_manager = StatsManager()
    scene_manager = SceneManager(stats_manager)
    scene_manager.add_detector(ContentDetector(threshold=27.0))

    base_timecode = None
    try:
        video_manager.start()
        scene_manager.detect_scenes(video_manager)
        scene_list = scene_manager.get_scene_list()
        cuts = [scene[0].get_seconds() for scene in scene_list]  # start times
    finally:
        video_manager.release()

    # Build rolling density over windows
    if len(cuts) == 0:
        return []
    total_dur = get_media_duration(video_path)
    bins = []
    t = 0.0
    while t < total_dur:
        t2 = min(total_dur, t + window)
        count = sum(1 for c in cuts if t <= c < t2)
        bins.append((t, t2, count / (t2 - t)))
        t = t2
    return bins


def get_media_duration(path: str) -> float:
    # Use ffprobe
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nokey=1:noprint_wrappers=1", path
    ]
    try:
        out = subprocess.check_output(cmd).decode().strip()
        return float(out)
    except Exception:
        return 0.0


def build_engagement_windows(audio_path: str, video_path: str, 
                              win_sec: float = 10.0, hop_sec: float = 5.0,
                              asr: List[ASRSegment] = None) -> List[Clip]:
    y, sr = librosa.load(audio_path, sr=None)
    hop_len = int(hop_sec * sr)
    win_len = int(win_sec * sr)

    energies = []
    speech_secs = []
    starts = []

    # precompute speech mask if ASR available
    speech_timeline = np.zeros(len(y), dtype=np.uint8)
    if asr and len(asr) > 0:
        for seg in asr:
            s = int(max(0, seg.start) * sr)
            e = int(min(len(y)/sr, seg.end) * sr)
            speech_timeline[s:e] = 1

    i = 0
    total = len(y)
    while i + win_len <= total:
        chunk = y[i:i+win_len]
        # audio RMS
        rms = float(np.sqrt(np.mean(chunk**2) + 1e-12))
        energies.append(rms)
        # speech density
        if asr and len(asr) > 0:
            speech_ratio = float(np.mean(speech_timeline[i:i+win_len]))
        else:
            speech_ratio = 0.0
        speech_secs.append(speech_ratio)
        starts.append(i / sr)
        i += hop_len

    energies = np.asarray(energies)
    speech_secs = np.asarray(speech_secs)

    # scene-change density (if available)
    sc_bins = scene_change_density(video_path, window=win_sec) if HAVE_SCENEDETECT else []
    sc_map = {}
    for s, e, d in sc_bins:
        sc_map[(s, e)] = d

    # Map scene density into our starts by nearest window
    sc_list = []
    for s in starts:
        # find sc bin with s inside
        density = 0.0
        for (bs, be), d in [((k[0], k[1]), v) for k, v in sc_map.items()]:
            if bs <= s < be:
                density = d
                break
        sc_list.append(density)
    sc_list = np.asarray(sc_list)

    # Normalize and combine
    e_z = zscore(energies)
    sp_z = zscore(speech_secs)
    sc_z = zscore(sc_list) if len(sc_list) else np.zeros_like(e_z)

    # Weighted sum: tuneable
    score = 0.6 * e_z + 0.3 * sp_z + 0.1 * sc_z

    clips = []
    for idx, s in enumerate(starts):
        clips.append(Clip(start=float(s), end=float(s + win_sec), score=float(score[idx])))

    # Non-maximum suppression to avoid overlapping windows: greedy by score
    clips.sort(key=lambda c: c.score, reverse=True)
    selected = []
    for c in clips:
        if all(c.end <= s.start or c.start >= s.end for s in selected):
            selected.append(c)
        if len(selected) >= 30:  # cap before trimming by user
            break

    return selected

# ----------------------- SUBTITLES -----------------------

def segments_to_srt(segments: List[ASRSegment]) -> str:
    subs = []
    for i, seg in enumerate(segments, 1):
        subs.append(srt.Subtitle(index=i, start=srt.timedelta(seconds=seg.start),
                                 end=srt.timedelta(seconds=seg.end), content=seg.text))
    return srt.compose(subs)


def trim_segments_to_window(segments: List[ASRSegment], start: float, end: float) -> List[ASRSegment]:
    out = []
    for seg in segments:
        if seg.end <= start or seg.start >= end:
            continue
        s = max(seg.start, start)
        e = min(seg.end, end)
        text = seg.text
        out.append(ASRSegment(start=s - start, end=e - start, text=text))
    return out

# ----------------------- VIDEO PROCESSING -----------------------

def build_filters_for_vertical(input_path: str, fontfile: str, fontsize: int, subtitle_path: str = None) -> List[str]:
    """Create ffmpeg -vf filter chain for 9:16 crop/scale + optional subtitles + loudness."""
    # Scale to match height, then center crop to 9:16
    vf = [
        f"scale='-2:{TARGET_H}'",
        f"crop={TARGET_W}:{TARGET_H}",
    ]
    if subtitle_path:
        # Ensure special chars handled; fontfile optional
        sub_filter = f"subtitles='{subtitle_path.replace('\\', '/').replace(':', '\\:')}'"
        if fontfile:
            sub_filter += f":force_style='Fontfile={fontfile.replace('\\', '/').replace(':', '\\:')},Fontsize={fontsize},Outline=1,Shadow=1'"
        vf.append(sub_filter)
    return ["-vf", ",".join(vf)]


def export_clip(input_path: str, out_path: str, start: float, duration: float, subtitle_path: str = None, fontsize: int = 48, fontfile: str = "") -> Tuple[bool, str]:
    vf_args = build_filters_for_vertical(input_path, fontfile, fontsize, subtitle_path)
    args = [
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", input_path,
        *vf_args,
        "-r", "30",
        "-c:v", "h264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
        # loudness normalize
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        out_path,
    ]
    proc = run_ffmpeg(args)
    ok = proc.returncode == 0
    if not ok:
        return False, proc.stderr.decode(errors="ignore")
    return True, out_path

# ----------------------- UI -----------------------

with st.sidebar:
    st.header("Settings")
    target_len = st.slider("Target clip length (seconds)", 5, 60, DEFAULT_CLIP_SECONDS, 1)
    max_clips = st.slider("Max number of clips", 1, 10, MAX_OUTPUT_CLIPS, 1)
    subtitle_on = st.checkbox("Burn subtitles if speech detected", value=True)
    font_size = st.slider("Subtitle font size", 24, 72, 48, 2)
    font_file = st.text_input("Custom font file path (optional)")

uploaded = st.file_uploader("Upload a video file (mp4/mov/mkv)", type=["mp4", "mov", "mkv", "m4v"])  

if uploaded is not None:
    st.success("File received. Processing…")
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, uploaded.name)
        with open(in_path, "wb") as f:
            f.write(uploaded.getbuffer())

        # Extract audio (mono 16k)
        wav_path = os.path.join(tmp, "audio.wav")
        extract_audio(in_path, wav_path, sr=16000)

        # Optional ASR
        with st.spinner("Transcribing (Whisper)… this can take a minute on first run"):
            try:
                segments = transcribe_audio(wav_path)
            except Exception as e:
                segments = []
                st.warning(f"ASR failed or no speech detected: {e}")

        # Engagement windows
        with st.spinner("Finding most engaging moments…"):
            windows = build_engagement_windows(wav_path, in_path, win_sec=float(target_len), hop_sec=max(3.0, target_len/2.0), asr=segments)
            if len(windows) == 0:
                st.error("Could not compute engagement windows. Try a different clip length or confirm the file is valid.")
            else:
                st.success(f"Found {len(windows)} candidate windows. Picking top {max_clips}…")

        # Prepare outputs
        outputs = []
        used = 0
        total_dur = get_media_duration(in_path)
        for w in windows:
            if used >= max_clips:
                break
            start = max(0.0, min(w.start, max(0.0, total_dur - target_len)))
            duration = min(target_len, max(0.1, total_dur - start))

            # Build subtitle file for this window if available
            sub_path = None
            if subtitle_on and len(segments) > 0:
                seg_cut = trim_segments_to_window(segments, start, start + duration)
                if len(seg_cut) > 0:
                    srt_text = segments_to_srt(seg_cut)
                    sub_path = os.path.join(tmp, f"clip_{used+1}.srt")
                    with open(sub_path, "w", encoding="utf-8") as f:
                        f.write(srt_text)

            out_mp4 = os.path.join(tmp, f"clip_{used+1}.mp4")
            ok, msg = export_clip(in_path, out_mp4, start=start, duration=duration, subtitle_path=sub_path, fontsize=font_size, fontfile=font_file)
            if not ok:
                st.error(f"FFmpeg error building clip {used+1}: {msg[:500]}")
                continue

            with open(out_mp4, "rb") as f:
                data = f.read()
            st.subheader(f"Clip {used+1} — {start:.1f}s to {start+duration:.1f}s  (score {w.score:.2f})")
            st.video(data)
            st.download_button(label=f"Download Clip {used+1}", data=data, file_name=f"clip_{used+1}.mp4", mime="video/mp4")

            outputs.append((start, duration, w.score))
            used += 1

        if used == 0:
            st.info("No clips exported. Try adjusting settings or use a video with speech/more motion.")
        else:
            st.success("All done! Your vertical clips are ready for TikTok, Reels, or Shorts.")

# ----------------------- requirements.txt (copy/paste) -----------------------
# Save the following as requirements.txt in the same folder:
#
# streamlit>=1.36
# faster-whisper>=1.0.0
# librosa>=0.10.1
# srt>=3.5.3
# scenedetect>=0.6.2
# numpy>=1.24.0
# torch  # (optional if using CUDA; pip will pick CPU wheels otherwise)
#
# You also need FFmpeg installed on your system.
