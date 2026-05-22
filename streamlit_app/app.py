#!/usr/bin/env python3
"""
Violence Detection Streamlit App
Usage: streamlit run app.py
"""

import os
# Must be set before TF import — prevents CUDA hang on machines without a GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys, types, tempfile, time
from pathlib import Path

import streamlit as st
import cv2
import numpy as np

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Violence Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Verdict cards — always explicit foreground so they read on any theme */
.verdict-violence {
    background: #fdecea; border: 2px solid #e74c3c;
    border-radius: 10px; padding: 20px; text-align: center;
    font-size: 1.4rem; font-weight: 700; color: #c0392b;
}
.verdict-nonviolence {
    background: #eafaf1; border: 2px solid #2ecc71;
    border-radius: 10px; padding: 20px; text-align: center;
    font-size: 1.4rem; font-weight: 700; color: #1e8449;
}
/* Probability bars */
.bar-wrap {
    background: #e0e0e0; border-radius: 6px;
    overflow: hidden; height: 24px; margin: 4px 0;
}
.bar-fill {
    height: 24px; line-height: 24px; padding-left: 10px;
    font-size: 0.82rem; font-weight: 600; color: #fff;
}
/* Model badge chips */
.model-badge {
    display: inline-block; background: #f0f2f6;
    border: 1px solid #d0d7de; border-radius: 6px;
    padding: 3px 10px; margin: 3px;
    font-size: 0.8rem; color: #24292f;
}
/* Upload drop-zone placeholder */
.drop-hint {
    background: #f6f8fa; border: 2px dashed #d0d7de;
    border-radius: 12px; padding: 50px; text-align: center;
    color: #57606a; margin-top: 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Lazy TF import — deferred until a model actually needs it ─────────────────
@st.cache_resource(show_spinner=False)
def _get_tf():
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow import keras  # noqa: F401

    # Patch module aliases so h5 files saved with tf_keras / older Keras load correctly
    _fake = types.ModuleType('tf_keras')
    _fake.applications = tf.keras.applications
    sys.modules.setdefault('tf_keras', _fake)

    import tensorflow.keras.applications.imagenet_utils as _iu
    sys.modules.setdefault('imagenet_utils', _iu)

    import tensorflow.keras.applications.resnet50 as _rn
    sys.modules.setdefault('tf_keras.applications.resnet50', _rn)

    # Resolve Functional class and inject into keras.models
    try:
        from tensorflow.python.keras.engine.functional import Functional
    except ImportError:
        Functional = tf.keras.Model

    import tensorflow.keras.models as _km
    if not hasattr(_km, 'Functional'):
        _km.Functional = Functional

    # Build custom_objects covering all standard layers by name
    custom_objects = {'Functional': Functional}
    for _n in dir(tf.keras.layers):
        _o = getattr(tf.keras.layers, _n)
        if isinstance(_o, type):
            custom_objects[_n] = _o

    return tf, custom_objects


# ── Per-model lazy loader — only called when that model is selected ───────────
@st.cache_resource(show_spinner=False)
def _load_keras_model(h5_path: str):
    tf, custom_objects = _get_tf()
    return tf.keras.models.load_model(h5_path, custom_objects=custom_objects, compile=False)

@st.cache_resource(show_spinner=False)
def _load_yolo(pt_path: str):
    from ultralytics import YOLO
    return YOLO(pt_path)


# ── Model registry — scan the models/ folder once at startup ─────────────────
MODELS_DIR = Path(__file__).parent / 'models'

def _scan_models():
    """Return ordered dict: display_name -> {'type': 'keras'|'yolo', 'path': str}"""
    registry = {}
    for display, folder in [
        ('Custom CNN',  'custom_cnn'),
        ('MobileNetV2', 'mobilenet_v2'),
        ('ResNet50',    'resnet50'),
        ('CNN-LSTM',    'cnn_lstm'),
    ]:
        d = MODELS_DIR / folder
        if not d.exists():
            continue
        pb = d / 'saved_model.pb'
        h5s = sorted(d.glob('*.h5'))
        if pb.exists():
            registry[display] = {'type': 'keras', 'path': str(d), 'seq': display == 'CNN-LSTM'}
        elif h5s:
            registry[display] = {'type': 'keras', 'path': str(h5s[0]), 'seq': display == 'CNN-LSTM'}

    yolo = MODELS_DIR / 'yolov8nano_final.pt'
    if yolo.exists():
        registry['YOLOv8-nano'] = {'type': 'yolo', 'path': str(yolo), 'seq': False}

    return registry

MODEL_REGISTRY = _scan_models()

# ── Config ────────────────────────────────────────────────────────────────────
_cfg_path = MODELS_DIR / 'config.json'
if _cfg_path.exists():
    import json
    with open(_cfg_path) as _f:
        _cfg = json.load(_f)
    CLASS_NAMES = _cfg['class_names']
    IMG_H, IMG_W = _cfg['img_size']
    SEQ_LEN      = _cfg['seq_len']
    NUM_CLASSES  = _cfg['num_classes']
else:
    CLASS_NAMES = ['NonViolence', 'Violence']
    IMG_H, IMG_W, SEQ_LEN, NUM_CLASSES = 224, 224, 20, 2


# ── Inference helpers ─────────────────────────────────────────────────────────
def _frames(video_path, n=SEQ_LEN):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs  = np.linspace(0, total - 1, n, dtype=int)
    out   = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (IMG_W, IMG_H))
        else:
            frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        out.append(frame)
    cap.release()
    return np.array(out, np.float32) / 255.0


def _predict(model_name, video_path):
    info  = MODEL_REGISTRY[model_name]
    clip  = _frames(video_path)
    mid   = clip[len(clip) // 2]
    t0    = time.time()

    if info['type'] == 'yolo':
        model  = _load_yolo(info['path'])
        # YOLO requires uint8 [0-255], not float32 [0-1]
        mid_u8 = (mid * 255).astype(np.uint8)
        res    = model.predict(mid_u8, imgsz=IMG_W, verbose=False)
        probs  = res[0].probs.data.cpu().numpy()
    else:
        model = _load_keras_model(info['path'])
        inp   = np.expand_dims(clip if info['seq'] else mid, 0)
        probs = model.predict(inp, verbose=0)[0]

    idx = int(np.argmax(probs))
    return {
        'class':      CLASS_NAMES[idx],
        'confidence': float(probs[idx]),
        'probs':      {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
        'time':       time.time() - t0,
        'clip':       clip,
    }


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════
st.title("🔍 Violence Detection")
st.caption("Select a model, upload a video, get instant results.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Model")
    if not MODEL_REGISTRY:
        st.error("No models found in `models/`")
        st.stop()

    selected = st.selectbox(
        "Select architecture",
        list(MODEL_REGISTRY.keys()),
        help="Model loads on first use then stays cached.",
    )

    info = MODEL_REGISTRY[selected]
    st.markdown(f"""
    <div class='model-badge'>{info['type'].upper()}</div>
    <div class='model-badge'>{'Sequence (20 frames)' if info['seq'] else 'Single frame'}</div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Options")
    threshold   = st.slider("Violence threshold", 0.0, 1.0, 0.5, 0.05)
    show_frames = st.checkbox("Show extracted frames", True)
    show_chart  = st.checkbox("Show probability bars", True)

    st.markdown("---")
    st.markdown("### All available models")
    for name in MODEL_REGISTRY:
        icon = "✅" if name == selected else "○"
        st.markdown(f"{icon} {name}")

# ── Main area ─────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a video clip (.mp4, .avi, .mov)",
    type=['mp4', 'avi', 'mov'],
    label_visibility="collapsed",
)

if uploaded is None:
    st.markdown("""
    <div class='drop-hint'>
      <div style='font-size:3rem'>🎬</div>
      <div style='font-size:1.1rem;margin-top:10px;font-weight:600;'>
        Drop a video file above to analyse it
      </div>
      <div style='font-size:0.85rem;margin-top:8px;'>Supported: .mp4 · .avi · .mov</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Save upload to a proper temp file
suffix = Path(uploaded.name).suffix
tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
try:
    with os.fdopen(tmp_fd, 'wb') as f:
        f.write(uploaded.getbuffer())

    col_video, col_result = st.columns([1, 1], gap="large")

    with col_video:
        st.markdown("**Preview**")
        st.video(tmp_path)

    with col_result:
        st.markdown(f"**Running {selected}…**")
        with st.spinner(f"Loading {selected} and running inference…"):
            try:
                result = _predict(selected, tmp_path)
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.stop()

        cls  = result['class']
        conf = result['confidence']

        # Verdict
        if cls == 'Violence':
            st.markdown(f"<div class='verdict-violence'>🚨 VIOLENCE — {conf:.1%}</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='verdict-nonviolence'>✅ NON-VIOLENCE — {conf:.1%}</div>",
                        unsafe_allow_html=True)

        st.caption(f"Inference time: {result['time']:.2f}s")

        if show_chart:
            st.markdown("**Class probabilities**")
            for cls_name, prob in result['probs'].items():
                color = '#e74c3c' if cls_name == 'Violence' else '#2ecc71'
                pct   = prob * 100
                st.markdown(f"""
                <div style='margin-bottom:6px;'>
                  <div style='color:#c9d1d9;font-size:0.82rem;margin-bottom:2px;'>
                    {cls_name} — {prob:.1%}
                  </div>
                  <div class='bar-wrap'>
                    <div class='bar-fill' style='width:{pct:.1f}%;background:{color};'></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # Extracted frames
    if show_frames:
        st.markdown("---")
        st.markdown("**Extracted frames (uniform sample)**")
        clip   = result['clip']
        n_show = min(10, len(clip))
        step   = max(1, len(clip) // n_show)
        fcols  = st.columns(n_show)
        for i, col in enumerate(fcols):
            fidx = min(i * step, len(clip) - 1)
            col.image(np.clip(clip[fidx], 0, 1),
                      caption=f"#{fidx}", use_container_width=True)

finally:
    try:
        os.unlink(tmp_path)
    except OSError:
        pass
