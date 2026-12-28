"""Casting inspection station: Streamlit UI for the defect detector.

Run: streamlit run app.py
"""
import base64
import hashlib
import html
import io
import random
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from model_utils import load_checkpoint, get_device
from predict import predict_image

CHECKPOINT = "models/best_model.pt"
# Demo images: the full test set when the dataset is present, else the small samples/ folder in the repo
SAMPLE_DIR = next((d for d in (Path("data/casting_data/casting_data/test"), Path("samples")) if d.exists()), None)

st.set_page_config(page_title="Casting Inspection", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@600;700&display=swap');
:root { --ink:#1E2932; --steel:#4C5D6A; --line:#C5CED6; --pass:#2D7A4C; --reject:#B42318; --amber:#C27A12; }
html, body, .stApp, .stMarkdown, button, input { font-family:'IBM Plex Sans', system-ui, sans-serif; }
.stApp { background:radial-gradient(1200px 500px at 70% -10%, #F4F6F8 0%, #E6EAED 60%) fixed; }
.block-container { padding-top:4.2rem; max-width:1180px; }

/* raised keycap buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > button {
  border-radius:12px; border:1px solid #AEB9C2; font-weight:600; color:var(--ink);
  background:linear-gradient(#FFFFFF,#E4E9ED); box-shadow:0 4px 0 #AEB9C2, 0 8px 14px rgba(30,41,50,.15);
  transition:transform .08s, box-shadow .08s; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] > button:hover { border-color:var(--amber); color:var(--ink); }
.stButton > button:active, .stDownloadButton > button:active { transform:translateY(3px); box-shadow:0 1px 0 #AEB9C2; }
[data-testid="stPopover"] > button { background:linear-gradient(#2B3A46,#1E2932); color:#fff; border-color:#111A21;
  box-shadow:0 4px 0 #0E151B, 0 8px 14px rgba(30,41,50,.3); }
[data-testid="stPopover"] > button:hover { color:#fff; }
[data-testid="stFileUploaderDropzone"] { border:2px dashed #9AA8B3; border-radius:14px; background:#F5F7F9;
  box-shadow:inset 0 3px 8px rgba(30,41,50,.12); }

.brand { display:flex; align-items:center; gap:.9rem; }
.logo { width:48px; height:48px; border-radius:14px; display:grid; place-items:center; color:#fff; font-size:1.5rem;
        background:linear-gradient(145deg,#3A4D5C,#1E2932); box-shadow:0 4px 0 #0E151B, 0 10px 16px rgba(30,41,50,.3); }
.brand h1 { font-family:'IBM Plex Sans Condensed','Arial Narrow',sans-serif; font-weight:700; font-size:2.3rem;
            line-height:1.15; color:var(--ink); margin:0; padding:0; }
.brand p { margin:0; color:var(--steel); font-size:.95rem; }

/* summary */
.tally { display:grid; grid-template-columns:repeat(5,1fr); gap:1rem; margin:1.6rem 0 1.4rem; }
.tally div { background:linear-gradient(145deg,#fff,#EDF0F3); border-radius:14px; padding:.9rem 1.2rem;
             box-shadow:0 1px 0 #fff inset, 0 12px 22px -12px rgba(30,41,50,.35), 0 2px 4px rgba(30,41,50,.08); }
.tally span { display:block; font-size:.82rem; color:var(--steel); }
.tally strong { font-family:'IBM Plex Sans Condensed',sans-serif; font-size:2.2rem; color:var(--ink); text-shadow:0 2px 0 rgba(255,255,255,.9); }
.tally .r strong { color:var(--reject); } .tally .p strong { color:var(--pass); } .tally .v strong { color:var(--amber); }

/* part ticket */
.ticket { display:grid; grid-template-columns:230px 230px 1fr; gap:1.4rem; align-items:center; margin-bottom:1.4rem;
          padding:1.2rem 1.4rem; border-radius:16px; border-left:7px solid var(--c);
          background:linear-gradient(145deg,#fff,#EDF0F3);
          box-shadow:0 1px 0 #fff inset, 0 20px 30px -16px rgba(30,41,50,.45), 0 3px 6px rgba(30,41,50,.1);
          transition:transform .2s; }
.ticket:hover { transform:translateY(-4px); }
.ticket.pass { --c:var(--pass); } .ticket.reject { --c:var(--reject); } .ticket.review { --c:var(--amber); }
.shot { perspective:600px; }
.shot figure { margin:0; }
.shot img { display:block; width:100%; border-radius:10px; transform:perspective(700px) rotateY(var(--ry)) rotateX(4deg);
            box-shadow:16px 18px 26px -10px rgba(0,0,0,.5); transition:transform .35s; }
.shot.a { --ry:-9deg; } .shot.b { --ry:9deg; }
.ticket:hover .shot img { transform:perspective(700px) rotateY(0) rotateX(0); }
.shot figcaption { margin-top:.9rem; font-size:.8rem; color:var(--steel); text-align:center; }
.partname { color:var(--steel); font-size:.85rem; word-break:break-all; margin-bottom:.7rem; }
.stamp { display:inline-block; padding:.4rem 1.3rem; border-radius:10px; color:#fff; font-weight:700; font-size:1.4rem;
         font-family:'IBM Plex Sans Condensed',sans-serif; }
.stamp.pass { background:linear-gradient(#3C9A63,#2D7A4C); box-shadow:0 5px 0 #1D5334, 0 10px 14px rgba(45,122,76,.35); }
.stamp.reject { background:linear-gradient(#D6402F,#B42318); box-shadow:0 5px 0 #7E160D, 0 10px 14px rgba(180,35,24,.35); }
.stamp.review { background:linear-gradient(#E0A030,#C27A12); box-shadow:0 5px 0 #86520A, 0 10px 14px rgba(194,122,18,.35); }
.meter .fill.review { background:linear-gradient(#E8B04C,#C27A12); }
.meter .band { position:absolute; top:0; bottom:0; background:rgba(194,122,18,.30); }
.meter { position:relative; height:16px; background:#D5DCE2; border-radius:8px; margin:1.6rem 0 .5rem;
         box-shadow:inset 0 3px 5px rgba(30,41,50,.3); }
.meter .fill { height:100%; border-radius:8px; }
.meter .fill.pass { background:linear-gradient(#49B077,#2D7A4C); } .meter .fill.reject { background:linear-gradient(#E65443,#B42318); }
.meter .thr { position:absolute; top:-7px; width:3px; height:30px; background:var(--amber); border-radius:2px; box-shadow:0 2px 4px rgba(0,0,0,.3); }
.meterlabel { display:flex; justify-content:space-between; font-size:.82rem; color:var(--steel); }
.note { font-size:.88rem; color:var(--steel); margin-top:.7rem; }

/* empty state: tilted scanner */
.hero { display:grid; grid-template-columns:300px 1fr; gap:2.5rem; align-items:center; margin:1.8rem 0 1rem; padding:1.8rem 2rem;
        border-radius:20px; background:linear-gradient(145deg,#fff,#EAEEF1);
        box-shadow:0 1px 0 #fff inset, 0 26px 40px -22px rgba(30,41,50,.5); }
.scene { perspective:800px; width:260px; height:260px; position:relative; }
.rotor { position:absolute; inset:0; transform-style:preserve-3d; transform:rotateX(55deg) rotateZ(0deg); animation:spin 16s linear infinite; }
.ring { position:absolute; border-radius:50%; border:9px solid #B9C3CB; background:radial-gradient(#EDF0F3,#C9D1D8);
        box-shadow:0 6px 0 #8E9BA6, 0 14px 22px rgba(0,0,0,.25); }
.ring.r1 { inset:0; transform:translateZ(0); } .ring.r2 { inset:34px; transform:translateZ(14px); border-color:#9CA9B4; }
.ring.r3 { inset:72px; transform:translateZ(28px); border-color:#7F8E9A; background:#2A353F; } .ring.r4 { inset:104px; transform:translateZ(40px); border-color:#B9C3CB; background:#E9EDF0; }
.flaw { position:absolute; width:16px; height:16px; border-radius:50%; background:#B42318; left:48px; top:70px; transform:translateZ(16px);
        box-shadow:0 0 0 5px rgba(180,35,24,.25); }
.beam { position:absolute; left:-10px; right:-10px; top:0; height:3px; background:var(--amber); border-radius:2px;
        box-shadow:0 0 14px 4px rgba(194,122,18,.55); animation:scan 3.2s ease-in-out infinite alternate; }
@keyframes spin { to { transform:rotateX(55deg) rotateZ(360deg); } }
@keyframes scan { from { top:8%; } to { top:92%; } }
.hero h2 { font-family:'IBM Plex Sans Condensed',sans-serif; font-size:2rem; color:var(--ink); margin:0 0 .4rem; padding:0; }
.hero p { color:var(--steel); margin:0 0 1rem; max-width:55ch; }
.steps { display:flex; gap:.8rem; flex-wrap:wrap; }
.steps span { background:#fff; border:1px solid var(--line); border-radius:10px; padding:.45rem .8rem; font-size:.88rem; color:var(--ink);
              box-shadow:0 3px 0 var(--line); }
@media (prefers-reduced-motion:reduce) { .rotor, .beam { animation:none; } }
@media (max-width:860px) { .hero, .ticket { grid-template-columns:1fr; } .tally { grid-template-columns:repeat(2,1fr); } .scene { margin:auto; } }

/* ---------- motion ---------- */
@property --num { syntax:'<integer>'; initial-value:0; inherits:false; }
.cnt { --num:var(--n); counter-reset:num var(--num); animation:count 1.3s cubic-bezier(.2,.8,.2,1) .15s both; }
.cnt::after { content:counter(num); }
@keyframes count { from { --num:0; } }
@keyframes rise { from { opacity:0; transform:translateY(26px) scale(.98); } }
@keyframes turn { to { transform:rotate(360deg); } }
@keyframes float { 50% { transform:translateY(-4px); } }
.brand { animation:rise .6s both; }
.logo { animation:float 4s ease-in-out infinite; }
.logo span { display:inline-block; animation:turn 14s linear infinite; }
.tally div { animation:rise .6s cubic-bezier(.2,.8,.2,1) both; }
.tally div:nth-child(2) { animation-delay:.08s; } .tally div:nth-child(3) { animation-delay:.16s; }
.tally div:nth-child(4) { animation-delay:.24s; } .tally div:nth-child(5) { animation-delay:.32s; }
.ticket { animation:rise .7s cubic-bezier(.2,.8,.2,1) calc(var(--i,0) * .12s) both; }
.frame { position:relative; }
.shot.b .frame img { animation:reveal 1s cubic-bezier(.6,0,.2,1) calc(var(--i,0) * .12s + .45s) both; }
@keyframes reveal { from { clip-path:inset(0 100% 0 0); filter:saturate(.2) brightness(.8); } }
.shot.b .frame::after { content:""; position:absolute; top:0; bottom:0; width:3px; border-radius:2px; background:var(--amber);
  box-shadow:0 0 14px 5px rgba(194,122,18,.6); pointer-events:none;
  animation:beam 1s cubic-bezier(.6,0,.2,1) calc(var(--i,0) * .12s + .45s) both; }
@keyframes beam { from { left:0; opacity:1; } 90% { opacity:1; } to { left:100%; opacity:0; } }
.stamp { position:relative; animation:slam .55s cubic-bezier(.2,.9,.3,1.3) calc(var(--i,0) * .12s + 1.25s) both; }
@keyframes slam { from { opacity:0; transform:scale(2.6) rotate(-10deg); } 60% { opacity:1; transform:scale(.92) rotate(2deg); } }
.stamp.reject::after, .stamp.review::after { content:""; position:absolute; inset:0; border-radius:10px; border:2px solid var(--reject);
  animation:ring 2s ease-out calc(var(--i,0) * .12s + 1.9s) infinite; }
.stamp.review::after { border-color:var(--amber); }
@keyframes ring { from { transform:scale(1); opacity:.9; } to { transform:scale(1.35,1.7); opacity:0; } }
.meter .fill { width:var(--w); animation:grow 1.1s cubic-bezier(.2,.8,.2,1) calc(var(--i,0) * .12s + .5s) both; }
@keyframes grow { from { width:0; } }
.meter .thr { animation:drop .5s cubic-bezier(.3,1.6,.5,1) calc(var(--i,0) * .12s + .9s) both; }
@keyframes drop { from { opacity:0; transform:translateY(-14px); } }
.note { animation:rise .6s calc(var(--i,0) * .12s + 1.5s) both; }
.hero { animation:rise .7s both; }
.steps span { animation:rise .6s both; }
.steps span:nth-child(2) { animation-delay:.12s; } .steps span:nth-child(3) { animation-delay:.24s; }
.scanning { position:relative; overflow:hidden; display:flex; flex-direction:column; gap:.5rem; padding:1.2rem 1.5rem; margin:1rem 0;
  border-radius:16px; background:linear-gradient(145deg,#fff,#EDF0F3);
  box-shadow:0 1px 0 #fff inset, 0 18px 28px -16px rgba(30,41,50,.45); }
.scanning b { font-family:'IBM Plex Sans Condensed',sans-serif; font-size:1.3rem; color:var(--ink); }
.scanning span { color:var(--steel); font-size:.88rem; word-break:break-all; }
.scanning .sweep { position:absolute; top:0; bottom:0; width:90px; animation:sweep 1.2s linear infinite;
  background:linear-gradient(90deg,transparent,rgba(194,122,18,.35),transparent); }
@keyframes sweep { from { left:-90px; } to { left:100%; } }
.prog { height:8px; background:#D5DCE2; border-radius:4px; overflow:hidden; box-shadow:inset 0 2px 4px rgba(30,41,50,.3); }
.prog i { display:block; height:100%; background:linear-gradient(#E8B04C,#C27A12); transition:width .3s; }
@media (prefers-reduced-motion:reduce) {
  .brand, .logo, .logo span, .tally div, .ticket, .frame img, .frame::after, .stamp, .stamp::after,
  .meter .fill, .meter .thr, .note, .hero, .steps span, .cnt { animation:none !important; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    device = get_device()
    model, class_names = load_checkpoint(CHECKPOINT, device)
    return model, class_names, device


def to_b64(img, size=360):
    buf = io.BytesIO()
    ImageOps.fit(img.convert("RGB"), (size, size)).save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def cnt(n):
    """Number that counts up when it appears (pure CSS)."""
    return f'<span class="cnt" style="--n:{int(n)}"></span>'


def analyse(data, model, class_names, device):
    cache = st.session_state.setdefault("results_cache", {})
    key = hashlib.md5(data).hexdigest()
    if key not in cache:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        r = predict_image(model, class_names, image, device)
        cache[key] = (to_b64(image), to_b64(r["overlay"]), r["defect_probability"])
    return cache[key]


def load_samples():
    picks = []
    for folder in ("def_front", "ok_front"):
        files = list((SAMPLE_DIR / folder).glob("*"))
        picks += random.sample(files, min(3, len(files)))
    random.shuffle(picks)
    st.session_state["samples"] = [str(p) for p in picks]


if not Path(CHECKPOINT).exists():
    st.error(f"No trained model found at `{CHECKPOINT}`. Copy best_model.pt into the models folder, then reload.")
    st.stop()

model, class_names, device = get_model()
has_samples = SAMPLE_DIR is not None

# Sidebar
with st.sidebar:
    st.subheader("Inspection settings")
    review_from, reject_at = st.slider(
        "Decision band", 0.05, 0.95, (0.20, 0.80), 0.05,
        help="Below the left handle a part passes. At or above the right handle it is rejected. "
             "In between the AI is unsure, so the part goes to a human inspector.")
    only_rejects = st.toggle("Show only parts that need attention", value=False)
    if has_samples:
        st.subheader("Demo parts")
        if st.button("Load 6 random test parts", key="side_load"):
            load_samples()
        if st.session_state.get("samples") and st.button("Clear demo parts"):
            st.session_state["samples"] = []
    st.caption(f"Running on {str(device).upper()}")

# Header with the AI info popover
left, right = st.columns([5, 1.4], vertical_alignment="center")
left.markdown("""
<div class="brand"><div class="logo"><span>⚙</span></div>
<div><h1>Casting inspection</h1><p>AI quality check for pump impeller castings</p></div></div>
""", unsafe_allow_html=True)
with right.popover("🤖 How this AI works"):
    st.markdown("""
### What this platform does
It looks at a photo of a cast metal part and decides whether it is **good** or **defective**,
then shows *where* it found the problem.

**How a part is checked**
1. **You add a photo.** Top-view images of impeller castings work best.
2. **The AI examines it.** An EfficientNet-B0 neural network, trained on about 6,600 labelled
   casting photos, scores how likely the part is to be defective.
3. **A heatmap explains the decision.** Red areas show what influenced the result (Grad-CAM).
4. **You get a verdict.** Clearly good parts **Pass**, clearly defective parts are **Rejected**, and
   parts the AI is unsure about are flagged for a human to **Review**. You set the band in the sidebar.

**What it finds:** blow holes, cracks, burrs and shrinkage defects.

**How accurate:** 99.58% accuracy, 99.34% defect recall and 100% defect precision on 715
parts it had never seen (ROC-AUC 0.9999).

**Good to know:** it was trained on one type of part, so it is not built for other products.
Use it to support inspectors, not replace them.
""")

uploads = st.file_uploader("Add part photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
parts = [(f.name, f.getvalue()) for f in uploads or []]
parts += [(Path(p).name, Path(p).read_bytes()) for p in st.session_state.get("samples", [])]

if not parts:
    st.markdown("""
<div class="hero">
  <div class="scene"><div class="rotor">
    <div class="ring r1"></div><div class="ring r2"></div><div class="ring r3"></div><div class="ring r4"></div>
    <div class="flaw"></div></div><div class="beam"></div></div>
  <div><h2>Check a casting in seconds</h2>
  <p>Drop one or more part photos above. The AI inspects each one and marks the area that drove its decision.</p>
  <div class="steps"><span>1. Add photos</span><span>2. AI inspects</span><span>3. See pass or reject</span></div></div>
</div>
""", unsafe_allow_html=True)
    if has_samples:
        st.button("Try with 6 random test parts", key="main_load", on_click=load_samples)
    st.stop()

results = []
slot = st.empty()
for k, (name, data) in enumerate(parts):
    slot.markdown(f"""<div class="scanning"><div class="sweep"></div><b>Inspecting part {k + 1} of {len(parts)}</b>
<span>{html.escape(name)}</span><div class="prog"><i style="width:{100 * k / len(parts):.0f}%"></i></div></div>""",
                  unsafe_allow_html=True)
    photo, heat, p = analyse(data, model, class_names, device)
    status = "reject" if p >= reject_at else ("review" if p >= review_from else "pass")
    results.append({"name": name, "photo": photo, "heat": heat, "p": p, "status": status})
slot.empty()

n_rej = sum(r["status"] == "reject" for r in results)
n_rev = sum(r["status"] == "review" for r in results)
n_pass = len(results) - n_rej - n_rev
st.markdown(f"""
<div class="tally">
  <div><span>Inspected</span><strong>{cnt(len(results))}</strong></div>
  <div class="p"><span>Passed</span><strong>{cnt(n_pass)}</strong></div>
  <div class="v"><span>Needs review</span><strong>{cnt(n_rev)}</strong></div>
  <div class="r"><span>Rejected</span><strong>{cnt(n_rej)}</strong></div>
  <div><span>Pass rate</span><strong>{cnt(round(100 * n_pass / len(results)))}%</strong></div>
</div>
""", unsafe_allow_html=True)

WORD = {"pass": "Pass", "review": "Review", "reject": "Reject"}
NOTE = {"pass": "No defect found. Clear to ship.",
        "review": "The AI is unsure. Send this part to a human inspector.",
        "reject": "Defect likely. Scrap it or send for a manual check."}

shown = 0
for r in sorted(results, key=lambda r: -r["p"]):
    if only_rejects and r["status"] == "pass":
        continue
    cls = r["status"]
    whole, frac = f"{r['p'] * 100:.1f}".split(".")
    st.markdown(f"""
<div class="ticket {cls}" style="--i:{shown}">
  <div class="shot a"><figure><div class="frame"><img src="data:image/jpeg;base64,{r['photo']}"></div><figcaption>Photo</figcaption></figure></div>
  <div class="shot b"><figure><div class="frame"><img src="data:image/jpeg;base64,{r['heat']}"></div><figcaption>Heatmap: red marks the suspect area</figcaption></figure></div>
  <div>
    <div class="partname">{html.escape(r['name'])}</div>
    <span class="stamp {cls}">{WORD[cls]}</span>
    <div class="meter"><div class="band" style="left:{review_from * 100:.1f}%;width:{(reject_at - review_from) * 100:.1f}%"></div>
      <div class="fill {cls}" style="--w:{r['p'] * 100:.1f}%"></div>
      <div class="thr" style="left:{reject_at * 100:.1f}%"></div></div>
    <div class="meterlabel"><span>Defect probability {cnt(whole)}.{frac}%</span><span>Review from {review_from:.0%}, reject at {reject_at:.0%}</span></div>
    <div class="note">{NOTE[cls]}</div>
  </div>
</div>
""", unsafe_allow_html=True)
    shown += 1

st.subheader("Inspection log")
log = pd.DataFrame([{"Part": r["name"], "Result": WORD[r["status"]],
                     "Defect probability": round(r["p"], 4)} for r in results])
st.dataframe(log, hide_index=True)
st.download_button("Download log as CSV", log.to_csv(index=False).encode(),
                   file_name="inspection_log.csv", mime="text/csv")
