import base64
from pathlib import Path
import streamlit as st

# ===== UBAH DI SINI =====
JUDUL = "lany, for you"
# Opsional: link YouTube, contoh ["https://youtu.be/xxxx"]
LINK_VIDEO = []
# ========================

BASE = Path(__file__).parent
st.set_page_config(page_title=JUDUL, page_icon="💿", layout="centered")


def svg(body, box="0 0 100 100"):
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">{body}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(s.encode()).decode()


STAR = "50,4 62,36 96,38 69,60 79,94 50,74 21,94 31,60 4,38 38,36"
bintang = svg(f'<polygon points="{STAR}" fill="#3F6391" stroke="#fff" stroke-width="7" stroke-linejoin="round"/>'
              f'<polygon points="{STAR}" fill="none" stroke="#C9DAF0" stroke-width="1.5" stroke-dasharray="3 3" '
              'transform="translate(9 9) scale(.82)"/>')

kotak = "".join(
    f'<rect x="{x}" y="{y}" width="9" height="9" fill="{("#fff", "#9aa6b8", "#d5dce8", "#6f7d95")[(x * 3 + y) // 10 % 4]}"/>'
    for x in range(0, 100, 10) for y in range(0, 100, 10))
disco = svg(f'<clipPath id="c"><circle cx="50" cy="50" r="47"/></clipPath><g clip-path="url(#c)">{kotak}</g>')

bola8 = svg('<circle cx="50" cy="50" r="47" fill="#0d0f14"/><ellipse cx="34" cy="26" rx="14" ry="8" fill="#fff" opacity=".35"/>'
            '<circle cx="52" cy="52" r="22" fill="#fff"/><text x="52" y="63" font-size="32" font-family="Arial" '
            'font-weight="bold" text-anchor="middle">8</text>')

vinyl = svg('<circle cx="50" cy="50" r="48" fill="#0b0c10"/>'
            + "".join(f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="#333846" stroke-width=".8"/>' for r in range(22, 47, 4))
            + '<circle cx="50" cy="50" r="17" fill="#3D66FF"/><circle cx="50" cy="50" r="2.5" fill="#fff"/>')

mawar = svg('<circle cx="50" cy="50" r="44" fill="#A8142F" stroke="#fff" stroke-width="5"/>'
            '<path d="M50 50c6-8 16 2 6 9-12 9-27-6-16-19 12-15 40-5 35 17-5 24-45 30-57 5C7 36 34 8 67 19" '
            'fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round"/>')

gitar = svg('<g transform="rotate(35 50 100)" stroke="#fff" stroke-width="3">'
            '<rect x="45" y="20" width="10" height="100" fill="#222"/><path d="M43 4h16l-3 24H45z" fill="#eee"/>'
            '<path d="M30 105c12 0 10 14 20 14s10-18 24-12c0 20-10 22-6 40 6 30-12 42-30 40-22-2-26-22-18-40 6-14-2-28 10-42z" fill="#111"/>'
            '<path d="M42 130h18l4 40-18 6z" fill="#fff"/></g>', "-30 0 160 200")

ubur = svg('<path d="M10 55C10 -8 90 -8 90 55Q70 45 50 56Q30 45 10 55z" fill="#BFD7F5" stroke="#fff" stroke-width="3"/>'
           + "".join(f'<path d="M{x} 55q-12 20 0 40t0 45" fill="none" stroke="#BFD7F5" stroke-width="3"/>' for x in (24, 38, 52, 66, 78)),
           "0 0 100 145")

# Stiker tambahan
P = 'stroke="#fff" stroke-width="4" stroke-linejoin="round"'
hati = svg(f'<path d="M50 88C-20 45 18-8 50 27C82-8 120 45 50 88z" fill="#E8175D" {P}/>')
petir = svg(f'<path d="M58 3L18 57h24L34 97l46-60H54L70 3z" fill="#D81E3A" {P}/>')
not_musik = svg('<g fill="#111" stroke="#fff" stroke-width="3"><path d="M32 72V18l52-10v54h-7V24l-38 8v40z"/>'
                '<ellipse cx="26" cy="75" rx="15" ry="11"/><ellipse cx="71" cy="65" rx="15" ry="11"/></g>')
beruang = svg(f'<g fill="#8B6245" {P}><circle cx="27" cy="20" r="13"/><circle cx="73" cy="20" r="13"/>'
              '<ellipse cx="50" cy="73" rx="29" ry="24"/><circle cx="50" cy="38" r="28"/></g>'
              '<ellipse cx="50" cy="47" rx="13" ry="10" fill="#D7B899"/><g fill="#111"><circle cx="40" cy="34" r="3.5"/>'
              '<circle cx="60" cy="34" r="3.5"/><ellipse cx="50" cy="43" rx="5" ry="3.5"/></g>')
kamera = svg(f'<g fill="#2547A8" {P}><path d="M30 28l7-13h26l7 13z"/><rect x="5" y="27" width="90" height="60" rx="8"/></g>'
             '<circle cx="50" cy="57" r="22" fill="#fff"/><circle cx="50" cy="57" r="15" fill="#10193A"/>'
             '<circle cx="44" cy="51" r="4" fill="#fff"/>')
balon = svg(f'<ellipse cx="50" cy="48" rx="36" ry="44" fill="#3D66FF" {P}/><path d="M50 92l-6 9h12z" fill="#3D66FF"/>'
            '<path d="M50 101q-15 18 0 30t-3 28" fill="none" stroke="#fff" stroke-width="2"/>'
            '<ellipse cx="36" cy="30" rx="8" ry="14" fill="#fff" opacity=".45"/>', "0 0 100 165")
kupu = svg(f'<g fill="#9DBBF0" {P}><path d="M50 50C30 0-8 12 8 44q10 16 42 6z"/><path d="M50 50C70 0 108 12 92 44q-10 16-42 6z"/>'
           '<path d="M50 52C10 52 12 98 34 88q14-10 16-36z"/><path d="M50 52c40 0 38 46 16 36q-14-10-16-36z"/></g>'
           '<rect x="47" y="30" width="6" height="52" rx="3" fill="#16244F"/>')
planet = svg(f'<circle cx="50" cy="50" r="26" fill="#C9A26B" {P}/>'
             '<ellipse cx="50" cy="52" rx="47" ry="13" fill="none" stroke="#F1DDB3" stroke-width="6" transform="rotate(-18 50 50)"/>')
kaset = svg(f'<rect x="4" y="18" width="92" height="64" rx="7" fill="#16244F" {P}/><rect x="14" y="27" width="72" height="34" fill="#F4F6FB"/>'
            '<g fill="#16244F"><circle cx="33" cy="44" r="9"/><circle cx="67" cy="44" r="9"/></g><path d="M25 82l7-15h36l7 15z" fill="#E8175D"/>')
kilau = svg('<path d="M50 2Q56 44 98 50Q56 56 50 98Q44 56 2 50Q44 44 50 2z" fill="#fff"/>')

# (gambar, posisi, lebar px, putaran)
STIKER = [
    (disco, "top:60px;left:2%", 130, 0),
    (bintang, "top:38%;left:4%", 90, -14),
    (bintang, "top:50%;left:9%", 65, 18),
    (mawar, "bottom:4%;left:3%", 105, -8),
    (gitar, "top:60px;right:3%", 120, 0),
    (bola8, "top:40%;right:6%", 85, 10),
    (ubur, "top:57%;right:2%", 90, 8),
    (vinyl, "bottom:-30px;right:4%", 160, 0),
    (hati, "top:24%;left:10%", 62, -12),
    (kamera, "top:27%;left:1%", 100, -9),
    (beruang, "top:62%;left:8%", 100, 6),
    (not_musik, "top:74%;left:2%", 70, -6),
    (kupu, "top:86%;left:12%", 75, 14),
    (kilau, "top:18%;left:14%", 34, 0),
    (kilau, "top:68%;left:16%", 26, 0),
    (balon, "top:18%;right:2%", 75, 7),
    (hati, "top:33%;right:13%", 45, 15),
    (planet, "top:25%;right:9%", 80, 0),
    (bintang, "top:49%;right:11%", 58, 20),
    (petir, "top:75%;right:12%", 62, 12),
    (kaset, "top:77%;right:2%", 95, -10),
    (kilau, "top:13%;right:13%", 30, 0),
    (kilau, "top:68%;right:14%", 38, 0),
]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Jost:wght@300;500;700&family=Caveat:wght@600&display=swap');
.stApp{background:linear-gradient(170deg,#7F9CC0 0%,#3D5C91 45%,#1B2F63 100%) fixed}
header[data-testid="stHeader"]{background:transparent}
.stApp h1,.stApp p,.stApp button{font-family:'Jost',sans-serif}
.judul{text-align:center;font:700 clamp(2.6rem,9vw,4.6rem)/1.1 'Jost',sans-serif;letter-spacing:.12em;
 background:#0E0F14;color:#fff;padding:.35em .2em;transform:rotate(-2deg);box-shadow:8px 8px 0 #E8175D;margin-bottom:1.5rem}
.stiker{position:fixed;pointer-events:none;filter:drop-shadow(3px 5px 4px #0006);z-index:0}
[data-testid="stVideo"]{border:10px solid #fff;border-bottom-width:34px;background:#000;box-shadow:0 12px 28px #0007}
.label{font:600 1.7rem 'Caveat',cursive;text-align:center;background:#3D66FF;color:#fff;width:fit-content;
 margin:1.8rem auto .6rem;padding:0 1.2rem;transform:rotate(-2deg)}
.foto{width:100%;border:8px solid #fff;box-shadow:0 10px 22px #0007}
@media(max-width:1100px){.stiker{width:52px!important;opacity:.85}}
@keyframes melayang{50%{translate:0 -16px}}
@keyframes goyang{0%,100%{rotate:-9deg}50%{rotate:9deg}}
@keyframes putar{to{rotate:360deg}}
@keyframes denyut{50%{scale:1.18}}
@media(max-width:700px){.stiker{width:36px!important;opacity:.7}}
@media(prefers-reduced-motion:reduce){.stiker{animation:none!important}}
</style>""", unsafe_allow_html=True)

def gerak(g, i):
    if g == vinyl:
        return "putar 7s linear"
    if g in (hati, kilau):
        return f"denyut {1.4 + i % 3 * .4}s ease-in-out"
    nama = "goyang" if i % 2 else "melayang"
    return f"{nama} {2.6 + i % 4 * .6}s ease-in-out"


st.markdown("".join(
    f'<img class="stiker" alt="" src="{g}" style="{p};width:{w}px;transform:rotate({r}deg);'
    f'animation:{gerak(g, i)} -{i * .37:.2f}s infinite">'
    for i, (g, p, w, r) in enumerate(STIKER)), unsafe_allow_html=True)
st.markdown(f'<div class="judul">{JUDUL}</div>', unsafe_allow_html=True)

# Kolase (ganti/tambah gambar di folder assets)
foto = sorted((BASE / "assets").glob("*.jpg"))
if foto:
    for i, (kolom, f) in enumerate(zip(st.columns(len(foto)), foto)):
        data = base64.b64encode(f.read_bytes()).decode()
        kolom.markdown(f'<img class="foto" alt="kolase {i+1}" src="data:image/jpeg;base64,{data}" '
                       f'style="transform:rotate({(-3, 2, -1)[i % 3]}deg)">', unsafe_allow_html=True)

# Video: semua file di folder videos, urut sesuai nama
video = sorted(f for f in (BASE / "videos").iterdir() if f.suffix.lower() in {".mp4", ".webm", ".mov"})
semua = [(f.stem.replace("_", " "), str(f)) for f in video]
semua += [(f"video {len(video) + i}", url) for i, url in enumerate(LINK_VIDEO, 1)]

if not semua:
    st.info("Belum ada video. Masukkan file .mp4 ke folder videos, atau isi LINK_VIDEO di app.py.")
for nama, sumber in semua:
    if nama.strip().lower() == "vanny":
        nama = "from rizal with love"
    st.markdown(f'<div class="label">{nama}</div>', unsafe_allow_html=True)
    st.video(sumber)
