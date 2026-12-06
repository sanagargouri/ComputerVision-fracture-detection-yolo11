import json
from pathlib import Path
import numpy as np
import cv2
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Détection de fractures", layout="wide")
DOSSIER = Path(__file__).parent

@st.cache_resource
def charger_modele():
    return YOLO(str(DOSSIER / "best.pt"))

@st.cache_data
def charger_annotations():
    chemin = DOSSIER / "annotations.json"
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    commune = max(0, x2 - x1) * max(0, y2 - y1)
    aire_a = (a[2] - a[0]) * (a[3] - a[1])
    aire_b = (b[2] - b[0]) * (b[3] - b[1])
    return commune / (aire_a + aire_b - commune)

modele = charger_modele()
annotations = charger_annotations()

st.title("Détection de fractures du poignet")
st.warning("Outil éducatif : il ne remplace pas l'avis d'un professionnel de santé "
           "et ne doit pas servir à poser un diagnostic.")

seuil = st.slider("Seuil de confiance", 0.10, 0.70, 0.30, 0.05)
fichier = st.file_uploader("Dépose une radiographie (PNG ou JPG)", type=["png", "jpg", "jpeg"])

if fichier is None:
    st.info("Dépose une radiographie pour lancer l'analyse.")
else:
    octets = np.frombuffer(fichier.read(), dtype=np.uint8)
    bgr = cv2.imdecode(octets, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    r = modele.predict(bgr, conf=seuil, verbose=False)[0]
    preds = [(b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes]

    onglet1, onglet2 = st.tabs(["Détection", "Vérité vs modèle"])

    # ---------- Onglet 1 : détection interactive ----------
    with onglet1:
        fig = px.imshow(rgb)
        zooms = []
        for i, ((x1, y1, x2, y2), conf) in enumerate(preds, 1):
            larg, haut = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            pos_h = "gauche" if cx < W / 3 else "droite" if cx > 2 * W / 3 else "centre"
            pos_v = "haut" if cy < H / 3 else "bas" if cy > 2 * H / 3 else "milieu"
            texte = (f"<b>Zone {i}</b><br>Confiance du modèle : {conf:.0%}<br>"
                     f"Taille : {larg:.0f} × {haut:.0f} px<br>"
                     f"Occupe {100 * larg * haut / (W * H):.1f} % de l'image<br>"
                     f"Position : {pos_v}, {pos_h}<br>"
                     f"<i>Zone à examiner, pas un diagnostic</i>")
            fig.add_trace(go.Scatter(
                x=[x1, x2, x2, x1, x1], y=[y1, y1, y2, y2, y1],
                mode="lines", line=dict(color="#4ade80", width=3),
                fill="toself", fillcolor="rgba(74,222,128,0.08)",
                hoveron="fills", text=texte, hoverinfo="text", showlegend=False))
            m = 20
            crop = rgb[max(int(y1) - m, 0):min(int(y2) + m, H), max(int(x1) - m, 0):min(int(x2) + m, W)]
            crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            zooms.append((i, conf, crop))

        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=700, dragmode="pan")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)

        col_img, col_res = st.columns([3, 1])
        with col_img:
            st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
        with col_res:
            st.metric("Détections", len(preds))
            for i, conf, crop in zooms:
                st.image(crop, caption=f"Zone {i} agrandie (confiance {conf:.0%})")

    # ---------- Onglet 2 : vérité (annotateurs) contre modèle ----------
    with onglet2:
        entree = annotations.get(Path(fichier.name).stem)
        if entree is None:
            st.info("Cette radio n'est pas dans le jeu de données : il n'y a pas d'annotation "
                    "à comparer. Dépose une image du dataset avec son nom d'origine.")
        else:
            groupe = entree["groupe"]
            if groupe == "train":
                st.error("Cette radio est dans le groupe **train** : le modèle l'a vue pendant son "
                         "entraînement, la comparaison n'est donc pas un test honnête.")
            else:
                st.success(f"Cette radio est dans le groupe **{groupe}** : le modèle ne l'a pas "
                           "utilisée pour apprendre.")

            vraies = [((xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H)
                      for xc, yc, bw, bh in entree["boites"]]
            trouvees = sum(1 for v in vraies if any(iou(v, p) >= 0.5 for p, _ in preds))
            fausses = sum(1 for p, _ in preds if not any(iou(v, p) >= 0.5 for v in vraies))

            dessin = bgr.copy()
            t = max(2, W // 300)
            for x1, y1, x2, y2 in vraies:
                cv2.rectangle(dessin, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), t)
            for (x1, y1, x2, y2), c in preds:
                cv2.rectangle(dessin, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), t)
                cv2.putText(dessin, f"{c:.2f}", (int(x1), max(int(y1) - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, t / 3, (0, 0, 255), t)

            st.write("**Vert** : annotations des spécialistes. **Rouge** : boîtes du modèle.")
            col_img, col_res = st.columns([3, 1])
            with col_img:
                st.image(cv2.cvtColor(dessin, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_res:
                st.metric("Fractures annotées", len(vraies))
                st.metric("Trouvées par le modèle", f"{trouvees} / {len(vraies)}")
                st.metric("Fausses boîtes", fausses)
                st.caption("Une boîte est comptée comme juste si elle recouvre au moins la moitié "
                           "de la boîte annotée (IoU ≥ 0,5). Change le seuil pour voir l'effet.")
