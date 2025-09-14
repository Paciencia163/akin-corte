import streamlit as st
import cv2
import numpy as np
from PIL import Image
from streamlit_cropper import st_cropper
from streamlit_image_comparison import image_comparison
import io
import pandas as pd

st.set_page_config(page_title="🦟 Diagnóstico de Malária", layout="wide")

# ------------------- FUNÇÕES -------------------

def crop_circle(image: np.ndarray):
    """Recorta a região circular (microscópio) e remove fundo preto."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scale = 0.4
    small = cv2.resize(gray, None, fx=scale, fy=scale)
    small_blur = cv2.medianBlur(small, 5)

    circles = cv2.HoughCircles(
        small_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=small.shape[0]//2,
        param1=50,
        param2=30,
        minRadius=int(small.shape[0]//4),
        maxRadius=int(small.shape[0]//2)
    )

    if circles is not None:
        circles = np.uint16(np.around(circles / scale))
        x, y, r = circles[0][0]

        mask = np.zeros_like(gray)
        cv2.circle(mask, (x, y), r, 255, -1)

        result = cv2.bitwise_and(image, image, mask=mask)
        bg = np.ones_like(image, dtype=np.uint8) * 255
        masked = np.where(result == 0, bg, result)

        return masked[y-r:y+r, x-r:x+r]
    return None


def enhance_contrast(image: np.ndarray):
    """Ajusta contraste com CLAHE no canal L (LAB)."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
    return enhanced


def process_image(image: np.ndarray):
    """Detecta parasitas em uma imagem de sangue."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_parasites = []
    min_area = 50
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * (area / (perimeter ** 2))
                if 0.5 < circularity <= 1.0:
                    detected_parasites.append(contour)

    output_image = image.copy()
    cv2.drawContours(output_image, detected_parasites, -1, (0, 255, 0), 2)

    total_area = image.shape[0] * image.shape[1]
    infected_area = sum(cv2.contourArea(c) for c in detected_parasites)
    perc_infected = (infected_area / total_area) * 100

    return output_image, len(detected_parasites), perc_infected


def calcular_metricas(count: int, perc_infected: float):
    """Converte contagem em diferentes métricas clínicas simuladas."""
    plasmodium_mm3 = count * 500
    plasmodium_ul_1 = count * 40
    plasmodium_ul_2 = (count * 8000) / 100

    if perc_infected < 1:
        nivel = "Baixa Infecção"
    elif perc_infected < 5:
        nivel = "Moderada Infecção"
    else:
        nivel = "Grave Infecção"

    return plasmodium_mm3, plasmodium_ul_1, plasmodium_ul_2, nivel


# ------------------- INTERFACE -------------------

st.title("🦟 Diagnóstico de Malária por Imagem")

uploaded_file = st.file_uploader("Carregue uma imagem da amostra de sangue", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    tabs = st.tabs(["📷 Original", "✂️ Recorte", "🔬 Resultado", "📊 Relatório", "🆚 Comparação"])

    with tabs[0]:
        st.image(image_np, caption="Imagem Carregada", width=400)

    with tabs[1]:
        circled = crop_circle(image_np)
        if circled is None:
            st.error("⚠️ Não foi possível detectar o círculo do microscópio. Tente outra imagem.")
        else:
            enhanced = enhance_contrast(circled)
            st.image(enhanced, caption="Recorte Circular com Contraste Melhorado", width=400)

            crop_option = st.radio(
                "Deseja analisar o círculo inteiro ou recortar manualmente?",
                ["Usar o círculo inteiro", "Fazer recorte manual dentro do círculo"]
            )

            if crop_option == "Usar o círculo inteiro":
                roi = enhanced
            else:
                cropped = st_cropper(Image.fromarray(enhanced), realtime_update=True, box_color='#FF0000')
                roi = np.array(cropped)

            st.session_state["roi"] = roi

    with tabs[2]:
        if "roi" in st.session_state and st.button("🔬 Processar Amostra"):
            with st.spinner("Analisando imagem..."):
                output_image, count, perc_infected = process_image(st.session_state["roi"])
                plasmodium_mm3, plasmodium_ul_1, plasmodium_ul_2, nivel = calcular_metricas(count, perc_infected)

            st.image(output_image, caption=f"Parasitas Detectados: {count}", width=400)

            col1, col2, col3 = st.columns(3)
            col1.metric("Contagem", f"{count}")
            col2.metric("Área Infectada (%)", f"{perc_infected:.2f}%")
            col3.metric("Classificação", nivel)

            st.session_state["relatorio"] = {
                "Plasmódios detectados": count,
                "Plasmódios por mm³": plasmodium_mm3,
                "Plasmódios por µL (F1)": plasmodium_ul_1,
                "Plasmódios por µL (F2)": round(plasmodium_ul_2, 2),
                "Área infectada (%)": round(perc_infected, 2),
                "Classificação": nivel
            }
            st.session_state["output_img"] = output_image
            st.session_state["original_crop"] = st.session_state["roi"]

    with tabs[3]:
        if "relatorio" in st.session_state:
            st.write("### 📑 Relatório do Exame")
            df = pd.DataFrame([st.session_state["relatorio"]])
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Baixar Relatório CSV", data=csv,
                               file_name="relatorio_malaria.csv", mime="text/csv")

            if "output_img" in st.session_state:
                img_pil = Image.fromarray(st.session_state["output_img"])
                buf = io.BytesIO()
                img_pil.save(buf, format="PNG")
                st.download_button("⬇️ Baixar Imagem Processada",
                                   data=buf.getvalue(),
                                   file_name="resultado_malaria.png",
                                   mime="image/png")

    with tabs[4]:
        if "output_img" in st.session_state and "original_crop" in st.session_state:
            st.write("### 🆚 Comparação Antes x Depois")
            image_comparison(
                img1=Image.fromarray(st.session_state["original_crop"]),
                img2=Image.fromarray(st.session_state["output_img"]),
                label1="Original",
                label2="Processado",
                width=600
            )
