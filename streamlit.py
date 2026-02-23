# ============================================
# APPLICATION WEB - ANALYSE DE SENTIMENTS
# Modèle Bilingue : Français + Anglais
# Thème : AI App Pitch Deck
# ============================================

import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pandas as pd
import plotly.graph_objects as go
import time

# Configuration de la page
st.set_page_config(
    page_title="Chouf L’Mood",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé - Thème Pitch Deck
st.markdown("""
    <style>
    /* Fond principal - Violet foncé comme le pitch deck */
    .main {
        background: linear-gradient(135deg, #2d1b69 0%, #5b21b6 50%, #2d1b69 100%);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d1b69 0%, #5b21b6 100%);
    }
    
    /* Zone de texte */
    .stTextArea textarea {
        font-size: 16px;
        border-radius: 15px;
        background: rgba(255, 255, 255, 0.05);
        border: 2px solid rgba(138, 108, 231, 0.3);
        color: white;
    }
    
    /* Boîtes de sentiment */
    .sentiment-box {
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        font-size: 32px;
        font-weight: bold;
        margin: 20px 0;
        box-shadow: 0 8px 32px rgba(138, 108, 231, 0.3);
        backdrop-filter: blur(10px);
        border: 2px solid rgba(255, 255, 255, 0.1);
    }
    
    .positive {
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%);
        color: white;
    }
    
    .negative {
        background: linear-gradient(135deg, #ec4899 0%, #ef4444 100%);
        color: white;
    }
    
    /* Titres */
    h1 {
        color: white;
        text-align: center;
        font-size: 56px;
        margin-bottom: 10px;
        font-weight: 700;
        text-shadow: 0 0 30px rgba(138, 108, 231, 0.5);
    }
    
    h2, h3 {
        color: white;
        text-shadow: 0 0 20px rgba(138, 108, 231, 0.3);
    }
    
    /* Sous-titre */
    .subtitle {
        color: #c084fc;
        text-align: center;
        font-size: 22px;
        margin-bottom: 40px;
        font-weight: 300;
    }
    
    /* Boutons */
    .stButton button {
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(168, 85, 247, 0.5);
        transition: all 0.3s;
    }
    
    .stButton button:hover {
        box-shadow: 0 6px 25px rgba(168, 85, 247, 0.7);
        transform: translateY(-2px);
    }
    
    /* Cards métriques */
    [data-testid="stMetricValue"] {
        color: #c084fc;
        font-size: 28px;
        font-weight: 700;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #a78bfa;
        border-radius: 10px;
        padding: 12px 24px;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%);
        color: white;
    }
    
    /* Dataframe */
    [data-testid="stDataFrame"] {
        border-radius: 15px;
        overflow: hidden;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(138, 108, 231, 0.1);
        border-radius: 10px;
        color: white;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #7c3aed 0%, #a855f7 100%);
    }
    
    /* Info boxes */
    .stInfo {
        background: rgba(168, 85, 247, 0.1);
        border-left: 4px solid #a855f7;
        color: white;
    }
    
    .stSuccess {
        background: rgba(34, 197, 94, 0.1);
        border-left: 4px solid #22c55e;
        color: white;
    }
    
    .stWarning {
        background: rgba(251, 146, 60, 0.1);
        border-left: 4px solid #fb923c;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Fonction pour charger le modèle et les paramètres
@st.cache_resource
def load_model_and_params():
    """Charge le modèle, tokenizer et paramètres (une seule fois)"""
    try:
        model = load_model('sentiment_bilingual_model.keras')
        
        with open('tokenizer_bilingual.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        
        with open('params_bilingual.pkl', 'rb') as f:
            params = pickle.load(f)
        
        return model, tokenizer, params
    except Exception as e:
        st.error(f" Erreur lors du chargement du modèle : {e}")
        st.info("Assurez-vous que les fichiers suivants sont dans le même dossier :\n- sentiment_bilingual_model.keras\n- tokenizer_bilingual.pkl\n- params_bilingual.pkl")
        st.stop()

# Charger le modèle
model, tokenizer, params = load_model_and_params()

# Fonction de prédiction
def predict_sentiment(text, model, tokenizer, params):
    """Prédit le sentiment d'un texte"""
    if not text.strip():
        return None, None
    
    seq = tokenizer.texts_to_sequences([text.lower()])
    padded = pad_sequences(seq, maxlen=params['max_length'], padding='post')
    prediction = model.predict(padded, verbose=0)
    class_idx = np.argmax(prediction[0])
    confidence = float(prediction[0][class_idx])
    
    sentiments = {0: 'Négatif', 1: 'Positif'}
    return sentiments[class_idx], confidence

# Fonction pour créer une jauge de confiance
def create_gauge(confidence, sentiment):
    """Crée une jauge interactive avec Plotly"""
    color = "#a855f7" if sentiment == "Positif" else "#ec4899"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Niveau de confiance", 'font': {'size': 24, 'color': 'white'}},
        number={'suffix': "%", 'font': {'size': 48, 'color': 'white', 'family': 'Arial'}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 2, 'tickcolor': "rgba(255,255,255,0.3)"},
            'bar': {'color': color, 'thickness': 0.8},
            'bgcolor': "rgba(255,255,255,0.05)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(168, 85, 247, 0.1)'},
                {'range': [50, 75], 'color': 'rgba(168, 85, 247, 0.2)'},
                {'range': [75, 100], 'color': 'rgba(168, 85, 247, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': 85
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "white", 'family': "Arial"},
        height=300
    )
    
    return fig

# En-tête de l'application
st.markdown("<h1>🎭 Analyse de Sentiments</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Modèle bilingue - Français & Anglais 🇫🇷 🇬🇧</p>", unsafe_allow_html=True)

# Sidebar avec informations
with st.sidebar:
    st.markdown("▶ Informations sur notre Application_web")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("↪ Langues", "2")
    with col2:
        st.metric("↪ Classes", "2")
    
    st.markdown("---")
    st.markdown("↪ Capacités")
    st.markdown("• Analyse en français")
    st.markdown("• Analyse en anglais")
    st.markdown("• Détection auto")
    st.markdown("• Haute précision (89%)")
    
    st.markdown("---")
    st.markdown("↪ Architecture ")
    st.markdown("""
    
    
    • Embedding 128D  
    • BiLSTM 128 unités  
    • LSTM 64 unités  
    • Dense 64 neurones  
    • Softmax Output
    """)
    
    st.markdown("---")
    st.markdown("↪ Performance")
    st.markdown("• **Accuracy:** 89%")
    st.markdown("• **F1-Score:** 88.7%")
    st.markdown("• **Dataset:** 50k ")
    
    st.markdown("---")
    st.markdown("↪ Équipe")
    st.markdown("**Développé par:**")
    st.markdown("• Doae")
    st.markdown("• Fatima-Ezzahrae")
    st.markdown(" Projet NLP - 2025")

# Zone principale
tab1, tab2, tab3 = st.tabs(["● Analyse Simple", "● Analyse Multiple", "● Exemples"])

# TAB 1 : Analyse Simple
with tab1:
    st.markdown("### 💬 Entrez votre texte")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_input = st.text_area(
            "",
            placeholder="✍️ Écrivez votre avis ici... (français ou anglais)",
            height=180,
            key="input_simple"
        )
    
    with col2:
        st.markdown("#### 🌐 Langue")
        language = st.radio(
            "",
            ["🇫🇷 Français", "🇬🇧 Anglais", " Auto"],
            index=2
        )
    
    if st.button("🚀 Analyser ", type="primary", use_container_width=True):
        if user_input.strip():
            with st.spinner(" Analyse en cours...."):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                sentiment, confidence = predict_sentiment(user_input, model, tokenizer, params)
                
                st.markdown("---")
                st.markdown(" Résultat de l'analyse")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    emoji = "😊" if sentiment == "Positif" else "😞"
                    color_class = "positive" if sentiment == "Positif" else "negative"
                    
                    st.markdown(f"""
                        <div class='sentiment-box {color_class}'>
                            {emoji} {sentiment}
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("↪ Texte analysé")
                    st.info(user_input)
                
                with col2:
                    fig = create_gauge(confidence, sentiment)
                    st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                st.markdown("### 💡 Analyse détaillée")
                
                  
                if confidence > 0.8:
                    interpretation = "Le modèle est *très confiant* dans sa prédiction."
                elif confidence > 0.6:
                    interpretation = "Le modèle est *assez confiant* dans sa prédiction."
                else:
                    interpretation = "Le modèle est *peu confiant*. Le texte pourrait être ambigu."
                
                st.success(interpretation)
        else:
            st.warning("⚠ Veuillez entrer un texte à analyser.")

# TAB 2 : Analyse Multiple
with tab2:
    st.markdown("▶Analysez plusieurs textes")
    
    st.markdown("""
    Analysez plusieurs avis simultanément. Entrez un texte par ligne.
    """)
    
    multi_input = st.text_area(
        "",
        placeholder="Exemple :\nCe produit est génial, je recommande !\nThis movie is terrible and boring.\nService correct, rien de spécial.",
        height=220,
        key="input_multiple"
    )
    
    if st.button("🚀 Analyser tous ", type="primary", use_container_width=True):
        if multi_input.strip():
            texts = [t.strip() for t in multi_input.split('\n') if t.strip()]
            
            if texts:
                results = []
                progress_bar = st.progress(0)
                status = st.empty()
                
                for i, text in enumerate(texts):
                    status.text(f" Analyse en cours... {i+1}/{len(texts)}")
                    sentiment, confidence = predict_sentiment(text, model, tokenizer, params)
                    results.append({
                        'Texte': text,
                        'Sentiment': sentiment,
                        'Confiance': f"{confidence:.1%}",
                        '': "😊" if sentiment == "Positif" else "😞"
                    })
                    progress_bar.progress((i + 1) / len(texts))
                
                status.empty()
                
                st.markdown("---")
                st.markdown(" Résultats de l'analyse")
                
                df_results = pd.DataFrame(results)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("↪ Total", len(results))
                
                with col2:
                    positifs = sum(1 for r in results if r['Sentiment'] == 'Positif')
                    st.metric("😊 Positifs", positifs)
                
                with col3:
                    negatifs = len(results) - positifs
                    st.metric("😞 Négatifs", negatifs)
                
                with col4:
                    pct = (positifs/len(results)*100) if len(results) > 0 else 0
                    st.metric("↪ Score", f"{pct:.0f}%")
                
                st.dataframe(df_results, use_container_width=True, hide_index=True)
                
                fig = go.Figure(data=[
                    go.Pie(
                        labels=['😊 Positif', '😞 Négatif'],
                        values=[positifs, negatifs],
                        marker=dict(colors=['#a855f7', '#ec4899']),
                        textinfo='label+percent+value',
                        textfont=dict(size=18, color='white'),
                        hole=0.4
                    )
                ])
                
                fig.update_layout(
                    title="Distribution des sentiments",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color='white', size=16),
                    height=450
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("⚠️ Aucun texte valide trouvé.")
        else:
            st.warning("⚠️ Veuillez entrer au moins un texte.")

# TAB 3 : Exemples
with tab3:
    st.markdown("Exemples de tests")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🇫🇷 Exemples en Français")
        
        exemples_fr = [
            "Ce film est absolument magnifique, j'ai adoré chaque moment !",
            "Très déçu par ce produit, qualité médiocre et service nul.",
            "Excellent rapport qualité-prix, je suis très satisfait !",
            "Service client horrible, je ne recommande absolument pas.",
            "Produit correct, rien d'exceptionnel mais fait le job."
        ]
        
        for ex in exemples_fr:
            with st.expander(f"📝 {ex[:55]}..."):
                sentiment, confidence = predict_sentiment(ex, model, tokenizer, params)
                emoji = "😊" if sentiment == "Positif" else "😞"
                
                st.markdown(f"Texte complet : {ex}")
                st.markdown(f"Résultat  : {emoji} **{sentiment}**")
                st.progress(confidence)
                st.caption(f"Confiance : {confidence:.1%}")
    
    with col2:
        st.markdown("#### 🇬🇧 Exemples en Anglais")
        
        exemples_en = [
            "This movie is absolutely amazing, I loved every moment!",
            "Very disappointed with this product, poor quality and terrible service.",
            "Excellent value for money, I am very satisfied!",
            "Horrible customer service, I absolutely do not recommend.",
            "Product is okay, nothing exceptional but does the job."
        ]
        
        for ex in exemples_en:
            with st.expander(f"📝 {ex[:55]}..."):
                sentiment, confidence = predict_sentiment(ex, model, tokenizer, params)
                emoji = "😊" if sentiment == "Positif" else "😞"
                
                st.markdown(f"Full text:{ex}")
                st.markdown(f" Result: {emoji} **{sentiment}**")
                st.progress(confidence)
                st.caption(f"Confidence: {confidence:.1%}")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #c084fc; padding: 30px;'>
        <h3 style='color: white; margin-bottom: 15px;'> Analyse de sentiment Platform</h3>
        <p style='font-size: 18px;'>Powered by Deep Learning • TensorFlow • Python</p>
        <p style='font-size: 14px; margin-top: 10px;'>Développé par Doae & Fatima-Ezzahrae</p>
        <p style='font-size: 12px; color: #9333ea;'>© 2025 Projet NLP - Tous droits réservés</p>
    </div>
""", unsafe_allow_html=True)