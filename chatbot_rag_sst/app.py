# ============================================================
# Application Streamlit - Chatbot RAG SST
# ============================================================

import streamlit as st
from rag_engine import ChatbotRAG

# ============================================================
# Configuration de la page
# ============================================================

st.set_page_config(
    page_title="Assistant SST",
    page_icon="🛡️",
    layout="centered"
)

# ============================================================
# Style CSS personnalisé
# ============================================================

st.markdown("""
    <style>
    .main-title {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .subtitle {
        text-align: center;
        color: #555;
        font-size: 1.2em;
        margin-bottom: 2em;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# Initialisation du chatbot
# ============================================================

if 'chatbot' not in st.session_state:
    st.session_state.chatbot = ChatbotRAG(top_k=2, max_tokens=250)
    st.session_state.messages = []

# ============================================================
# En-tête
# ============================================================

st.markdown('<p class="main-title">🛡️ Assistant Santé et Sécurité au Travail</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Votre expert virtuel en prévention des risques professionnels</p>', unsafe_allow_html=True)

# ============================================================
# Sidebar - Informations
# ============================================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/safety-collection-place.png", width=80)
    
    st.markdown("### À propos")
    st.info("""
    Cet assistant intelligent vous aide à répondre à vos questions sur :
    
    - 🔍 Méthode SOBANE
    - 🦺 Équipements de Protection (EPI)
    - ⚠️ Accidents du travail
    - 💺 Ergonomie au poste de travail
    
    Alimenté par une base documentaire de 10 documents spécialisés en SST.
    """)
    
    st.markdown("---")
    
    st.markdown("### Statistiques")
    st.metric("Questions posées", len(st.session_state.messages) // 2)
    st.metric("Documents", "10")
    
    st.markdown("---")
    
    if st.button("🔄 Nouvelle conversation", use_container_width=True):
        st.session_state.chatbot.reset_history()
        st.session_state.messages = []
        st.rerun()

# ============================================================
# Zone de conversation
# ============================================================

# Affichage de l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Message de bienvenue si première visite
if len(st.session_state.messages) == 0:
    with st.chat_message("assistant"):
        st.markdown("""
        Bonjour ! Je suis votre assistant en Santé et Sécurité au Travail.
        
        Posez-moi vos questions sur :
        - La méthodologie SOBANE
        - Les équipements de protection individuelle
        - La gestion des accidents du travail
        - L'ergonomie au poste de travail
        
        Comment puis-je vous aider aujourd'hui ?
        """)

# ============================================================
# Input utilisateur et génération de réponse
# ============================================================

if prompt := st.chat_input("Posez votre question ici..."):
    
    # Afficher la question de l'utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Générer la réponse
    with st.chat_message("assistant"):
        with st.spinner("⏳ Recherche en cours..."):
            retrieved, answer = st.session_state.chatbot.ask(prompt)
        
        st.markdown(answer)
    
    # Sauvegarder dans l'historique
    st.session_state.messages.append({"role": "assistant", "content": answer})

# ============================================================
# Footer
# ============================================================

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #888; font-size: 0.9em;'>
        Développé avec Streamlit • Propulsé par RAG et Mistral via Ollama
    </div>
    """,
    unsafe_allow_html=True
)