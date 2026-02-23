# ============================================
# MODÈLE BILINGUE : FRANÇAIS + ANGLAIS
# Analyse de Sentiments avec RNN
# Ordre : Nettoyage → Tokenisation → Vectorisation
# ============================================
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
import re
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
# ============================================
# ÉTAPE 1 : CHARGEMENT DES DATASETS
# ============================================
##    francais
ds_fr = load_dataset("gaouehalim/French-reviews-with-prediction-of-their-feelings")
df_fr = ds_fr["train"].to_pandas()
print(f"Dataset FR chargé : {len(df_fr):,} exemples")
print(f"Colonnes : {list(df_fr.columns)}")

##    anglais
ds_en = load_dataset("imdb")
df_en_train = ds_en["train"].to_pandas()
df_en_test = ds_en["test"].to_pandas()
df_en = pd.concat([df_en_train, df_en_test], ignore_index=True)
print(f"Dataset EN chargé : {len(df_en):,} exemples")
print(f"Colonnes : {list(df_en.columns)}")

# ============================================
# ÉTAPE 2 : NETTOYAGE DES TEXTES
# ============================================
# --- FR : Déja nettoyé ---
print("Dataset FRANÇAIS :")
print("Texte deja nettoyé (colonne 'clean_content')")
df_fr_clean = df_fr[["clean_content", "sentiment"]].copy()
df_fr_clean.columns = ["text", "sentiment"]
df_fr_clean["language"] = "fr"
print(f"{len(df_fr_clean):,} exemples français préparés")

# --- AN : A nettoyer ---
print("Dataset ANGLAIS :")
print("Nettoyage en cours...")

def clean_english_text(text):
    if pd.isna(text):
         return ""
    text = str(text).lower()
    text = re.sub(r"<br\s*/?>", " ", text)  # Balises HTML
    text = re.sub(r"http\S+|www\S+", "", text)  # URLs
    text = re.sub(r"[^a-z\s]", " ", text)  # Uniquement lettres
    text = re.sub(r"\s+", " ", text).strip()  # Normaliser espaces
    return text

df_en["text_clean"] = df_en["text"].apply(clean_english_text)

# Convertir labels IMDb (0=negative, 1=positive) → format texte
df_en["sentiment"] = df_en["label"].map({0: "negative", 1: "positive"})

df_en_clean = df_en[["text_clean", "sentiment"]].copy()
df_en_clean.columns = ["text", "sentiment"]
df_en_clean["language"] = "en"

# Supprimer les textes vides
df_en_clean = df_en_clean[df_en_clean["text"].str.len() > 0]
print(f"{len(df_en_clean):,} exemples anglais nettoyés")

print("NETTOYAGE TERMINÉ")
print(f"Français : {len(df_fr_clean):,} exemples")
print(f"Anglais  : {len(df_en_clean):,} exemples")

# ============================================
# ÉTAPE 3 : ÉQUILIBRAGE ET FUSION
# ============================================

# Échantillonner pour avoir le même nombre FR et EN
n_samples = min(len(df_fr_clean), len(df_en_clean))
n_samples = min(n_samples, 100000)  # Max 100k par langue pour tester plus vite

print(f"Échantillonnage : {n_samples:,} exemples par langue")

df_fr_sampled = df_fr_clean.sample(n=n_samples, random_state=42)
df_en_sampled = df_en_clean.sample(n=n_samples, random_state=42)

print(f" Français : {len(df_fr_sampled):,} exemples")
print(f"  Anglais  : {len(df_en_sampled):,} exemples")

# Distribution des sentiments
print("Distribution FRANÇAIS :")
print(df_fr_sampled["sentiment"].value_counts())

print("Distribution ANGLAIS :")
print(df_en_sampled["sentiment"].value_counts())

# Fusionner les deux datasets
df_combined = pd.concat([df_fr_sampled, df_en_sampled], ignore_index=True)

# Mélanger aléatoirement
df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"FUSION ReUSSIE")
print(f"Total : {len(df_combined):,} exemples")
print(f"Français : {(df_combined['language']=='fr').sum():,}")
print(f"Anglais  : {(df_combined['language']=='en').sum():,}")

# Garder uniquement negative/positive (enlever neutral si présent)
df_combined = df_combined[df_combined["sentiment"].isin(["negative", "positive"])]
print(f"Après filtrage : {len(df_combined):,} exemples")

print(" Distribution Globale :")
print(df_combined["sentiment"].value_counts())

# ============================================
# ÉTAPE 4 : TOKENISATION
# ============================================


print(" Création du tokenizer multilingue...")
print(" Vocabulaire : 20k mots maximum")
print(" Token spécial pour mots inconnus : <OOV>")

# Créer le tokenizer
tokenizer = Tokenizer(num_words=20000, oov_token="<OOV>")

# Apprendre le vocabulaire sur tous les textes (FR + EN)
tokenizer.fit_on_texts(df_combined["text"])

word_index = tokenizer.word_index
print(f"Vocabulaire créé : {len(word_index):,} mots uniques")

# Exemples de mots dans le vocabulaire
print("Exemples de mots français dans le vocabulaire :")
french_words = [word for word in list(word_index.keys())[:50] if word in ['film', 'bon', 'mauvais', 'bien', 'produit']]
print(f"   {french_words[:5]}")

print(" Exemples de mots anglais dans le vocabulaire :")
english_words = [word for word in list(word_index.keys())[:50] if word in ['movie', 'good', 'bad', 'great', 'product']]
print(f"{english_words[:5]}")
# ============================================
# ÉTAPE 5 : VECTORISATION
# ============================================

# Transformer chaque texte en séquence de nombres
sequences = tokenizer.texts_to_sequences(df_combined["text"])

print(f" {len(sequences):,} séquences créées")

# Exemple de transformation
print("Exemple de transformation :")
example_text = df_combined["text"].iloc[0][:50] + "..."
example_seq = sequences[0][:10]
print(f"Texte : '{example_text}'")
print(f"Séquence : {example_seq}...")

# Padding : toutes les séquences doivent avoir la mm longueur
print(" Padding des séquences...")
max_length = 150  # Longueur standard
print(f"Longueur cible : {max_length} tokens")
print(f"Stratégie : padding='post' (ajouter des 0 à la fin)")

X = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')

print(f" Séquences paddées : shape = {X.shape}")
print(f"{X.shape[0]:,} exemples")
print(f"{X.shape[1]} tokens par séquence")

# Encoder les labels (negative=0, positive=1)
print("Encodage des labels...")
label_mapping = {"negative": 0, "positive": 1}
y = df_combined["sentiment"].map(label_mapping)

# One-hot encoding
y_categorical = to_categorical(y, num_classes=2)
print(f"Labels encodés : shape = {y_categorical.shape}")

# ============================================
# ÉTAPE 6 : SPLIT TRAIN/TEST
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42, stratify=y
)

print(f" Train set : {X_train.shape[0]:,} exemples (80%)")
print(f" Test set  : {X_test.shape[0]:,} exemples (20%)")

# ============================================
# ÉTAPE 7 : CONSTRUCTION DU MODÈLE RNN
# ============================================

# Parametres
embedding_dim = 128
vocab_size = min(20000, len(word_index)) + 1

print(f"Architecture du modèle :")
print(f"Vocabulaire : {vocab_size:,} mots")
print(f"Embedding : {embedding_dim} dimensions")
print(f"LSTM Bidirectionnel : 128 unités")
print(f"LSTM : 64 unités")
print(f"Dense : 64 neurones (ReLU)")
print(f"Output : 2 classes (Softmax)")

model = Sequential([
    # Couche 1 : Embedding (transforme chiffres en vecteurs)
    Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_length,
        name='embedding'
    ),
    
    # Couche 2 : Bidirectional LSTM (lit dans les 2 sens)
    Bidirectional(LSTM(128, return_sequences=True), name='bilstm'),
    Dropout(0.4, name='dropout_1'),
    
    # Couche 3 : LSTM simple
    LSTM(64, name='lstm'),
    Dropout(0.4, name='dropout_2'),
    
    # Couche 4 : Dense (apprentissage des patterns)
    Dense(64, activation='relu', name='dense'),
    Dropout(0.3, name='dropout_3'),
    
    # Couche 5 : Output (2 classes)
    Dense(2, activation='softmax', name='output')
])

# Compiler
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print(model.summary())

# ============================================
# ÉTAPE 8 : ENTRAÎNEMENT
# ============================================

# Callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)
checkpoint = ModelCheckpoint(
    'bilingual_model_best.keras',
    save_best_only=True,
    monitor='val_accuracy',
    verbose=1
)

print(" Début de l'entraînement...")
print(f"Epochs : 10 maximum")
print(f"Batch size : 64")
print(f"Validation : 20% du train set")
print(f"Early stopping : patience=3\n")

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    callbacks=[early_stop, checkpoint],
    verbose=1
)
# ============================================
# ÉTAPE 9 : ÉVALUATION
# ============================================

y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
y_test_classes = np.argmax(y_test, axis=1)

# Métriques
accuracy = accuracy_score(y_test_classes, y_pred_classes)
f1_macro = f1_score(y_test_classes, y_pred_classes, average='macro')

print(f"ReSULTATS :")
print(f"Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"F1-Score  : {f1_macro:.4f}")

print(classification_report(
    y_test_classes,
    y_pred_classes,
    target_names=['Négatif', 'Positif'],
    digits=4
))

# Matrice de confusion
cm = confusion_matrix(y_test_classes, y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
            xticklabels=['Négatif', 'Positif'],
            yticklabels=['Négatif', 'Positif'])
plt.title('Matrice de Confusion - Modèle Bilingue (FR+EN)', fontsize=14, fontweight='bold')
plt.ylabel('Vrai Label')
plt.xlabel('Prédiction')
plt.tight_layout()
plt.savefig('confusion_matrix_bilingual.png', dpi=300)
print("Matrice de confusion sauvegardée : confusion_matrix_bilingual.png")
plt.close()

# Courbes d'apprentissage
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train', linewidth=2, marker='o')
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2, marker='s')
plt.title('Accuracy - Modèle Bilingue', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train', linewidth=2, marker='o')
plt.plot(history.history['val_loss'], label='Validation', linewidth=2, marker='s')
plt.title('Loss - Modele Bilingue', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves_bilingual.png', dpi=300)
print("Courbes d'apprentissage sauvegardées : training_curves_bilingual.png")
plt.close()

# ============================================
# ÉTAPE 10 : SAUVEGARDE
# ============================================

# Sauvegarder le modèle
model.save('sentiment_bilingual_model.keras')
print("Modèle sauvegardé : sentiment_bilingual_model.keras")

# Sauvegarder le tokenizer
import pickle
with open('tokenizer_bilingual.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
print("Tokenizer sauvegardé : tokenizer_bilingual.pkl")

# Sauvegarder les paramètres
params = {
    'max_length': max_length,
    'vocab_size': vocab_size,
    'embedding_dim': embedding_dim,
    'label_mapping': label_mapping,
    'languages': ['fr', 'en']
}
with open('params_bilingual.pkl', 'wb') as f:
    pickle.dump(params, f)
print("Parametres sauvegardés : params_bilingual.pkl")

# ============================================
# ÉTAPE 11 : TESTS FINAUX
# ============================================

def predict_sentiment(text):
    """Prédit le sentiment d'un texte (FR ou EN)"""
    seq = tokenizer.texts_to_sequences([text.lower()])
    padded = pad_sequences(seq, maxlen=max_length, padding='post')
    pred = model.predict(padded, verbose=0)
    class_idx = np.argmax(pred[0])
    confidence = pred[0][class_idx]
    
    sentiments = {0: 'Négatif', 1: 'Positif'}
    return sentiments[class_idx], confidence

# Tests en FRANÇAIS
test_fr = [
    "Ce film est absolument magnifique, j'ai adoré !",
    "Très déçu, qualité médiocre, je ne recommande pas.",
    "Excellent produit, je suis très satisfait !"
]

print("TESTS EN FRANÇAIS :\n")
for i, text in enumerate(test_fr, 1):
    sentiment, conf = predict_sentiment(text)
    emoji = "😊" if sentiment == "Positif" else "😞"
    print(f"{i}. \"{text}\"")
    print(f"   → {sentiment} {emoji} (confiance: {conf:.2%})\n")

# Tests en ANGLAIS
test_en = [
    "This movie is absolutely amazing, I loved it!",
    "Very disappointed, poor quality, do not recommend.",
    "Excellent product, I am very satisfied!"
]

print("TESTS EN ANGLAIS :\n")
for i, text in enumerate(test_en, 1):
    sentiment, conf = predict_sentiment(text)
    emoji = "😊" if sentiment == "Positif" else "😞"
    print(f"{i}. \"{text}\"")
    print(f" {sentiment} {emoji} (confiance: {conf:.2%})\n")

