"""
Exp6: One-hot encoding for words or characters.
Run: python exp6_one_hot.py
"""
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np

# Word-level using Keras Tokenizer
texts = ["deep learning", "machine learning", "deep networks"]
tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
print("Word sequences:", sequences)
print("Word index:", tokenizer.word_index)
one_hot_matrix = tokenizer.texts_to_matrix(texts, mode='binary')
print("Keras one-hot matrix shape:", one_hot_matrix.shape)

# Character-level with sklearn OneHotEncoder
chars = list("abcdefg")
enc = OneHotEncoder(sparse=False)
chars_arr = np.array(chars).reshape(-1,1)
print("One-hot (chars) sample:\n", enc.fit_transform(chars_arr)[:3])
