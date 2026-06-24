import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# 1. Judul Aplikasi
st.write("""
# Aplikasi Prediksi Spesies Bunga Iris
Aplikasi sederhana ini memprediksi jenis/spesies **Bunga Iris** berdasarkan input panjang dan lebar kelopaknya!
""")

st.sidebar.header('Masukkan Parameter Input')

# 2. Membuat Fitur Input di Sidebar (Bilah Samping)
def input_pengguna():
    sepal_length = st.sidebar.slider('Sepal Length (cm)', 4.3, 7.9, 5.4)
    sepal_width = st.sidebar.slider('Sepal Width (cm)', 2.0, 4.4, 3.4)
    petal_length = st.sidebar.slider('Petal Length (cm)', 1.0, 6.9, 1.3)
    petal_width = st.sidebar.slider('Petal Width (cm)', 0.1, 2.5, 0.2)
    
    data = {
        'sepal length (cm)': sepal_length,
        'sepal width (cm)': sepal_width,
        'petal length (cm)': petal_length,
        'petal width (cm)': petal_width
    }
    fitur = pd.DataFrame(data, index=[0])
    return fitur

df = input_pengguna()

# Menampilkan parameter yang dipilih pengguna di halaman utama
st.subheader('Parameter Input yang Anda Pilih:')
st.write(df)

# 3. Memuat Dataset Iris dan Melatih Model
iris = load_iris()
X = iris.data
Y = iris.target

model = RandomForestClassifier()
model.fit(X, Y)

# 4. Melakukan Prediksi
prediksi = model.predict(df)
prediksi_proba = model.predict_proba(df)

# 5. Menampilkan Hasil Prediksi
st.subheader('Nama Kelas Spesies dan Nomor Indeksnya:')
st.write(pd.DataFrame(iris.target_names, columns=['Nama Spesies']))

st.subheader('Hasil Prediksi (Spesies Bunga):')
st.write(f"**{iris.target_names[prediksi[0]].upper()}**")

st.subheader('Probabilitas Prediksi (Keyakinan Model):')
st.write(pd.DataFrame(prediksi_proba, columns=iris.target_names))