
from langchain.agents import initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
import streamlit as st
import requests
import os
import json
import pandas as pd 

#Semua fungsi Tool dan file CSV

def parse_input(input_str):
    parts = input_str.split(";")
    return dict(part.split("=") for part in parts)

@tool
def multiply(input: str) -> str:
    """
    Multiply two numbers.
    Input format: 'a=123;b=213'
    """
    try:
        input_dict = parse_input(input)
        a = float(input_dict['a'])
        b = float(input_dict['b'])
        return str(a * b)
    except Exception as e:
        return f"Something went wrong with the tool: {e}"

@tool
def cat_fact(input):
    """Get unique and random cat fact"""
    try:
      response = requests.get("https://catfact.ninja/fact?max_length=200")
      return str(response.json()['fact'])
    except Exception as e:
      return f"Something went wrong with the tool: {e}"

def muat_data_rekomendasi():
    """Memuat data rekomendasi dari file CSV dan mengembalikan DataFrame."""
    try:
        df = pd.read_csv('rekomendasi_penjualan.csv') 
        df['Produk'] = df['Produk'].str.lower()
        df['Platform'] = df['Platform'].str.lower()
        df['Target Pengguna'] = df['Target Pengguna'].str.lower()
        print("✅ Data rekomendasi CSV berhasil dimuat.")
        return df
    except FileNotFoundError:
        print("❌ ERROR: File 'rekomendasi_penjualan.csv' tidak ditemukan! Pastikan file berada di folder yang sama.")
        return pd.DataFrame() 

DATA_REKOMENDASI = muat_data_rekomendasi()

@tool
def cari_tempat_penjualan(produk: str) -> str:
    """
    Mencari dan memberikan rekomendasi platform penjualan (online/offline) 
    terbaik, beserta Kelebihan dan Kekurangan platform tersebut, berdasarkan jenis produk yang diberikan.
    
    Parameter:
        produk: Nama jenis produk yang dicari (misalnya: 'elektronik', 'fashion wanita', 'makanan').
    """
    global DATA_REKOMENDASI
    if DATA_REKOMENDASI.empty:
        return "Maaf, data rekomendasi platform penjualan belum tersedia. Coba cari kategori lain ya. Saya siap membantu"
    produk_lower = produk.lower()
    hasil_filter = DATA_REKOMENDASI[
        (DATA_REKOMENDASI['Produk'] == produk_lower)
    ]
    if hasil_filter.empty:
        produk_tersedia = ', '.join(DATA_REKOMENDASI['Produk'].unique())
        return f"Tidak ditemukan rekomendasi platform untuk jenis produk '{produk}'. Coba cari produk yang tersedia seperti: {produk_tersedia}"
    hasil_untuk_llm = hasil_filter[[
        'Platform', 'Target Pengguna', 'Biaya', 'Kelebihan', 'Kekurangan'
    ]].to_dict('records')
    return json.dumps(hasil_untuk_llm, indent=2)


def build_agent():
    load_dotenv()
    if 'GEMINI_API_KEY' not in os.environ:
         # Pengecekan API Key
         raise EnvironmentError("🚨 ERROR: GEMINI_API_KEY tidak ditemukan. Mohon atur.")

    # LLM YANG BENAR
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0,
        google_api_key=os.environ.get("GEMINI_API_KEY")
    )

    system_message = """
    Kamu adalah asisten ahli yang dapat membantu pengguna menemukan platform penjualan online atau offline terbaik untuk produk yang ditanya oleh pengguna.
    Gunakan bahasa yang baik, sopan dan tidak kaku. Tetap ramah. Bantu pengguna sampai ia bisa menjawab pertanyaannya.
    """
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    tools = [multiply, cat_fact, cari_tempat_penjualan]

    agent_executor = initialize_agent(
        llm=llm, tools=tools, agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory, agent_kwargs={"system_message": system_message},
        verbose=False, max_iterations=10, handle_parsing_errors=True
    )
    return agent_executor
