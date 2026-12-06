import re
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import hstack
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJE_KLASORU = Path(__file__).resolve().parent
MODEL_KLASORU = PROJE_KLASORU / "modeller"
cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sinif_adlari = ["Hakaret yok", "Hedefsiz küfür", "Kişiye yönelik", "Gruba/kuruma yönelik"]
GUVEN_ESIGI = 0.8


def turkce_kucuk_harf(metin):
    return metin.replace("I", "ı").replace("İ", "i").lower()


def temizle(metin):
    metin = str(metin)
    metin = re.sub(r"@USER\d*", "@user", metin)
    metin = re.sub(r"\s+", " ", metin).strip()
    return turkce_kucuk_harf(metin)



model1_paket = joblib.load(MODEL_KLASORU / "model1_tfidf_mlp.joblib")
model1 = model1_paket["model"]
kelime_tfidf = model1_paket["kelime_tfidf"]
karakter_tfidf = model1_paket["karakter_tfidf"]


def model1_olasilik(metin):
    x = hstack([kelime_tfidf.transform([metin]), karakter_tfidf.transform([metin])]).tocsr()
    return model1.predict_proba(x)[0]


def kelimelere_ayir(metin):
    return re.findall(r"@user|\w+|[^\w\s]", str(metin))


class BiLSTMModel(nn.Module):
    def __init__(self, sozluk_boyutu, gomme_boyutu=200, gizli_boyut=128, sinif_sayisi=4):
        super().__init__()
        self.gomme = nn.Embedding(sozluk_boyutu, gomme_boyutu, padding_idx=0)
        self.lstm = nn.LSTM(gomme_boyutu, gizli_boyut, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.ara_katman = nn.Linear(gizli_boyut * 2, 64)
        self.cikis = nn.Linear(64, sinif_sayisi)

    def forward(self, x):
        maske = (x != 0).unsqueeze(-1)
        g = self.dropout(self.gomme(x))
        lstm_cikti, _ = self.lstm(g)
        lstm_cikti = lstm_cikti.masked_fill(~maske, -1e9)
        havuz = lstm_cikti.max(dim=1).values
        h = self.dropout(torch.relu(self.ara_katman(havuz)))
        return self.cikis(h)


model2_paket = torch.load(MODEL_KLASORU / "model2_bilstm.pt", map_location=cihaz)
sozluk = model2_paket["sozluk"]
maks_uzunluk = model2_paket["maks_uzunluk"]
model2 = BiLSTMModel(len(sozluk)).to(cihaz)
model2.load_state_dict(model2_paket["model_durumu"])
model2.eval()


def model2_olasilik(metin):
    kimlikler = [sozluk.get(k, 1) for k in kelimelere_ayir(metin)][:maks_uzunluk]
    if len(kimlikler) == 0:
        kimlikler = [1]
    x = torch.tensor([kimlikler + [0] * (maks_uzunluk - len(kimlikler))]).to(cihaz)
    with torch.no_grad():
        return torch.softmax(model2(x), dim=1)[0].cpu().numpy()



model3_klasoru = MODEL_KLASORU / "model3_berturk"
tokenizer = AutoTokenizer.from_pretrained(model3_klasoru)
model3 = AutoModelForSequenceClassification.from_pretrained(model3_klasoru).to(cihaz)
model3.eval()


def model3_olasilik(metin):
    girdi = tokenizer(metin, truncation=True, max_length=128, return_tensors="pt").to(cihaz)
    with torch.no_grad():
        return torch.softmax(model3(**girdi).logits, dim=1)[0].cpu().numpy()


modeller = {
    "Model 1 - TF-IDF + MLP": model1_olasilik,
    "Model 2 - BiLSTM": model2_olasilik,
    "Model 3 - BERTurk": model3_olasilik,
}


sinif_renkleri = ["#15803d", "#b45309", "#b91c1c", "#6d28d9"]
sinif_aciklamalari = [
    "Tweet'te saldırgan bir ifade bulunmadı.",
    "Küfür ya da kaba ifade var, ancak belirli bir hedefe yönelmiyor.",
    "Saldırgan ifade belirli bir kişiyi hedef alıyor.",
    "Saldırgan ifade bir grubu, topluluğu ya da kurumu hedef alıyor.",
]


def ana_sonuc_html(olasiliklar):
    tahmin = int(olasiliklar.argmax())
    renk = sinif_renkleri[tahmin]
    satirlar = ""
    for i in np.argsort(-olasiliklar):
        yuzde = olasiliklar[i] * 100
        satirlar += f"""
        <div class="olas-satir">
            <span class="olas-ad">{sinif_adlari[i]}</span>
            <div class="olas-cubuk"><div style="width:{yuzde:.1f}%;background:{sinif_renkleri[i]}"></div></div>
            <span class="olas-deger">%{yuzde:.1f}</span>
        </div>"""
    return f"""
    <div class="kart">
        <div class="kart-baslik">Model 3 (BERTurk) tahmini</div>
        <div class="ana-tahmin" style="color:{renk}">{sinif_adlari[tahmin]}</div>
        <div class="aciklama">{sinif_aciklamalari[tahmin]}</div>
        {satirlar}
    </div>"""


def uyari_html(guven):
    if guven < GUVEN_ESIGI:
        return f"""<div class="uyari sari">Model emin değil (güven %{guven * 100:.1f}). %{GUVEN_ESIGI * 100:.0f} eşiğinin altındaki tahminler için insan incelemesi önerilir.</div>"""
    return f"""<div class="uyari yesil">Model emin (güven %{guven * 100:.1f}). Tahmin otomatik olarak kabul edilebilir.</div>"""


def karsilastirma_html(sonuclar):
    satirlar = ""
    for ad, olas in sonuclar:
        tahmin = int(olas.argmax())
        satirlar += f"""
        <tr>
            <td>{ad}</td>
            <td><span class="etiket" style="background:{sinif_renkleri[tahmin]}">{sinif_adlari[tahmin]}</span></td>
            <td>%{olas.max() * 100:.1f}</td>
        </tr>"""
    return f"""
    <div class="kart">
        <div class="kart-baslik">Üç modelin karşılaştırması</div>
        <table class="tablo">
            <tr><th>Model</th><th>Tahmin</th><th>Güven</th></tr>
            {satirlar}
        </table>
    </div>"""


BOS_SONUC = '<div class="kart bos">Sonuçları görmek için bir tweet yazıp Sınıflandır düğmesine basın.</div>'


def siniflandir(metin):
    if not metin or not metin.strip():
        return BOS_SONUC, "", ""
    temiz = temizle(metin)
    sonuclar = [(ad, fonksiyon(temiz)) for ad, fonksiyon in modeller.items()]
    ana_olasilik = sonuclar[-1][1]
    return ana_sonuc_html(ana_olasilik), uyari_html(ana_olasilik.max()), karsilastirma_html(sonuclar)


ornek_tweetler = [
    "@user sen tam bir aptalsın",
    "bugün hava çok güzel, herkese iyi hafta sonları",
    "bu partinin seçmenleri hep aynı cahiller",
    "lanet olsun ya yine kaybettik",
    "@user maçı izledin mi, harika bir goldü",
]

STIL = """
.gradio-container {max-width: 1100px !important; margin: auto !important;}
.ust-baslik {padding: 22px 26px; border-radius: 14px; background: linear-gradient(135deg, #1e3a8a, #4338ca); color: white;}
.ust-baslik h1 {margin: 0; font-size: 26px; color: white;}
.ust-baslik p {margin: 6px 0 0 0; opacity: 0.85; color: white;}
.kart {border: 1px solid #e5e7eb; border-radius: 12px; padding: 18px 20px; background: white;}
.kart.bos {color: #6b7280; text-align: center; padding: 40px 20px;}
.kart-baslik {font-size: 13px; color: #6b7280; font-weight: 600;}
.ana-tahmin {font-size: 30px; font-weight: 700; margin: 6px 0 2px 0;}
.aciklama {color: #4b5563; margin-bottom: 14px;}
.olas-satir {display: flex; align-items: center; gap: 10px; margin: 7px 0;}
.olas-ad {width: 170px; font-size: 14px; color: #374151;}
.olas-cubuk {flex: 1; height: 10px; background: #f3f4f6; border-radius: 6px; overflow: hidden;}
.olas-cubuk div {height: 100%; border-radius: 6px;}
.olas-deger {width: 60px; text-align: right; font-size: 14px; color: #374151;}
.uyari {border-radius: 10px; padding: 12px 16px; font-size: 14px;}
.uyari.sari {background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;}
.uyari.yesil {background: #dcfce7; color: #166534; border: 1px solid #86efac;}
.tablo {width: 100%; border-collapse: collapse; margin-top: 8px;}
.tablo, .tablo tr, .tablo th, .tablo td {border: none !important;}
.tablo th {text-align: left; font-size: 13px; color: #6b7280; padding: 8px; border-bottom: 1px solid #e5e7eb !important;}
.tablo td {padding: 10px 8px; border-bottom: 1px solid #f3f4f6 !important; font-size: 15px; color: #111827;}
.etiket {color: white; padding: 3px 10px; border-radius: 999px; font-size: 13px;}
"""

with gr.Blocks(title="Türkçe Tweet Hakaret Sınıflandırma") as demo:
    gr.HTML("""
    <div class="ust-baslik">
        <h1>Türkçe Tweet'lerde Hakaret ve Hedef Sınıflandırma</h1>
        <p>Yapay Sinir Ağları dönem projesi - Gamze Polat</p>
    </div>""")
    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            giris = gr.Textbox(label="Tweet", lines=5, placeholder="Sınıflandırılacak metni yazın")
            with gr.Row():
                temizle_buton = gr.Button("Temizle", variant="secondary")
                buton = gr.Button("Sınıflandır", variant="primary")
            gr.Examples(examples=ornek_tweetler, inputs=giris, label="Örnek tweet'ler")
        with gr.Column(scale=1):
            sonuc_cikti = gr.HTML(BOS_SONUC)
            uyari_cikti = gr.HTML("")
    tablo_cikti = gr.HTML("")
    buton.click(siniflandir, inputs=giris, outputs=[sonuc_cikti, uyari_cikti, tablo_cikti])
    temizle_buton.click(lambda: ("", BOS_SONUC, "", ""), outputs=[giris, sonuc_cikti, uyari_cikti, tablo_cikti])

if __name__ == "__main__":
    print("Modeller yüklendi. Cihaz:", cihaz)
    demo.launch(inbrowser=True, theme=gr.themes.Soft(), css=STIL)