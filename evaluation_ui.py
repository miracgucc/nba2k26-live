"""The preview reads only the frozen discovery registry."""
import json
import requests
import streamlit as st
from datetime import datetime
from evaluation import TR, END, FINGERPRINT, NAMES, comparison, unlocked, evaluate


@st.cache_data(ttl=300,max_entries=6)
def provisional(lg,rev,_load):
    return evaluate(lg,lambda path:_load(path,rev))


def render(lg, revision, load):
    st.subheader(f"{NAMES[lg]} · Bağımsız test")
    st.caption("27 Aralık 2026 – 9 Ocak 2027 • Türkiye saati • 1.341 sabit koşul")
    result=None
    if not unlocked():
        st.info("Test kilitli. 10 Ocak 2027 saat 00.00’a kadar yalnızca keşif sonuçları gösterilir.")
    else:
        try:
            doc=json.loads(load("report.json","evaluation-20270110"))
            if doc["version"]!=FINGERPRINT or datetime.fromisoformat(doc["generated"])<END:
                raise ValueError("Yanlış sürüm")
            result=doc["leagues"][lg]
            comparison(lg,result)
            st.caption(f"Rapor {datetime.fromisoformat(doc['generated']).astimezone(TR):%d.%m.%Y %H:%M} TSİ · Veri sürümü {doc['revision'][:9]}")
        except (KeyError,TypeError,ValueError,requests.RequestException):
            result=None
            rev=revision()
            if rev!="live-data":
                try:
                    with st.spinner("İlk karşılaştırma hazırlanıyor…"):
                        result=provisional(lg,rev,load)
                    st.caption(f"Geçici hesaplama · {rev[:9]}")
                except (KeyError,ValueError,requests.RequestException):
                    result=None
            if result is None:
                st.warning("Tam test raporu henüz alınamadı. Eksik arşivle oran hesaplanmadı.")
    rows=comparison(lg,result)
    a,b,c=st.columns(3)
    a.metric("Sabit koşul",len(rows))
    b.metric("Keşif eşiğini geçen",int(rows.main.sum()))
    c.metric("Test maçı",result["eligible"] if result else "Kilitli" if not unlocked() else "Bekleniyor")
    if result:
        st.caption(f"Sonucu kayıtlı {result['total']} maç · Geçerli kapanış {result['eligible']} · Dakika geçişi {result['movement']}. Sonuçlar gecikmiş kayıtlar için 12 Ocak sonuna kadar güncellenebilir.")
    st.caption("Keşif eşiği toplamda en az 30, iki alt dönemde ayrı ayrı en az 10 maçtır. Testte bu eşikle eleme yapılmaz. F1 ve F2 birinci ve ikinci favoridir. Seçilen barem 10 sayılıktır.")
    left,right=st.columns(2)
    target=left.selectbox("Hedef",["Tümü","F1","F2"])
    scope=right.selectbox("Keşif grubu",["Tüm koşullar","Eşiği geçenler","Eşiği geçen %55–60"])
    query=st.text_input("Koşul veya kod ara",placeholder="Ör. K0001 veya 6+ fark")
    if target!="Tümü":
        rows=rows[rows.hedef==target]
    if scope!="Tüm koşullar":
        rows=rows[rows.main]
        if scope.endswith("60"):
            rows=rows[rows.base.between(55,60)]
    if query.strip():
        rows=rows[(rows.key+" "+rows.kosul).str.casefold().str.contains(query.strip().casefold(),regex=False)]
    fields={"key":"Kod","hedef":"Hedef","kosul":"Koşul","n":"Keşif n","isabet":"Keşif doğru","base":"Keşif %"}
    if result:
        fields.update(test_n="Test n",test_h="Test doğru",test="Test %",diff="Fark (puan)",low="%95 alt",high="%95 üst")
    table=rows[list(fields)].rename(columns=fields)
    st.caption(f"{len(rows)} koşul · Sürüm {FINGERPRINT[:12]}")
    st.dataframe(table.round(2),hide_index=True,height=480)
    st.download_button("Karşılaştırma CSV" if result else "Keşif CSV",table.to_csv(index=False).encode("utf-8-sig"),lg+"_kosullar.csv","text/csv")
    st.caption("Koşullar aynı maçları içerebilir. Satırları toplamayın. Testte sıfır gözlem varsa yüzde boş kalır. Wilson %95 aralıkları çoklu karşılaştırmalar için düzeltilmemiştir.")
    with st.expander("Ölçüm yöntemi"):
        st.write("NBA 35. ve EuroLeague 29. dakika kapanışında en az iki geçerli fiyat aranır. Oran aralıklarında alt sınır dahil, üst sınır hariçtir. Eşit fiyatlı sıralar ve açık uçlu hedefler ilgili hesaplamadan çıkarılır. Uzatma dahildir.")
        st.write("Önceki fiyat, bir önceki dakikanın favorisinin aynı baremdeki fiyatıdır. Geçişler ardışık dakikaların ilk geçerli gözlemlerine dayanır. Son favori ise son dakikanın ilk gözlemiyle kapanışın karşılaştırmasıdır.")
