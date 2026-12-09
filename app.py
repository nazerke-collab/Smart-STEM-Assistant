import streamlit as st
import pandas as pd
from model import *
st.set_page_config(page_title='Smart STEM Assistant',layout='wide')
st.title('Smart STEM Assistant | ML-STEM')
st.caption('Синтетикалық деректермен оқытылған прототип. Баға мұғалім шешімін алмастырмайды.')
a,b,c,d=st.tabs(['Кеңесші','STEM тапсырмасы','Бағалау','Аналитика'])
with a:
    q=st.text_input('Сұрағыңыз')
    if q: st.write(answer(q))
with b:
    key=st.selectbox('Тақырып',list(TASKS)); name,question,expected,explanation=TASKS[key]
    st.subheader(name); st.write(question)
    response=st.text_input('Жауап',key=key)
    if st.button('Тексеру'):
        st.write('Дұрыс!' if response.lower().replace(' ','').strip()==expected else 'Эталонмен салыстырыңыз: '+expected); st.info(explanation)
with c:
    names=['Логикалық-алгоритмдік','Деректермен жұмыс','Зерттеушілік','Инженерлік-жобалық','Шығармашылық']
    v=[st.slider(n,0,4,2) for n in names]
    st.metric('ML болжамы',predict(v)); st.write('Рубрика деңгейі:',rubric(v)); st.write('Ұсыныс:',ADVICE[v.index(min(v))]); st.bar_chart(pd.Series(v,index=names))
    upload=st.file_uploader('CSV: logic,data,research,engineering,creativity',type='csv')
    if upload:
        try:
            df=pd.read_csv(upload); x=df[FEATURES].apply(pd.to_numeric)
            if not ((x>=0)&(x<=4)&(x%1==0)).all().all(): raise ValueError('0–4 бүтін ұпай қажет')
            df['prediction']=model.predict(x); st.dataframe(df); st.download_button('Нәтижені сақтау',df.to_csv(index=False).encode('utf-8-sig'),'results.csv')
        except Exception as e: st.error(str(e))
with d:
    pred=model.predict(test[FEATURES]); st.metric('Тест дәлдігі',f'{accuracy_score(test.level,pred):.0%}'); st.dataframe(pd.DataFrame(confusion_matrix(test.level,pred,labels=LABELS),index=LABELS,columns=LABELS)); st.bar_chart(test.level.value_counts())
