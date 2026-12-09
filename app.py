import streamlit as st
import pandas as pd
from model import *
from tutor import LESSONS, QUIZ, reply
st.set_page_config(page_title='Smart STEM Assistant',layout='wide')
st.title('Smart STEM Assistant | ML-STEM')
st.caption('Синтетикалық деректермен оқытылған прототип. Баға мұғалім шешімін алмастырмайды.')
a,b,c,d=st.tabs(['Кеңесші','STEM тапсырмасы','Бағалау','Аналитика'])
with a:
    st.subheader('ML Tutor — оқушының оқу көмекшісі')
    st.caption('Машиналық оқыту тақырыптарына арналған білім қоры. Кеңесші сұраққа ең жақын тақырыпты мәтіндік ML әдісімен іздейді; генеративті ЖИ емес.')
    topic=st.selectbox('Тақырыпты таңдап, қысқаша теорияны оқыңыз',list(LESSONS))
    definition,example,steps=LESSONS[topic]
    st.info(definition)
    st.markdown('**STEM мысалы:** '+example)
    st.markdown('**Қолдану қадамдары:** '+steps)
    if 'chat' not in st.session_state: st.session_state.chat=[]
    for role,msg in st.session_state.chat:
        with st.chat_message(role): st.markdown(msg)
    q=st.chat_input('Мысалы: Классификация не үшін қолданылады?',key='tutor_chat')
    if q:
        st.session_state.chat.extend([('user',q),('assistant',reply(q))]); st.rerun()
    if st.button('Сұхбатты тазарту'):
        st.session_state.chat=[]; st.rerun()
with b:
    st.subheader('STEM практикумы')
    topic=st.selectbox('Алгоритмді таңдаңыз',list(QUIZ),key='practice_topic')
    questions=QUIZ[topic]
    with st.form('quiz_'+topic):
        answers=[st.radio(q,opts,index=None,key=f'{topic}_{i}') for i,(q,opts,correct,why) in enumerate(questions)]
        submitted=st.form_submit_button('Жауаптарды тексеру')
    if submitted:
        if any(v is None for v in answers): st.warning('Барлық сұраққа жауап беріңіз.')
        else:
            score=sum(v==opts[correct] for v,(q,opts,correct,why) in zip(answers,questions))
            st.metric('Нәтиже',f'{score}/{len(questions)}')
            for i,(v,(q,opts,correct,why)) in enumerate(zip(answers,questions),1):
                (st.success if v==opts[correct] else st.warning)(f'{i}. '+('Дұрыс. ' if v==opts[correct] else 'Дұрыс жауап: '+opts[correct]+'. ')+why)
            st.info('Бұл жаттығу нәтижесі; STEM-құзыреттіліктің ресми бағасын мұғалім қояды.')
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
