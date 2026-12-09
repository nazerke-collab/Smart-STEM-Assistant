import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
FEATURES=['logic','data','research','engineering','creativity']
LABELS=['Төмен','Орта','Жоғары']
ADVICE=['Алгоритмді қадамдарға бөліп, блок-схема құр.','Деректерді кестеге жинап, графикпен салыстыр.','Болжам құрып, бір айнымалыны өзгертіп тексер.','Прототип жасап, сынақ нәтижесін тірке.','Екі балама шешім ұсын және салыстыр.']
TASKS={'classification':('Өсімдікті суару','Топырақ ылғалдылығы 20%, шегі 35%. Суару керек пе?','иә','Ылғалдылық шектен төмен болғандықтан суару керек.'),'regression':('Температура болжамы','2 минутта 24°C, 4 минутта 28°C. Сызықтық өзгерісте 6 минутта неше °C?','32','Әр минутта 2°C өседі: 28+4=32.'),'clustering':('Датчик деректерін топтау','2, 3, 20, 21 мәндерін екі топқа бөл.','2,3;20,21','Жақын мәндер бір топқа біріктіріледі.')}
def rubric(x):
    s=sum(x)
    return LABELS[0 if s<=9 else 1 if s<=15 else 2]
def build():
    rng=np.random.default_rng(42)
    centers=rng.integers(0,5,size=(300,1))
    x=np.clip(centers+rng.integers(-2,3,size=(300,5)),0,4)
    df=pd.DataFrame(x,columns=FEATURES); df['level']=[rubric(row) for row in x]
    train,test=train_test_split(df,test_size=.2,random_state=42,stratify=df.level)
    model=DecisionTreeClassifier(max_depth=4,random_state=42).fit(train[FEATURES],train.level)
    return model,train,test
model,train,test=build()
def predict(values):
    return model.predict(pd.DataFrame([values],columns=FEATURES))[0]
def answer(question):
    q=question.lower()
    keys={'classification':['классиф','жікт','суар'],'regression':['регресс','температур','болжа'],'clustering':['кластер','топта']}
    for key,words in keys.items():
        if any(w in q for w in words): return TASKS[key][3]
    return 'Классификация, регрессия немесе кластерлеу туралы нақты сұрақ қойыңыз.'
if __name__=='__main__':
    train.to_csv('train.csv',index=False); test.to_csv('test.csv',index=False)
    pred=model.predict(test[FEATURES]); print('accuracy',accuracy_score(test.level,pred)); print(confusion_matrix(test.level,pred,labels=LABELS)); print(test.assign(pred=pred).query('level != pred').head()); print([(v,rubric(v),predict(v)) for v in [[1,1,1,1,1],[2,3,2,2,3],[4,4,3,4,3]]])
