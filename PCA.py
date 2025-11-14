from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn import datasets

iris = datasets.load_iris()
previsores = iris.data
classe = iris.target
#print(previsores)

#Dimensionammento de características
sc = StandardScaler()
previsores = sc.fit_transform(previsores)
#print(previsores)

#Dividindo os dados em Treino e Teste
x_treinamento, x_teste, y_treinamento, y_teste = train_test_split(previsores, classe, test_size=0.3, random_state=123)
floresta = RandomForestClassifier(n_estimators=100, random_state= 1234)
floresta.fit(x_treinamento, y_treinamento)
previsoes = floresta.predict(x_teste)
taxa_acerto = accuracy_score(y_teste, previsoes)
#print(taxa_acerto)

#Usando o PCA
pca= PCA(n_components=3)
previsores = pca.fit_transform(previsores)

x_treinamento, x_teste, y_treinamento, y_teste = train_test_split(previsores, classe, test_size=0.3, random_state=123)
floresta = RandomForestClassifier(n_estimators=100, random_state= 1234)
floresta.fit(x_treinamento, y_treinamento)
previsoes = floresta.predict(x_teste)
taxa_acerto = accuracy_score(y_teste, previsoes)
print(taxa_acerto)