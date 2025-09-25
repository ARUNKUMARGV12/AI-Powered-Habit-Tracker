import pandas as pd
from scipy.io import arff
data = arff.loadarff('eating.arff')
train= pd.DataFrame(data[0])
train.head()
catCols = [col for col in train.columns if train[col].dtype=="O"]
catCols[:5]
train[catCols]=train[catCols].apply(lambda x: x.str.decode('utf8'))
train.head()
train.to_csv('eating.csv',index=False)