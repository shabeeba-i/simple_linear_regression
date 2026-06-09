#pandas athuku import pandrona, it is a lib contains n no.of function. It handle the  database relate things
import pandas as pd
dataset = pd.read_csv("salary.csv")
print(dataset)

#independent input var athula csv la eruku yr of exp value assign pandro
independent = dataset [["Year of Experience"]]
print (independent)

#dependent output var, csv la eruka o/p ah assign pandroo
dependent = dataset [["Salary"]]
print(dependent)

# enga train set and test set split padroo
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test =train_test_split(independent,dependent,test_size =0.30, random_state =0)

#enga train set ah train pandroo
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train,y_train)

#train pannatha vechu formula la constant value kandupidikuroo slope and bias
weight = regressor.coef_
print(weight)
bias = regressor.intercept_
print(bias)

#kandupidicha value va test set ooda i/p value substitue panni o\p predict pandroo
y_pred =regressor.predict(x_test)

#predict panna value crt ah nu evaluate panna R2 method use pandroo
from sklearn.metrics import r2_score
r_score =r2_score(y_pred,y_test)
print(r_score)

#create panna model ah predition crt ah erutha save pandro
import pickle
filename ="final_model_linear.sav"
pickle.dump(regressor,open(filename,'wb'))

# save panna model a load pandroo
loaded_model=pickle.load(open("final_model_linear.sav",'rb'))

#load panna model check pandroo 
result = loaded_model.predict([[27]])
print(result)