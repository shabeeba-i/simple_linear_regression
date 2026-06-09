import pickle
# save panna model a load pandroo
loaded_model=pickle.load(open("final_model_linear.sav",'rb'))

#load pannathula model check pandroo 
result = loaded_model.predict([[0]])
print(result)