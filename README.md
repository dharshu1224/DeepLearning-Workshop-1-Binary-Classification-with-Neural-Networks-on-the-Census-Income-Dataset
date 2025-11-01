# DeepLearning-Workshop-1-Binary-Classification-with-Neural-Networks-on-the-Census-Income-Dataset

# Name:Dharshini
# Reg no:212224230061

# AIM:
To build a binary classification model using PyTorch to predict whether an individual earns more than $50,000 annually.

# PROGRAM:

```
import torch
import torch.nn as nn


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
%matplotlib inline

df = pd.read_csv('/content/income.csv')
print(len(df))
df.head()

df['label'].value_counts()

df.columns
cat_cols = ['sex', 'education', 'marital-status', 'workclass', 'occupation']
cont_cols = ['age', 'hours-per-week']
y_col = ['label']

for col in cat_cols:
    df[col] = df[col].astype('category')

df = shuffle(df, random_state=101)
df.reset_index(drop=True, inplace=True)
df.head()

cat_szs = [len(df[col].cat.categories) for col in cat_cols]
emb_szs = [(size, min(50, (size+1)//2)) for size in cat_szs]
print(emb_szs)



cats = np.stack([df[col].cat.codes.values for col in cat_cols], axis=1)

# RUN THIS CODE TO COMPARE RESULTS
cats[:5]


cats = torch.tensor(cats, dtype=torch.int64)
print(cats[:5])



conts = np.stack([df[col].values for col in cont_cols], axis=1)
conts[:5]

# RUN THIS CODE TO COMPARE RESULTS
conts = torch.tensor(conts, dtype=torch.float32)
print(conts.dtype)

y = torch.tensor(df[y_col].values, dtype=torch.int64).flatten()
# CODE HERE
b = 30000 # suggested batch size
t = 5000  # suggested test size

cat_train = cats[:b-t]
cat_test = cats[b-t:]
con_train = conts[:b-t]
con_test = conts[b-t:]
y_train = y[:b-t]
y_test = y[b-t:]

class TabularModel(nn.Module):

    def __init__(self, emb_szs, n_cont, out_sz, layers, p=0.5):
        # Call the parent __init__
        super().__init__()
        
        # Set up the embedding, dropout, and batch normalization layer attributes
        self.embeds = nn.ModuleList([nn.Embedding(ni, nf) for ni,nf in emb_szs])
        self.emb_drop = nn.Dropout(p)
        self.bn_cont = nn.BatchNorm1d(n_cont)
        
        # Assign a variable to hold a list of layers
        layerlist = []
        
        # Assign a variable to store the number of embedding and continuous layers
        n_emb = sum((nf for ni,nf in emb_szs))
        n_in = n_emb + n_cont
        
        # Iterate through the passed-in "layers" parameter (ie, [200,100]) to build a list of layers
        for i in layers:
            layerlist.append(nn.Linear(n_in,i)) 
            layerlist.append(nn.ReLU(inplace=True))
            layerlist.append(nn.BatchNorm1d(i))
            layerlist.append(nn.Dropout(p))
            n_in = i
        layerlist.append(nn.Linear(layers[-1],out_sz))
        
        # Convert the list of layers into an attribute
        self.layers = nn.Sequential(*layerlist)
    
    def forward(self, x_cat, x_cont):
        # Extract embedding values from the incoming categorical data
        embeddings = []
        for i,e in enumerate(self.embeds):
            embeddings.append(e(x_cat[:,i]))
        x = torch.cat(embeddings, 1)
        # Perform an initial dropout on the embeddings
        x = self.emb_drop(x)
        
        # Normalize the incoming continuous data
        x_cont = self.bn_cont(x_cont)
        x = torch.cat([x, x_cont], 1)
        
        # Set up model layers
        x = self.layers(x)
        return x

torch.manual_seed(33)

model = TabularModel(emb_szs=emb_szs, n_cont=len(cont_cols), out_sz=2, layers=[50], p=0.4)
# RUN THIS CODE TO COMPARE RESULTS
model

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
import time
start_time = time.time()

epochs = 300
losses = []

for i in range(epochs):
    i+=1
    y_pred = model(cat_train, con_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss)
    
    if i%25 == 1:
        print(f'epoch: {i:3}  loss: {loss.item():10.8f}')

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(f'epoch: {i:3}  loss: {loss.item():10.8f}') # print the last line
print(f'\nDuration: {time.time() - start_time:.0f} seconds')

losses = [l.item() if torch.is_tensor(l) else l for l in losses]
plt.plot(np.array(losses, dtype=float))
plt.ylabel("Cross Entropy Loss")
plt.xlabel("Epoch")
plt.title("Model Training Loss")
plt.show()

with torch.no_grad():
    y_val = model(cat_test, con_test)
    loss = criterion(y_val, y_test)

# RUN THIS CODE TO COMPARE RESULTS
print(f'CE Loss: {loss:.8f}')

correct = 0
for i in range(len(y_test)):
    if torch.argmax(y_val[i]).item() == y_test[i].item():
        correct += 1
print(f"{correct} out of {len(y_test)} = {100 * correct / len(y_test):.2f}% correct")

def predict_income(model, encoders, cont_inputs, cat_inputs):
    model.eval()
    cat_tensor = torch.tensor([cat_inputs], dtype=torch.int64)
    cont_tensor = torch.tensor([cont_inputs], dtype=torch.float32)
    with torch.no_grad():
        output = model(cat_tensor, cont_tensor)
        pred = torch.argmax(output, dim=1).item()
    return pred
# Example mappings 
sex_d = {'Female': 0, 'Male': 1}
education_d = {
    '3': 0, '4': 1, '5': 2, '6': 3, '6': 4, '8': 5, '12': 6,
    'HS-grad': 7, 'Some-college': 8, 'Assoc-voc': 9, 'Assoc-acdm': 10, 'Bachelors': 11,
    'Masters': 12, 'Prof-school': 13, 'Doctorate': 14
}
marital_d = {'Divorced': 0, 'Married': 1, 'Married-spouse-absent': 2, 'Never-married': 3, 'Separated': 4, 'Widowed': 5}
workclass_d = {'Federal-gov': 0, 'Local-gov': 1, 'Private': 2, 'Self-emp': 3, 'State-gov': 4}
occupation_d = {'Adm-clerical': 0, 'Craft-repair': 1, 'Farming-fishing': 2, 'Handlers-cleaners': 3,
                'Machine-op-inspct': 4, 'Other-service': 5, 'Prof-specialty': 6, 'Protective-serv': 7,
                'Sales': 8, 'Tech-support': 9, 'Transport-moving': 10}

# Get inputs from user, convert and encode
age = int(input("What is the person's age? (18-90) "))
sex = sex_d[input("What is the person's sex? (Male/Female) ").capitalize()]
education = education_d[input("What is the person's education level? ").strip()]
marital = marital_d[input("What is the person's marital status? ").strip()]
workclass = workclass_d[input("What is the person's workclass? ").strip()]
occupation = occupation_d[input("What is the person's occupation? ").strip()]
hours_per_week = int(input("How many hours/week are worked? (20-90) "))

cat_inputs = [sex, education, marital, workclass, occupation]
cont_inputs = [age, hours_per_week]

predicted_label = predict_income(model, None, cont_inputs, cat_inputs)

print(f"\nThe predicted label is {predicted_label}")

```

# OUTPUT:

# HEAD:

<img width="1101" height="263" alt="image" src="https://github.com/user-attachments/assets/e815a916-7c27-4f57-accd-15a66ce5a8d4" />

# COUNT

<img width="192" height="211" alt="image" src="https://github.com/user-attachments/assets/5cdd3522-0ab5-4fc6-84fc-b73ca1468544" />

# COLUMNS:

<img width="767" height="83" alt="image" src="https://github.com/user-attachments/assets/766cb9bb-bd69-44d4-bdb7-a7dae1d6508f" />

# Y_COL:

<img width="278" height="88" alt="image" src="https://github.com/user-attachments/assets/288fd12e-d1e6-44a4-96b6-2dfd80f93412" />

# EMB_SNS:

<img width="432" height="52" alt="image" src="https://github.com/user-attachments/assets/119de27f-7258-432e-ae20-fef57b310a75" />

# ARRAY:

<img width="503" height="123" alt="image" src="https://github.com/user-attachments/assets/e23e5900-92e9-455d-87ee-0c213125e62f" />

# EPOCH:

<img width="342" height="321" alt="image" src="https://github.com/user-attachments/assets/bf79612c-668b-4bcc-af16-aab9c5c8a2da" />

# MODEL TRAINING LOSS:

<img width="686" height="522" alt="image" src="https://github.com/user-attachments/assets/53bed19e-bb9b-4a36-9a67-8b66b2bbf7d7" />

# PREDICTED LABEL:

<img width="606" height="225" alt="image" src="https://github.com/user-attachments/assets/8e694a4b-7dc2-45a5-b1e5-86b9bab8fdc3" />

# CE LOSS:

<img width="228" height="59" alt="image" src="https://github.com/user-attachments/assets/020dcdc3-3e62-47ee-9108-94e4d49cd2e8" />


# RESULTS:

Thus building a binary classification model using PyTorch to predict whether an individual earns more than $50,000 annually has been done.
