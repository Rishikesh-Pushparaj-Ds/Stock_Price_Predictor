#!/usr/bin/env python
# coding: utf-8

# In[1]:


import yfinance as yf
import pandas as pd


# In[2]:


stock = yf.download(
    "AAPL",
    start="2020-01-01",
    end="2025-01-01"
)

print(stock.head())


# In[3]:


print(stock.shape)


# In[4]:


stock.head(10)


# In[7]:


import os

os.makedirs("data", exist_ok=True)

stock.to_csv("data/apple_stock.csv")


# In[8]:


import os
print(os.getcwd())


# In[9]:


df = pd.read_csv("data/apple_stock.csv")
df.head()


# In[10]:


df = pd.read_csv("data/apple_stock.csv", skiprows=2)
df.head()


# In[11]:


stock.isnull().sum()


# In[12]:


import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
plt.plot(stock['Close'])
plt.title("Apple Stock Closing Price")
plt.xlabel("Days")
plt.ylabel("Price")
plt.show()


# In[13]:


print(stock.columns)


# In[14]:


X = stock[['Open', 'High', 'Low', 'Volume']]
y = stock['Close']


# In[15]:


print(X.head())
print(y.head())


# In[16]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# In[17]:


from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully")


# In[18]:


y_pred = model.predict(X_test)

print(y_pred[:5])


# In[19]:


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# In[21]:


print(y_test.shape)
print(y_pred.shape)


# In[22]:


print(type(y_test))
print(type(y_pred))


# In[23]:


comparison = pd.DataFrame({
    'Actual': y_test.squeeze(),
    'Predicted': y_pred.squeeze()
})

comparison.head()


# In[24]:


comparison = pd.DataFrame({
    'Actual': y_test.values.flatten(),
    'Predicted': y_pred.flatten()
})

comparison.head(10)


# In[25]:


print(stock.columns)


# In[26]:


print(type(stock['Close']))


# In[27]:


import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

plt.plot(comparison['Actual'][:100], label='Actual')

plt.plot(comparison['Predicted'][:100], label='Predicted')

plt.legend()

plt.title('Actual vs Predicted Stock Prices')

plt.show()


# In[28]:


stock['Next_Close'] = stock['Close'].shift(-1)


# In[29]:


stock[['Close', 'Next_Close']].head()


# In[30]:


stock.dropna(inplace=True)


# In[31]:


X = stock[['Open', 'High', 'Low', 'Volume']]

y = stock['Next_Close']


# In[32]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# In[33]:


from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)


# In[34]:


y_pred = model.predict(X_test)


# In[35]:


from sklearn.metrics import r2_score

print("R² Score:", r2_score(y_test, y_pred))


# In[36]:


from sklearn.ensemble import RandomForestRegressor


# In[37]:


rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("Random Forest Model Trained Successfully")


# In[38]:


rf_pred = rf_model.predict(X_test)


# In[39]:


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

rf_mae = mean_absolute_error(y_test, rf_pred)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

rf_r2 = r2_score(y_test, rf_pred)

print("Random Forest Results")
print("MAE :", rf_mae)
print("RMSE:", rf_rmse)
print("R² Score:", rf_r2)


# In[41]:


lr_r2 = r2_score(y_test, y_pred)

comparison = {
    "Linear Regression": lr_r2,
    "Random Forest": rf_r2
}

print(comparison)


# In[42]:


import matplotlib.pyplot as plt

models = ['Linear Regression', 'Random Forest']
scores = [lr_r2, rf_r2]

plt.figure(figsize=(8,5))
plt.bar(models, scores)

plt.title("Model Comparison")
plt.ylabel("R² Score")

plt.show()


# In[43]:


importance = rf_model.feature_importances_

features = X.columns

for feature, score in zip(features, importance):
    print(feature, ":", score)


# In[45]:


features = [col[0] for col in X.columns]

plt.figure(figsize=(8,5))
plt.bar(features, importance)
plt.title("Feature Importance")
plt.show()


# In[46]:


print("Linear Regression R²:", lr_r2)
print("Random Forest R²:", rf_r2)


# In[ ]:




