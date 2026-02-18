#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import Libraries

import numpy as np
import pandas as pd


# In[2]:


# Import Dataset
df=pd.read_csv("./data/sms.csv")


# In[3]:


df.head()


# In[4]:


df=df.rename(columns={'type':'label','text':'message'})
df.head()


# In[5]:


df.info()


# In[6]:


df.describe()


# In[7]:


df['label']=df['label'].map({'ham':0, 'spam':1})
df


# In[8]:


import matplotlib.pyplot as plt
import seaborn as sns
import warnings
get_ipython().run_line_magic('matplotlib', 'inline')
warnings.filterwarnings('ignore')


# In[9]:


plt.figure(figsize=(10,8))
sns.countplot(df,x='label',palette="Set2")
plt.title('Countplot for Ham vs Spam',fontweight='bold',fontsize=12)
plt.xlabel('Is the SMS Spam')
plt.ylabel('Count')
plt.tight_layout()
plt.show()


# In[12]:


# From countplot we can see that our data is imbalanced so we have to balance it using Ovversampling
# Feature Engineering - Upsampling (Oversampling)

only_spam=df[df['label']==1]
only_spam


# In[13]:


print('No of Spam SMS:', len(only_spam))
print('No of Ham SMS:', len(df)-len(only_spam))


# In[14]:


# 4825/747 = 6
count=int((df.shape[0] - only_spam.shape[0])/only_spam.shape[0])

for i in range(0,count-1):
    df=pd.concat([df,only_spam])

plt.figure(figsize=(10,8))
sns.countplot(df,x='label',palette="Set2")
plt.title('Countplot for Ham vs Spam',fontweight='bold',fontsize=12)
plt.xlabel('Is the SMS Spam')
plt.ylabel('Count')
plt.tight_layout()
plt.show()


# In[47]:


# Feature Engineering - Feature Extraction and Selection

# 1. Word Count

df['word_count']=df['message'].apply(lambda x:len(x.split()))

fig,axes=plt.subplots(1,2,figsize=(12,6))
axes=axes.flatten()
colors=['green','orange']
labels = ['Ham', 'Spam']

for i in range(2):
    data_subset = df[df['label'] == i]['word_count']
    sns.histplot(data_subset, bins=20, color=colors[i], ax=axes[i],kde=True)
    axes[i].set_title(f'Distribution of word_count for {labels[i]} SMS', 
                      fontweight='bold', fontsize=14)
    
plt.suptitle('Histograms for word_count',fontweight='bold',fontsize=20)
plt.tight_layout()
plt.show()


# In[57]:


# 2. Contains Currency symbol or not

def currency_present(data):
    currency_symbol=['₹','$','€','¥','£']
    for cur in currency_symbol:
        if cur in data:
            return 1
    return 0

df["contains_currency_symbols"]=df["message"].apply(currency_present)

# Countplot for contain_currency_symbols

plt.figure(figsize=(10,10))
sns.countplot(df,x='contains_currency_symbols',hue="label")
plt.title('Countplot for Containing Currency Symbol',fontweight='bold',fontsize=12)
plt.xlabel('Does SMS contain any currency symbol?')
plt.xticks(ticks=[0, 1], labels=['Ham vs Spam', 'Currency in Ham vs Spam'])
plt.ylabel('Count')
plt.legend(labels=["Ham","Spam"],loc=9)
plt.tight_layout()
plt.show()


# In[58]:


# 3.Containing Numbers or not

# We have to use ASCII value for detection as 'message' format is string

def contain_numbers(data):
    for num in data:
        if ord(num) >=48 and ord(num)<=57:
            return 1

    return 0

df["contains_number"]=df['message'].apply(contain_numbers)

# Countplot for contains_number

plt.figure(figsize=(10,10))
sns.countplot(df,x='contains_number',hue="label")
plt.title('Countplot for Containing Numbers',fontweight='bold',fontsize=12)
plt.xlabel('Does SMS contain any number?')
plt.xticks(ticks=[0, 1], labels=['Ham vs Spam', 'Number in Ham vs Spam'])
plt.ylabel('Count')
plt.legend(labels=["Ham","Spam"],loc=9)
plt.tight_layout()
plt.show()


# In[59]:


# Data Cleaning

import nltk
import re
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')


# In[65]:


corpus=[]
wnl=WordNetLemmatizer()

for sms in list(df.message):
    message=re.sub(pattern='[^a-zA-Z]' , repl=' ', string=sms) # Filtering for special characters and number
    message=message.lower()
    words=message.split() # Tokenizer
    filtered_words=[word for word in words if word not in set(stopwords.words('english'))]
    lemm_words=[wnl.lemmatize(word) for word in filtered_words]
    message=' '.join(lemm_words)

    corpus.append(message)

corpus


# In[72]:


# Creating the Bag of Words Model

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf=TfidfVectorizer(max_features=500)
vectors=tfidf.fit_transform(corpus).toarray()
feature_names=tfidf.get_feature_names_out()

X=pd.DataFrame(vectors,columns=feature_names)
y=df['label']



# In[74]:


from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report,confusion_matrix


# In[75]:


X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)


# In[76]:


X_train


# In[77]:


X_test


# In[79]:


# Naive Bayes Model
from sklearn.naive_bayes import MultinomialNB
mnb=MultinomialNB()

cv=cross_val_score(mnb,X,y,scoring='f1',cv=10)
print(round(cv.mean(),3))
print(round(cv.std(),3))

mnb.fit(X_train,y_train)
y_pred=mnb.predict(X_test)

print(classification_report(y_test,y_pred))


# In[81]:


cm=confusion_matrix(y_test,y_pred)
cm


# In[83]:


plt.figure(figsize=(10,8))
axis_labels=['ham','spam']

sns.heatmap(data=cm,xticklabels=axis_labels,yticklabels=axis_labels, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.5})

plt.title('Confusion Matrix of Multinomial Naive Bayes Model', fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Actual values')
plt.ylabel('predicted values')
plt.tight_layout()
plt.show()



# In[84]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix


# In[85]:


# Applying random forest to avoid overfitting

rf = RandomForestClassifier(random_state=42)

# Hyperparameter tuning for improving accuracy and f1 score

param_grid = {
    'n_estimators': [50, 100, 200],     
    'max_depth': [None, 10, 20, 30],      
    'min_samples_split': [2, 5, 10],       
    'min_samples_leaf': [1, 2, 4]          
}

grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, 
                           cv=5, n_jobs=-1, verbose=1, scoring='f1')

print("Tuning hyperparameters...")
grid_search.fit(X_train, y_train)


# In[86]:


best_rf = grid_search.best_estimator_
print(f"Best Parameters Found: {grid_search.best_params_}")


# In[87]:


cv_rf = cross_val_score(best_rf, X, y, scoring='f1', cv=10)
print(f"Mean CV F1 Score: {round(cv_rf.mean(), 3)}")
print(f"Std CV F1 Score: {round(cv_rf.std(), 3)}")


# In[88]:


# Generate predictions on the test set
y_pred_rf = best_rf.predict(X_test)


# In[89]:


print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))


# In[90]:


cm_rf = confusion_matrix(y_test, y_pred_rf)
print("Confusion Matrix:")
print(cm_rf)


# In[93]:


plt.figure(figsize=(10,8))
axis_labels=['ham','spam']

sns.heatmap(data=cm_rf,xticklabels=axis_labels,yticklabels=axis_labels, annot=True, fmt='.2f', cmap='Blues', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.5})

plt.title('Confusion Matrix Heatmap (Random Forest)', fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Predicted values')
plt.ylabel('Actual values')
plt.tight_layout()
plt.show()


# In[101]:


def predict_spam(sms,model):
    message=re.sub(pattern='[^a-zA-Z]' , repl=' ', string=sms) # Filtering for special characters and number
    message=message.lower()
    words=message.split() # Tokenizer
    filtered_words=[word for word in words if word not in set(stopwords.words('english'))]
    lemm_words=[wnl.lemmatize(word) for word in filtered_words]
    message=' '.join(lemm_words)
    temp=tfidf.transform([message]).toarray()
    return model.predict(temp)


# In[103]:


# Prediction 1 - Lottery text message
sample_message = 'IMPORTANT - You could be entitled up to £3,160 in compensation from mis-sold PPI on a credit card or loan. Please reply PPI for info or STOP to opt out.'

if predict_spam(sample_message,best_rf):
  print('Gotcha! This is a SPAM message.')
else:
  print('This is a HAM (normal) message.')


# In[105]:


# Prediction 2 - Casual text chat
sample_message = 'Came to think of it. I have never got a spam message before.'

if predict_spam(sample_message,best_rf):
  print('Gotcha! This is a SPAM message.')
else:
  print('This is a HAM (normal) message.')


# In[106]:


# Prediction 3 - Transaction confirmation text message
sample_message = 'Sam, your rent payment for Jan 19 has been received. $1,300 will be drafted from your wells Fargo Account ********234'

if predict_spam(sample_message,best_rf):
  print('Gotcha! This is a SPAM message.')
else:
  print('This is a HAM (normal) message.')

