# -*- coding: utf-8 -*-
"""
Created on Sat Apr 25 11:10:15 2026

@author: User
"""

import pandas as pd 
import matplotlib.pyplot as plt

housing = pd.read_csv("Housing.csv")

# Alap áttekintés
housing.shape
housing.info()
housing.isna().sum()


# hiányzó értékekkel rendelkező sorok törlése
housing=housing.dropna()
housing = housing.reset_index(drop=True)

# outlierek és eltüntetésük
housing.describe()
housing["bedrooms"].nlargest(2)
housing["area"].nlargest(2)
housing["price"].nsmallest(2)
housing = housing[housing['bedrooms'] < 10]
housing = housing[housing['area'] < 20000]
housing = housing[housing['price'] > 0]
housing = housing.reset_index(drop=True)



# a kategóriák konzisztens reprezentációja (pl. True/False vagy 0/1 formátumban) 
housing['mainroad'] = housing['mainroad'].map({'yes': 1, 'no': 0, 'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0})
housing['guestroom'] = housing['guestroom'].map({'yes': 1, 'no': 0, 'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0})
housing['basement'] = housing['basement'].map({'yes': 1, 'no': 0, 'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0})
housing['hotwaterheating'] = housing['hotwaterheating'].map({'yes': 1, 'no': 0, 'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0})
housing['airconditioning'] = housing['airconditioning'].map({'yes': 1, 'no': 0, 'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0})
housing['prefarea'] = housing['prefarea'].map({'yes': 1, 'no': 0, 'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0})

housing
# esetleges elírások vagy inkonzisztens adatok javítása 
housing.groupby('furnishingstatus').size()
housing['furnishingstatus'] = housing['furnishingstatus'].map({'furnishedd': 'furnished',
                                                               'szemi-furnished':'semi-furnished',
                                                               'furnished': 'furnished',
                                                               'semi-furnished': 'semi-furnished',
                                                               'unfurnished': 'unfurnished'})
# 1. rész - Üzleti elemzés
housing["price"].hist(bins=30)

# Mely tényezők vannak a legnagyobb hatással az ingatlanok árára 
corr = housing.corr(numeric_only=True)["price"].drop("price").sort_values(ascending=False)
corr
plt.figure(figsize=(8,6))
plt.bar(corr.index, corr.values)
plt.xticks(rotation=45)
plt.title("Korrelációk a price változóval")
plt.ylabel("Korreláció")


high = housing[housing["price"] >= housing["price"].quantile(0.75)]
high.mean(numeric_only=True)
high["airconditioning"].mean()
high["prefarea"].mean()
high["furnishingstatus"].value_counts(normalize=True)

# milyen jellemzőkkel rendelkező ingatlanok értékesíthetők magasabb áron 
high = housing[housing["price"] >= housing["price"].quantile(0.75)]

mean_all = housing.mean(numeric_only=True)
mean_high = high.mean(numeric_only=True)

compare_rel = (mean_high - mean_all) / mean_all
compare_rel = compare_rel.drop("price")

plt.figure(figsize=(8,6))
plt.bar(compare_rel.index, compare_rel.values)
plt.xticks(rotation=45)
plt.title("Drága ingatlanok relatív eltérése az átlagtól")
plt.ylabel("Relatív eltérés (%)")

# A relatív összehasonlítás alapján a magasabb áron értékesített ingatlanok nem csupán nagyobbak, 
# hanem jelentősen eltérő jellemzőkkel rendelkeznek az átlagos ingatlanokhoz képest.

#A legerősebb különbség a légkondicionáló jelenlétében figyelhető meg, 
#       amely több mint kétszer olyan gyakori a drága ingatlanoknál.

# A preferált elhelyezkedés szintén kiemelkedő tényező, jelentős árprémiumot eredményezve.

# Az extra jellemzők, mint a vendégszoba vagy a speciális fűtési megoldások,
#       szintén jelentősen gyakoribbak a magas árkategóriában.

# A klasszikus tényezők, mint az alapterület vagy a szintek száma, továbbra is fontosak,
#        de relatív hatásuk kisebb az extra szolgáltatásokhoz képest.

# milyen jellemzők vezetnek alacsonyabb árhoz 
low = housing[housing["price"] <= housing["price"].quantile(0.25)]

mean_low = low.mean(numeric_only=True)
mean_all = housing.mean(numeric_only=True)

compare_low = (mean_low - mean_all) / mean_all
compare_low = compare_low.drop("price")

plt.figure(figsize=(8,6))
plt.bar(compare_low.index, compare_low.values)
plt.xticks(rotation=45)
plt.title("Olcsó ingatlanok relatív eltérése az átlagtól")
plt.ylabel("Relatív eltérés (%)")

# Az ilyen ingatlanok jelentősen ritkábban találhatók preferált elhelyezkedésű területeken.

# A légkondicionáló jelenléte jóval alacsonyabb arányú,
#        ami az egyik legerősebb árnövelő tényező hiányát jelzi.

# Az extra jellemzők, mint a vendégszoba vagy a parkolóhelyek, szintén kevésbé jellemzőek.

# Bár az alapterület és a komfortszint (pl. fürdőszobák száma) is alacsonyabb,
#        ezek hatása kisebb, mint a prémium jellemzők hiánya.

median=housing["price"].median()
housing["price"].min()
housing["price"].max()


from sklearn.linear_model import LinearRegression

# kategóriás változó dummyzása
housing_reg = pd.get_dummies(housing, columns=["furnishingstatus"], drop_first=True)

# X és y
X = housing_reg.drop("price", axis=1)
y = housing_reg["price"]

# modell
model = LinearRegression()
model.fit(X, y)

# koefficiensek
coeffs = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False)
print(coeffs)






from sklearn.linear_model import LinearRegression
import numpy as np

# --------------------------------------------------
# 1. REGRESSZIÓ ELŐKÉSZÍTÉS
# --------------------------------------------------

# kategóriás változó dummyzása
housing_reg = pd.get_dummies(housing, columns=["furnishingstatus"], drop_first=True)

# X és y
X = housing_reg.drop("price", axis=1)
y = housing_reg["price"]

# --------------------------------------------------
# 2. MODELL TANÍTÁSA
# --------------------------------------------------

model = LinearRegression()
model.fit(X, y)

# koefficiensek
coeffs = pd.Series(model.coef_, index=X.columns)

# abszolút érték szerinti rendezés (hatás erőssége)
coeffs_sorted = coeffs.reindex(coeffs.abs().sort_values(ascending=False).index)

print("Koefficiensek (hatás az árra):")
print(coeffs_sorted)

# --------------------------------------------------
# 3. 1. KÉRDÉS:
# Mely tényezők hatnak legjobban az árra?
# --------------------------------------------------

top_factors = coeffs_sorted.head(5)

print("\nLegnagyobb hatású tényezők:")
print(top_factors)

# --------------------------------------------------
# 4. 2. KÉRDÉS:
# Mi növeli az árat?
# --------------------------------------------------

positive_effects = coeffs.sort_values(ascending=False)

print("\nÁrat növelő tényezők:")
print(positive_effects.head(10))

# --------------------------------------------------
# 5. 3. KÉRDÉS:
# Mi csökkenti az árat?
# --------------------------------------------------

negative_effects = coeffs.sort_values()

print("\nÁrat csökkentő tényezők:")
print(negative_effects.head(10))

# --------------------------------------------------
# 6. MODELL MINŐSÉG (opcionális, de erősen ajánlott)
# --------------------------------------------------

r2 = model.score(X, y)
print("\nR^2 (magyarázott variancia):", r2)
