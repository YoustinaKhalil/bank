# Project A — Who should we call?

## The situation

You work for a Portuguese bank. The bank sells a **term deposit** — a savings
product where the customer locks money away for a fixed period.

The way it is sold today: a call centre phones customers and offers it. Most
say no. Each call costs money and staff time.

Your team has been given the record of **45,211 past calls**, including
whether the customer eventually subscribed.

**Your job:** build a model that tells the call centre **who to phone
tomorrow morning**, so they stop wasting calls on people who will say no.

## The data

`bank_marketing.csv` — 45,211 rows, 17 columns.

Target column: **`subscribed`** (`yes` / `no`).

A few columns explained:

| column | meaning |
|---|---|
| `age`, `job`, `marital`, `education` | about the customer |
| `balance` | average yearly bank balance, in euros |
| `housing`, `loan` | does the customer have a housing loan / personal loan |
| `contact`, `day`, `month` | how and when they were contacted |
| `duration` | how long the call lasted, in seconds |
| `campaign` | how many times this customer was contacted in this campaign |
| `pdays`, `previous`, `poutcome` | about previous campaigns |

## Loading it

This is the only code you are given. Everything after it is yours.

```python
import pandas as pd

df = pd.read_csv("bank_marketing.csv")
y = (df["subscribed"] == "yes").astype(int)

print(df.shape)
df.head()
```

---

## What to deliver

Every group delivers the same six things, whichever project they chose. Keep
them in this order.

### 1. The data

Rows, columns, missing values, and **what fraction of customers subscribed**.

### 2. The do-nothing baseline

Before you build anything:

> **If you predicted the most common answer for every single customer, what
> accuracy would you get?**

Write that number down. It is the number your model has to beat. Every
accuracy you report later means nothing on its own — it only means something
next to this one.

### 3. At least two models

Use anything from the course. Say which you chose and why.

### 4. The results table

For each model: **accuracy, precision, recall, F1**. All four. Not just
accuracy.

### 5. Your top 5 features

Print the five columns your best model relies on most.

Then, for **each one**, write one line: does it make sense that this column
predicts the answer?

### 6. The two closing questions

- **What is your model actually worth compared to doing nothing?**
- **Where does it fail worst, and who pays for that failure?**

---

## And one question only this project has to answer

Your manager is happy with your model and wants to use it **tomorrow morning**
to pick who the call centre phones.

Go through every column you used, one by one, and ask:

> **Would we actually know this value before the call happens?**

Report what you find, and then answer honestly: **can this model be used the
way your manager wants?**

If your answer changes your results, report both versions and say which one
you would put in front of the bank.
