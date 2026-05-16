import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# ---------------- LOAD DATA ----------------
df = pd.read_csv("CEAS_08_small.csv")

df = df.drop_duplicates()

df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")
df["receiver"] = df["receiver"].fillna("")

# ---------------- FEATURES ----------------
df["subject_length"] = df["subject"].apply(len)
df["body_length"] = df["body"].apply(len)
df["has_url"] = df["urls"].fillna(0)
df["subject_missing"] = (df["subject"] == "").astype(int)
df["receiver_missing"] = (df["receiver"] == "").astype(int)

X = df[
    [
        "subject_length",
        "body_length",
        "has_url",
        "subject_missing",
        "receiver_missing"
    ]
]

y = df["label"]

model = DecisionTreeClassifier()
model.fit(X, y)

# ---------------- UI ----------------
st.title("📧 Email Spam Checker")

st.write("### How to use this app:")
st.write("""
👉 Paste any email content below  
👉 Or try example emails  
👉 Click Predict to check if it's spam  
""")

# ---------------- EXAMPLES ----------------
st.subheader("📌 Try Example Emails")

example = st.selectbox(
    "Choose an example",
    [
        "Select",
        "Normal Email",
        "Spam Email"
    ]
)

subject = ""
body = ""
urls = ""
receiver = ""

if example == "Normal Email":
    subject = "Meeting tomorrow"
    body = "Hi, let's meet tomorrow at 10 AM to discuss project."
    urls = ""
    receiver = "team@example.com"

elif example == "Spam Email":
    subject = "Congratulations! You won a prize"
    body = "Click this link to claim your reward immediately!!!"
    urls = "http://fake-link.com"
    receiver = "unknown@spam.com"

# ---------------- MANUAL INPUT ----------------
st.subheader("✉️ Or Paste Your Email")

subject_input = st.text_input("Subject (optional)", subject)
body_input = st.text_area("Email Content", body)
urls_input = st.text_input("Links (if any)", urls)
receiver_input = st.text_input("Sender Email (optional)", receiver)

# ---------------- PREDICTION ----------------
if st.button("Check Email"):

    input_data = pd.DataFrame([[
        len(subject_input),
        len(body_input),
        1 if "http" in urls_input else 0,
        1 if subject_input == "" else 0,
        1 if receiver_input == "" else 0
    ]], columns=X.columns)

    prediction = model.predict(input_data)

    st.subheader("Result:")

    if prediction[0] == 1:
        st.error("⚠️ This looks like SPAM / Phishing Email")
        st.write("Be careful: do not click unknown links.")
    else:
        st.success("✅ This looks like a SAFE email")
        st.write("No suspicious pattern detected.")