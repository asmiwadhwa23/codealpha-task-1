import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page settings
st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 FAQ Chatbot")
st.write("Ask me anything about our product or service!")

# FAQ dataset
questions = [
    "What is your product?",
    "How can I create an account?",
    "How do I reset my password?",
    "How can I contact customer support?",
    "What are your working hours?",
    "Is there a free trial?",
    "How can I cancel my subscription?",
    "How can I make a payment?"
]

answers = [
    "Our product is an AI-powered service designed to make your work easier and faster.",
    "You can create an account by clicking the Sign Up button and entering your details.",
    "You can reset your password by clicking the Forgot Password option on the login page.",
    "You can contact customer support through email or the support section of our website.",
    "Our working hours are Monday to Friday, 9 AM to 6 PM.",
    "Yes, we offer a free trial for new users.",
    "You can cancel your subscription from your account settings.",
    "You can make payments using available online payment methods such as cards or UPI."
]

# Convert questions into numerical vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# User input
user_question = st.text_input("💬 Enter your question:")

if st.button("Ask"):
    if user_question.strip():

        # Convert user question into vector
        user_vector = vectorizer.transform([user_question])

        # Find similarity with FAQs
        similarities = cosine_similarity(
            user_vector,
            question_vectors
        )

        best_match = similarities.argmax()
        confidence = similarities[0][best_match]

        # Display answer
        if confidence > 0.15:
            st.success("🤖 " + answers[best_match])
        else:
            st.warning(
                "Sorry, I couldn't find a suitable answer. "
                "Please try asking your question differently."
            )

    else:
        st.warning("Please enter a question first.")