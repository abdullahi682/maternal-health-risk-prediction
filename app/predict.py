import time
import streamlit as st
from loader import model, accuracy_result, le
from function.function import make_donut
from data.base import mrk


def app(input_data):
    prediction_proba = model.predict_proba(input_data)[0]
    prediction_class_int = model.predict(input_data)[0]
    predicted_risk = le.inverse_transform([prediction_class_int])[0]
    risk_levels = le.classes_

    cols = st.columns(2)

    def stream_data():
        text = f"Model Accuracy: {accuracy_result}%\n\n"
        for word in text.split(" "):
            yield word + " "
            time.sleep(0.05)
        text = f"\nPrediction: {predicted_risk}\n"
        for word in text.split(" "):
            yield word + " "
            time.sleep(0.05)
        text = f"\nProbability: {prediction_proba[prediction_class_int] * 100:.2f}%\n"
        for word in text.split(" "):
            yield word + " "
            time.sleep(0.05)

        return 80

    cols[0].write_stream(stream_data)

    color = 'red' if predicted_risk == 'high risk' else 'orange' if predicted_risk == 'mid risk' else 'green'

    cols[1].markdown(mrk.format(color, f'<strong>Prediction:</strong> {predicted_risk}'), unsafe_allow_html=True)
    cols[1].write('\n\n\n\n\n')
    prob_percent = float(f"{prediction_proba[prediction_class_int] * 100:.2f}")
    donut_chart_population = make_donut(prob_percent,
                                        f'{predicted_risk} Probability',
                                        input_color=color)

    cols[1].altair_chart(donut_chart_population)