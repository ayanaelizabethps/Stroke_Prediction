from flask import Flask,jsonify,request,render_template
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load(r"MACHINE LEARNING/ANTIGRAVITY/STROKE_PREDICTION/logistic_stroke.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict')
def prediction_page():
    return render_template('predict.html')

@app.route('/product',methods=['POST'])
def predict():
    data = request.get_json()

    id = int(data['id'])
    gender = int(data['gender'])
    age = float(data['age'])
    tension = int(data['hypertension'])
    heart_disease = int(data['heart_disease'])                                
    married = int(data['ever_married'])
    work_type = int(data['work_type'])
    residency_type = int(data['Residence_type'])
    glucose_level = int(data['avg_glucose_level'])
    bmi = int(data['bmi'])
    smoking_status = int(data['smoking_status'])

    input_data = np.array([id,gender,age,tension,heart_disease,married,work_type,residency_type,glucose_level,bmi,smoking_status])
    prediction = model.predict(input_data)
    result =  "Congratulations you escaped from stroke 🥳😄 !!!" if prediction == 0 else "ooh no , you are trapped 💔😭"

    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)