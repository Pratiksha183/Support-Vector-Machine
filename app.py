
import os
import logging
import joblib
import pandas as pd

from flask import Flask, request, render_template_string

# ==========================================
# 1. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)
app.logger.setLevel(logging.INFO)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "naive.pkl")

model = joblib.load(MODEL_PATH)


# ==========================================
# 2. FEATURE NAMES
# ==========================================

FEATURES = [
    'person_age',
    'person_income',
    'person_emp_exp',
    'person_home_ownership',
    'loan_amnt',
    'loan_intent',
    'loan_int_rate',
    'loan_percent_income',
    'cb_person_cred_hist_length',
    'credit_score',
    'previous_loan_defaults_on_file'
]


# ==========================================
# 3. LABEL ENCODING
# Same alphabetical order as LabelEncoder
# ==========================================

HOME_OWNERSHIP = {
    'MORTGAGE': 0,
    'OTHER': 1,
    'OWN': 2,
    'RENT': 3
}

LOAN_INTENT = {
    'DEBTCONSOLIDATION': 0,
    'EDUCATION': 1,
    'HOMEIMPROVEMENT': 2,
    'MEDICAL': 3,
    'PERSONAL': 4,
    'VENTURE': 5
}

PREVIOUS_DEFAULT = {
    'No': 0,
    'Yes': 1
}


# ==========================================
# 4. HTML TEMPLATE
# ==========================================

HTML = """
<!DOCTYPE html>
<html lang="en">

<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Loan Eligibility Predictor</title>

<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<link rel="stylesheet"
href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">

<style>

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: 'Inter', sans-serif;
    background: #f4f6fc;
    color: #202944;
}

.hero {
    background: linear-gradient(135deg, #10172f, #4035a5, #8056e8);
    padding: 55px 20px 100px;
    text-align: center;
    color: white;
}

.logo {
    font-size: 45px;
    margin-bottom: 15px;
}

.hero h1 {
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero p {
    color: #e0dcff;
    font-size: 14px;
    line-height: 1.8;
}

.container {
    max-width: 1000px;
    margin: -60px auto 50px;
    padding: 0 18px;
}

.form-card {
    background: white;
    padding: 38px;
    border-radius: 22px;
    box-shadow: 0 15px 50px rgba(35, 35, 90, 0.10);
}

.section-title {
    font-size: 19px;
    font-weight: 800;
    margin: 18px 0 23px;
    color: #252d52;
    display: flex;
    align-items: center;
    gap: 12px;
}

.section-title i {
    color: #7654db;
}

.form-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 21px;
}

.field label {
    display: block;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 9px;
    color: #444c68;
}

.field input,
.field select {
    width: 100%;
    padding: 14px;
    border: 1px solid #dfe3ef;
    border-radius: 11px;
    font-size: 14px;
    background: #fafbff;
    outline: none;
    color: #252d52;
}

.field input:focus,
.field select:focus {
    border-color: #7658e9;
    box-shadow: 0 0 0 3px rgba(118, 88, 233, 0.12);
}

.divider {
    border: none;
    border-top: 1px solid #edf0f7;
    margin: 32px 0;
}

.submit-btn {
    width: 100%;
    margin-top: 32px;
    padding: 17px;
    border: none;
    border-radius: 12px;
    background: linear-gradient(135deg, #5140c7, #8659ec);
    color: white;
    font-size: 16px;
    font-weight: 800;
    cursor: pointer;
    transition: 0.3s;
}

.submit-btn:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 25px rgba(91, 67, 202, 0.3);
}

.result {
    margin-top: 30px;
    padding: 32px 20px;
    border-radius: 17px;
    text-align: center;
}

.result i {
    font-size: 48px;
    margin-bottom: 16px;
}

.result h2 {
    font-size: 25px;
    margin-bottom: 12px;
}

.result p {
    font-size: 14px;
    line-height: 1.7;
}

.eligible {
    background: #e8fbf1;
    border: 1px solid #a8e9c6;
    color: #087747;
}

.not-eligible {
    background: #fff0f0;
    border: 1px solid #ffc6c6;
    color: #c12c39;
}

.error {
    background: #fff0f0;
    border: 1px solid #ffc6c6;
    color: #bd2735;
    padding: 16px;
    border-radius: 10px;
    margin-bottom: 20px;
    font-size: 14px;
}

.info {
    background: #f0efff;
    color: #5140a5;
    padding: 13px;
    border-radius: 10px;
    font-size: 12px;
    margin-top: 20px;
    line-height: 1.6;
}

.footer {
    text-align: center;
    color: #8990a5;
    font-size: 12px;
    padding: 0 15px 30px;
    line-height: 2;
}

@media(max-width: 650px) {

    .form-grid {
        grid-template-columns: 1fr;
    }

    .form-card {
        padding: 23px;
    }

    .hero h1 {
        font-size: 25px;
    }
}

</style>
</head>

<body>

<div class="hero">

    <div class="logo">
        <i class="fa-solid fa-building-columns"></i>
    </div>

    <h1>Loan Eligibility Predictor</h1>

    <p>
        Smart Loan Eligibility Prediction System<br>
        Powered by Machine Learning and Gaussian Naive Bayes
    </p>

</div>


<div class="container">

<div class="form-card">

{% if error %}
<div class="error">
    <i class="fa-solid fa-circle-exclamation"></i>
    {{ error }}
</div>
{% endif %}


<form method="POST">

<h3 class="section-title">
<i class="fa-solid fa-user"></i>
Personal Information
</h3>

<div class="form-grid">

<div class="field">
<label>Applicant Age</label>
<input type="number" name="person_age"
min="18" max="100" placeholder="Example: 25" required>
</div>

<div class="field">
<label>Annual Income (Dataset Units)</label>
<input type="number" name="person_income"
min="1" step="any" placeholder="Example: 85000" required>
</div>

<div class="field">
<label>Employment Experience (Years)</label>
<input type="number" name="person_emp_exp"
min="0" step="1" placeholder="Example: 3" required>
</div>

<div class="field">
<label>Home Ownership</label>
<select name="person_home_ownership" required>
<option value="">Select ownership</option>
<option value="MORTGAGE">Mortgage</option>
<option value="OTHER">Other</option>
<option value="OWN">Own</option>
<option value="RENT">Rent</option>
</select>
</div>

</div>


<hr class="divider">

<h3 class="section-title">
<i class="fa-solid fa-money-bill-transfer"></i>
Loan Information
</h3>

<div class="form-grid">

<div class="field">
<label>Loan Amount (Dataset Units)</label>
<input type="number" name="loan_amnt"
min="1" step="any" placeholder="Example: 10000" required>
</div>

<div class="field">
<label>Loan Purpose</label>
<select name="loan_intent" required>
<option value="">Select loan purpose</option>
<option value="DEBTCONSOLIDATION">Debt Consolidation</option>
<option value="EDUCATION">Education</option>
<option value="HOMEIMPROVEMENT">Home Improvement</option>
<option value="MEDICAL">Medical</option>
<option value="PERSONAL">Personal</option>
<option value="VENTURE">Business Venture</option>
</select>
</div>

<div class="field">
<label>Loan Interest Rate (%)</label>
<input type="number" name="loan_int_rate"
min="0" max="100" step="0.01"
placeholder="Example: 10.5" required>
</div>

<div class="field">
<label>Loan Percent Income (%)</label>
<input type="number" name="loan_percent_income"
min="0" max="100" step="0.01"
placeholder="Example: 20" required>
</div>

</div>


<hr class="divider">

<h3 class="section-title">
<i class="fa-solid fa-chart-line"></i>
Credit Information
</h3>

<div class="form-grid">

<div class="field">
<label>Credit History Length (Years)</label>
<input type="number" name="cb_person_cred_hist_length"
min="0" step="0.1" placeholder="Example: 5" required>
</div>

<div class="field">
<label>Credit Score</label>
<input type="number" name="credit_score"
min="300" max="850" placeholder="Example: 700" required>
</div>

<div class="field">
<label>Previous Loan Defaults</label>
<select name="previous_loan_defaults_on_file" required>
<option value="">Select option</option>
<option value="No">No</option>
<option value="Yes">Yes</option>
</select>
</div>

</div>


<button type="submit" class="submit-btn">
<i class="fa-solid fa-wand-magic-sparkles"></i>
&nbsp; Check Loan Eligibility
</button>

</form>


{% if result == 'eligible' %}

<div class="result eligible">

<i class="fa-solid fa-circle-check"></i>

<h2>You Are Eligible for Loan!</h2>

<p>
Congratulations! Based on the information provided,
our machine learning model predicts that you are
eligible for a loan.
</p>

</div>

{% elif result == 'not-eligible' %}

<div class="result not-eligible">

<i class="fa-solid fa-circle-xmark"></i>

<h2>You Are Not Eligible for Loan</h2>

<p>
Based on the information provided,
our machine learning model predicts that you are
not eligible for a loan.
</p>

</div>

{% endif %}


<div class="info">
<i class="fa-solid fa-circle-info"></i>
Enter income and loan amounts in the same units used
in the original training dataset. Enter loan percent
income as a percentage, for example 20 for 20%.
</div>

</div>
</div>


<div class="footer">
<p>© 2026 Loan Eligibility Predictor</p>
<p>Machine Learning Project | Gaussian Naive Bayes</p>
<p>Predictions are estimates and do not guarantee actual bank approval.</p>
</div>

</body>
</html>
"""


# ==========================================
# 5. PREDICTION ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        try:

            # Read user inputs
            age = float(request.form["person_age"])
            income = float(request.form["person_income"])
            experience = float(request.form["person_emp_exp"])

            home = request.form["person_home_ownership"]

            amount = float(request.form["loan_amnt"])
            intent = request.form["loan_intent"]

            interest = float(request.form["loan_int_rate"])

            percent_income = float(
                request.form["loan_percent_income"]
            )

            credit_history = float(
                request.form["cb_person_cred_hist_length"]
            )

            credit_score = float(
                request.form["credit_score"]
            )

            previous_default = request.form[
                "previous_loan_defaults_on_file"
            ]

            # ---------------- VALIDATION ----------------

            if not 18 <= age <= 100:
                raise ValueError("Age must be between 18 and 100.")

            if income <= 0 or amount <= 0:
                raise ValueError("Income and loan amount must be positive.")

            if experience < 0 or credit_history < 0:
                raise ValueError("Experience and credit history cannot be negative.")

            if not 0 <= interest <= 100:
                raise ValueError("Interest rate must be between 0 and 100.")

            if not 0 <= percent_income <= 100:
                raise ValueError("Loan percent income must be between 0 and 100.")

            if not 300 <= credit_score <= 850:
                raise ValueError("Credit score must be between 300 and 850.")

            if home not in HOME_OWNERSHIP:
                raise ValueError("Invalid home ownership.")

            if intent not in LOAN_INTENT:
                raise ValueError("Invalid loan purpose.")

            if previous_default not in PREVIOUS_DEFAULT:
                raise ValueError("Invalid previous loan default value.")

            # ---------------- ENCODING ----------------

            home_encoded = HOME_OWNERSHIP[home]

            intent_encoded = LOAN_INTENT[intent]

            default_encoded = PREVIOUS_DEFAULT[previous_default]

            # ---------------- INPUT DATAFRAME ----------------

            input_data = pd.DataFrame([[
                age,
                income,
                experience,
                home_encoded,
                amount,
                intent_encoded,
                interest,
                percent_income / 100.0,
                credit_history,
                credit_score,
                default_encoded

            ]], columns=FEATURES)

            # ---------------- MODEL PREDICTION ----------------

            prediction = model.predict(input_data)[0]

            probabilities = model.predict_proba(input_data)[0]

            app.logger.info("Input received: %s", input_data.to_dict())

            app.logger.info(
                "Class probabilities: %s",
                dict(zip(model.classes_.tolist(), probabilities.tolist()))
            )

            app.logger.info("Predicted class: %s", prediction)

            # ---------------- TEXT RESULT ----------------

            if prediction == 1:
                result = "eligible"

            elif prediction == 0:
                result = "not-eligible"

            else:
                raise ValueError("Unexpected prediction class.")

        except ValueError as e:

            error = str(e)

        except Exception as e:

            app.logger.exception("Prediction error")

            error = "Prediction failed. Please check your inputs."

    return render_template_string(
        HTML,
        result=result,
        error=error
    )


# ==========================================
# 6. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
