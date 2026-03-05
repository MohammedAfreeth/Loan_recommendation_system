from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np
import math

app = Flask(__name__)

# Load model & encoders
model = pickle.load(open("loan_model.pkl", "rb"))
le_dict = pickle.load(open("le_dict.pkl", "rb"))
bank_df = pd.read_csv("bank_data.csv")

# ------------------ FORMATTING HELPERS ------------------

def indian_format(number):
    try:
        number = int(round(float(number)))
    except:
        return str(number)

    s = str(number)
    if len(s) <= 3:
        return s

    last_three = s[-3:]
    others = s[:-3]
    res = ""
    while len(others) > 2:
        res = "," + others[-2:] + res
        others = others[:-2]
    return others + res + "," + last_three

app.jinja_env.filters["indian_format"] = indian_format

def format_lakh_range(amount):
    if amount < 100000:
        return f"₹{indian_format(amount)}"

    lakhs = amount / 100000
    lower = int(lakhs * 0.9)
    upper = int(lakhs)

    if lower == upper:
        return f"{upper} Lakh"
    return f"{lower}-{upper} Lakh"

# ------------------ FINANCIAL CALCULATIONS ------------------

def calculate_emi(P, rate, years):
    r = rate / (12 * 100)
    n = years * 12
    return round(P * r * ((1 + r) ** n) / (((1 + r) ** n) - 1), 2)

def calculate_max_loan(income, co_income, existing_emi, rate, years):
    total_income = income + co_income
    max_emi = total_income * 0.4 - existing_emi
    if max_emi <= 0:
        return 0

    r = rate / (12 * 100)
    n = years * 12
    return round(max_emi * ((1 + r) ** n - 1) / (r * (1 + r) ** n), 2)

def risk_label(prob, requested_emi, max_emi, is_education_loan=False):
    # Base risk from ML model
    if is_education_loan:
        if prob >= 40: risk = "Low Risk"
        elif prob >= 25: risk = "Moderate Risk"
        else: risk = "High Risk"
    else:
        if prob >= 50: risk = "Low Risk"
        elif prob >= 30: risk = "Moderate Risk"
        else: risk = "High Risk"

    # Boost risk if EMI exceeds affordability
    if max_emi > 0:
        affordability_ratio = requested_emi / max_emi
        if affordability_ratio > 1.2:
            return "High Risk"
        elif affordability_ratio > 1.0 and risk == "Low Risk":
            return "Moderate Risk"
    
    return risk

# ------------------ ROUTES ------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Detect loan purpose
    purpose_map = {
        "buy_house": "Home",
        "build_house": "Home Construction",
        "buy_car": "Car",
        "education": "Education",
        "personal": "Personal"
    }
    loan_purpose = request.form.get("purpose", "")
    loan_type_manual = request.form.get("loan_type", "auto")
    
    if loan_type_manual != "auto":
        loan_type_key = loan_type_manual
    else:
        loan_type_key = purpose_map.get(loan_purpose, "Personal")
    
    # Education Loan Logic
    is_education_loan = (loan_type_key == "Education")
    
    # Expected income map for education loans
    expected_income_map = {
        "Engineering": 50000,
        "MBA": 80000,
        "Medical": 100000,
        "Other": 40000
    }
    
    # Numeric inputs
    income = float(request.form.get("income", 0) or 0)
    co_income = float(request.form.get("co_income", 0) or 0)
    savings = float(request.form.get("savings", 0) or 0)
    existing_emi = float(request.form.get("existing_emi", 0) or 0)
    requested_loan = float(request.form.get("loan_amount", 0) or 0)
    tenure_months = int(request.form.get("tenure", 0) or 0)
    # Save originals before education-loan override zeroes income
    orig_income = income
    orig_co_income = co_income
    
    # Pre-calculate capacity for dynamic recommendation
    interest_rate = 9.0  # Base rate for recommendation
    if is_education_loan:
        course = request.form.get("course", "Other")
        future_income = expected_income_map.get(course, 40000)
        effective_income = max(co_income, future_income)
        max_emi = effective_income * 0.4 - existing_emi
        max_allowed_tenure = 15
    elif loan_type_key in ["Personal", "Car"]:
        effective_income = income + co_income
        max_emi = effective_income * 0.4 - existing_emi
        max_allowed_tenure = 6
        future_income = 0
    else:
        effective_income = income + co_income
        max_emi = effective_income * 0.4 - existing_emi
        max_allowed_tenure = 30
        future_income = 0

    # Dynamic Optimal Tenure Recommendation
    # Find the shortest tenure that is affordable
    potential_tenures = [5, 7, 10, 15, 20, 25, 30]
    optimal_tenure = max_allowed_tenure  # Default to max if none affordable
    
    if max_emi > 0:
        for t in potential_tenures:
            if t > max_allowed_tenure: break
            t_emi = calculate_emi(requested_loan, interest_rate, t)
            if t_emi <= max_emi:
                optimal_tenure = t
                break

    # Tenure Selection logic (Manual vs Auto)
    tenure = (tenure_months / 12) if tenure_months > 0 else optimal_tenure
    if tenure > max_allowed_tenure:
        tenure = max_allowed_tenure

    # Education-specific hidden fields logic
    if is_education_loan:
        # Student income is ignored in ML model
        income = 0
        credit_history = 1
        collateral = float(request.form.get("collateral", 0) or 0)
    else:
        credit_history = int(request.form.get("credit_history", 1))
        collateral = 0
    
    # Parse dependents safely (handles "3+" from form)
    dep_val = request.form.get("dependents", "0")
    if not dep_val: dep_val = "0"
    dependents = 3 if dep_val == "3+" else int(dep_val)

    # Encode categoricals
    gender = le_dict["Gender"].transform([request.form["gender"]])[0]
    married = le_dict["Married"].transform([request.form["married"]])[0]
    
    # For education loans, set default values for hidden fields
    if is_education_loan:
        education = le_dict["Education"].transform(["Graduate"])[0]  # Default to Graduate
        self_emp = le_dict["Self_Employed"].transform(["No"])[0]  # Default to No
    else:
        education = le_dict["Education"].transform([request.form["education"]])[0]
        self_emp = le_dict["Self_Employed"].transform([request.form["self_employed"]])[0]
    
    property_area = le_dict["Property_Area"].transform([request.form.get("property_area", "Urban")])[0]

    interest_rate = 9.0

    # For ML model: use effective income for education loans
    if is_education_loan:
        ml_income = max(co_income, future_income)
    else:
        ml_income = income

    # ML input (Scaled to match dataset units)
    ml_input = np.array([[
        gender, married, dependents, education, self_emp,
        min(ml_income / 10, 25000),
        min(co_income / 10, 15000),
        min(requested_loan / 1000, 1000),
        tenure * 12,
        credit_history,
        property_area
    ]])

    approval_prob = round(model.predict_proba(ml_input)[0][1] * 100, 2)

    # Post-model income-based penalty
    # The ML model's LoanAmount is capped at 1000, so it saturates for any large loan
    # and doesn't penalise over-leverage. We apply an explicit penalty here.
    # Use original income (before education-loan zeroing) for a fair affordability benchmark.
    base_max_loan = calculate_max_loan(orig_income + orig_co_income, 0, existing_emi, 9.0, max_allowed_tenure)
    if base_max_loan > 0 and requested_loan > base_max_loan:
        over_ratio = requested_loan / base_max_loan
        # Logarithmic penalty: each doubling of over-leverage costs ~15 probability points
        penalty = 15 * math.log2(over_ratio)
        approval_prob = max(0, round(approval_prob - penalty, 2))

    # Rule-based eligibility
    if is_education_loan:
        # If parent income is very low/zero and collateral is provided, use collateral-based eligibility
        if co_income < 10000 and collateral > 0:
            # Loan can be up to 80% of collateral value
            collateral_based_loan = collateral * 0.8
            max_loan = max(
                calculate_max_loan(effective_income, 0, existing_emi, interest_rate, tenure),
                collateral_based_loan
            )
        else:
            max_loan = calculate_max_loan(effective_income, 0, existing_emi, interest_rate, tenure)
    else:
        max_loan = calculate_max_loan(income, co_income, existing_emi, interest_rate, tenure)
    
    # Apply hard cap for Personal Loans
    if loan_type_key == "Personal":
        max_loan = min(max_loan, 3200000)
    
    # Apply hard cap for Car Loans (max ₹50 Lakhs)
    if loan_type_key == "Car":
        max_loan = min(max_loan, 5000000)

    # Apply hard cap for Home Loans (max ₹10 Crore)
    if loan_type_key in ["Home", "Home Construction"]:
        max_loan = min(max_loan, 100000000)

    approved_amount = min(requested_loan, max_loan)
    emi = calculate_emi(approved_amount, interest_rate, tenure)
    requested_emi = calculate_emi(requested_loan, interest_rate, tenure)

    # ✅ FINAL DECISION LOGIC (UPDATED THRESHOLDS)
    if approval_prob < 30:
        decision = "High Risk of Rejection"
    elif approved_amount < requested_loan:
        decision = "Eligible for Lower Amount Only"
    else:
        decision = "Likely Approved"

    # Advice
    advice = []
    
    # Specific Bank Probability Advice
    if approval_prob < 50:
        advice.append(
            "⚠️ Note: Banks generally reject applications with an approval probability below 50%. Your score suggests a high likelihood of rejection for the full requested amount."
        )
    if is_education_loan:
        advice.append(
            f"For education loans, eligibility is based on co-applicant income and expected post-study earning potential."
        )
        if future_income > 0:
            advice.append(
                f"Expected monthly income after course completion: ₹{indian_format(future_income)}. EMI will start after moratorium period."
            )
        # Collateral advice
        if co_income < 10000:
            if collateral > 0:
                advice.append(
                    f"✅ Collateral property value of ₹{indian_format(collateral)} provided. Loan eligibility enhanced to ₹{indian_format(int(collateral * 0.8))}."
                )
            else:
                advice.append(
                    "⚠️ Parent/Guardian income is low. Please provide collateral property value to improve loan eligibility."
                )
    
    # Affordability-based advice
    if is_education_loan:
        max_allowed_tenure_advice = 15
    elif loan_type_key in ["Personal", "Car"]:
        max_allowed_tenure_advice = 6
    else:
        max_allowed_tenure_advice = 30

    if max_emi > 0:
        ratio = requested_emi / max_emi
        if ratio > 1.2:
            if tenure >= max_allowed_tenure_advice:
                advice.append(
                    f"⚠️ Your EMI (₹{indian_format(requested_emi)}) significantly exceeds your recommended monthly capacity (₹{indian_format(max_emi)}). Since you've already selected the maximum tenure, consider reducing the loan amount or increasing your downpayment."
                )
            else:
                advice.append(
                    f"⚠️ Your EMI (₹{indian_format(requested_emi)}) significantly exceeds your recommended monthly capacity (₹{indian_format(max_emi)}). It will be difficult for you to pay it back like this. Try increasing the tenure."
                )
        elif ratio > 1.0:
            if tenure >= max_allowed_tenure_advice:
                advice.append(
                    f"⚠️ Your monthly repayment (₹{indian_format(requested_emi)}) is higher than the safer limit of ₹{indian_format(max_emi)}. Try reducing the loan amount for better safety."
                )
            else:
                advice.append(
                    f"⚠️ Your monthly repayment (₹{indian_format(requested_emi)}) is a bit higher than the safer limit of ₹{indian_format(max_emi)}. Consider a longer tenure to reduce risk."
                )

    if requested_loan > max_loan:
        advice.append(
            f"Based on your income, a loan up to ₹{indian_format(max_loan)} is safer."
        )
    if approval_prob < 30:
        advice.append("Approval probability is low. Try reducing the loan amount.")
    if not advice or (is_education_loan and len(advice) <= 2):
        advice.append("Your financial profile looks strong for this loan.")

    # Bank Recommendations
    # Filter banks for this loan type
    eligible_banks = bank_df[bank_df["Loan_Type"] == loan_type_key].copy()
    
    bank_results = []
    # Use requested loan for all bank comparisons so EMIs align with summary
    for _, row in eligible_banks.iterrows():
        b_emi = calculate_emi(requested_loan, row["Interest_Rate"], tenure)
        bank_results.append({
            "name": row["Bank"],
            "rate": row["Interest_Rate"],
            "emi": round(b_emi),
            "total_interest": round((b_emi * tenure * 12) - requested_loan)
        })
    
    # Sort by lowest EMI
    bank_results = sorted(bank_results, key=lambda x: x["emi"])
    best_bank = bank_results[0] if bank_results else None
    
    bank_reason = ""
    if best_bank:
        bank_reason = f"{best_bank['name']} is recommended because it offers the lowest monthly EMI of ₹{indian_format(best_bank['emi'])} at {best_bank['rate']}% interest."

    # Use best bank's rate as the reference for other calculations
    reference_rate = best_bank['rate'] if best_bank else 9.0
    
    # Recalculate summary and risk EMIs using best bank's rate for total synchronization
    requested_emi = calculate_emi(requested_loan, reference_rate, tenure)
    # Re-calculate max eligible EMI for risk label using reference rate
    max_emi_at_ref = calculate_emi(max_loan, reference_rate, tenure) 

    tenure_advice = f"Based on your income, a {optimal_tenure}-year tenure is optimal to balance EMI and total interest."

    # Savings Split Recommendation (NEW)
    # Use 70% of savings for downpayment, keep 30% for emergency
    suggested_downpayment = min(savings * 0.7, requested_loan * 0.5) 
    remaining_loan = requested_loan - suggested_downpayment

    # Tenure Comparison Data (NEW)
    comparison_rate = best_bank['rate'] if best_bank else 9.0
    # Include 6-year milestone and filter based on loan type limits
    comparison_tenures = [5, 6, 7, 10, 15, 20, 25, 30]
    comparison_tenures = [t for t in comparison_tenures if t <= max_allowed_tenure]
    
    # Ensure current and optimal are in the list
    if tenure not in comparison_tenures:
        comparison_tenures.append(tenure)
    if optimal_tenure not in comparison_tenures:
        comparison_tenures.append(optimal_tenure)
        
    # Re-filter and sort to be safe
    comparison_tenures = sorted(list(set([t for t in comparison_tenures if t <= max_allowed_tenure]))) 

    tenure_data = []
    for t in comparison_tenures:
        # Show comparison for the full requested amount, even if it exceeds current eligibility
        t_emi = calculate_emi(requested_loan, comparison_rate, t)
        t_total = t_emi * t * 12
        t_interest = t_total - requested_loan
        tenure_data.append({
            "years": t,
            "months": t * 12,
            "emi": t_emi,
            "total_interest": t_interest,
            "total_payment": t_total,
            "is_selected": (t == tenure),
            "is_optimal": (t == optimal_tenure)
        })

    return render_template(
        "result.html",
        approval_prob=approval_prob,
        risk=risk_label(approval_prob, requested_emi, max_emi, is_education_loan),
        decision=decision,
        emi=requested_emi,
        max_eligible_loan=round(max_loan),
        approval_range=format_lakh_range(max_loan),
        advice=advice,
        # Feature List items
        loan_type=loan_type_key,
        bank_recommendations=bank_results,
        best_bank=best_bank,
        bank_reason=bank_reason,
        tenure_advice=tenure_advice,
        savings_split={
            "downpayment": round(suggested_downpayment),
            "loan": round(remaining_loan),
            "emergency_fund": round(savings * 0.3)
        },
        tenure_comparison=tenure_data,
        original_input=request.form,
        is_education_loan=is_education_loan
    )

if __name__ == "__main__":
    app.run(debug=True)
