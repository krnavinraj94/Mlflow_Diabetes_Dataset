# Import all required libraries
import mlflow
import mlflow.sklearn
import mlflow.genai
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

# ----------------------------
# Set Tracking URI (SQLite backend required for Prompt Registry)
# ----------------------------
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Set Experiment
mlflow.set_experiment("Diabetes-Regression")
print("⚠️ : Experiment is all set")

# ----------------------------
# Load Data
# ----------------------------
diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target
feature_names = diabetes.feature_names

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("⚠️: Training Samples:", len(X_train))
print("⚠️: Testing Samples:", len(X_test))
print("⚠️: Features:", feature_names)

# ----------------------------
# Model Parameters
# ----------------------------
params = {
    "alpha": 1.0,
    "solver": "auto",
    "random_state": 42
}

# ----------------------------
# Start MLflow Run
# ----------------------------
with mlflow.start_run(run_name="baseline") as run:

    # Log Parameters
    mlflow.log_params(params)

    # Train Model
    ridge_model = Ridge(**params)
    ridge_model.fit(X_train, y_train)

    # Prediction
    y_pred = ridge_model.predict(X_test)

    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Log Metrics
    mlflow.log_metric("mse", mse)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2_score", r2)

    # Log Model
    model_info = mlflow.sklearn.log_model(
        sk_model=ridge_model,
        artifact_path="ridge_model",
        registered_model_name="Diabetes_Regressor"
    )

    # ----------------------------
    # Create Actual vs Predicted Scatter Plot
    # ----------------------------
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, edgecolors="k")
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--",
        lw=2
    )
    plt.xlabel("Actual Disease Progression")
    plt.ylabel("Predicted Disease Progression")
    plt.title("Diabetes Regression: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig("diabetes_actual_vs_predicted.png")
    plt.close()

    # Log image to MLflow
    mlflow.log_artifact("diabetes_actual_vs_predicted.png")

    # ----------------------------
    # Feature Importance (coefficients) Plot
    # ----------------------------
    plt.figure(figsize=(9, 6))
    plt.barh(feature_names, ridge_model.coef_)
    plt.xlabel("Coefficient Value")
    plt.title("Ridge Regression Feature Coefficients")
    plt.tight_layout()
    plt.savefig("diabetes_feature_coefficients.png")
    plt.close()

    mlflow.log_artifact("diabetes_feature_coefficients.png")

    # ----------------------------
    # Register a Prompt for Explaining Predictions
    # ----------------------------
    prompt = mlflow.genai.register_prompt(
        name="diabetes-prediction-explainer",
        template="""You are a medical data assistant explaining a regression model's prediction.

A Ridge regression model predicted a disease progression score of **{{predicted_value}}** for a patient with these standardized clinical measurements:
- Age: {{age}}
- Sex: {{sex}}
- BMI: {{bmi}}
- Average Blood Pressure: {{bp}}
- S1 (Total Serum Cholesterol): {{s1}}
- S2 (LDL): {{s2}}
- S3 (HDL): {{s3}}
- S4 (Total Cholesterol / HDL ratio): {{s4}}
- S5 (Log of Serum Triglycerides): {{s5}}
- S6 (Blood Sugar Level): {{s6}}

The model's overall R² score was {{r2_score}} and RMSE was {{rmse}}. Explain in 2-3 sentences what this predicted score suggests about disease progression risk, referencing which measurements likely had the strongest influence.""",
        commit_message=f"Prompt for baseline Ridge regression run (r2={r2:.4f})",
        tags={
            "task": "explanation",
            "dataset": "diabetes",
            "model_type": "ridge_regression",
            "run_id": run.info.run_id
        },
    )

    print("Baseline R² Score:", r2)
    print("Baseline RMSE:", rmse)
    print("Baseline MAE:", mae)
    print("Run ID:", run.info.run_id)
    print("Model URI:", model_info.model_uri)
    print("✅ Prompt registered:", prompt.uri)

print("\n✅ Training Completed Successfully!")

# ----------------------------
# Use the Registered Prompt to Explain a Prediction
# ----------------------------
sample_idx = 0
sample = X_test[sample_idx]
predicted_value = y_pred[sample_idx]

loaded_prompt = mlflow.genai.load_prompt(prompt.uri)

formatted_text = loaded_prompt.format(
    predicted_value=f"{predicted_value:.2f}",
    age=f"{sample[0]:.4f}",
    sex=f"{sample[1]:.4f}",
    bmi=f"{sample[2]:.4f}",
    bp=f"{sample[3]:.4f}",
    s1=f"{sample[4]:.4f}",
    s2=f"{sample[5]:.4f}",
    s3=f"{sample[6]:.4f}",
    s4=f"{sample[7]:.4f}",
    s5=f"{sample[8]:.4f}",
    s6=f"{sample[9]:.4f}",
    r2_score=f"{r2:.4f}",
    rmse=f"{rmse:.2f}"
)

print("\n📝 Generated Explanation Prompt:\n")
print(formatted_text)
def generate_explanation(prompt, model_uri, input_data):
    """
    Generate an explanation for a model's prediction using a registered prompt.

    Args:
        prompt (mlflow.genai.Prompt): The registered prompt object.
        model_uri (str): The URI of the registered model.
        input_data (dict): A dictionary containing the input features and predicted value.

    Returns:
        str: The generated explanation text.
    """
    # Load the model
    model = mlflow.sklearn.load_model(model_uri)

    # Generate the explanation using the prompt
    explanation = prompt.generate(
        inputs=input_data,
        model=model
    )

    return explanation