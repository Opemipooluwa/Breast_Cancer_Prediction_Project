import os
import joblib
import numpy as np
from flask import Flask, render_template, request


def create_app():
    app = Flask(__name__)

    # Load model package once at startup
    model_path = os.path.join(app.root_path, "model", "breast_cancer_model.pkl")
    package = joblib.load(model_path)

    model = package["model"]
    scaler = package["scaler"]
    features = package["features"]

    @app.route("/", methods=["GET", "POST"])
    def index():
        prediction = None
        error = None
        inputs = {f: "" for f in features}

        if request.method == "POST":
            try:
                # Read 5 inputs in the exact order of features
                values = []
                for f in features:
                    raw = request.form.get(f, "").strip()
                    inputs[f] = raw
                    if raw == "":
                        raise ValueError(f"Missing value for {f}")
                    values.append(float(raw))

                X = np.array(values).reshape(1, -1)
                X_scaled = scaler.transform(X)
                y_pred = int(model.predict(X_scaled)[0])

                prediction = "Malignant" if y_pred == 1 else "Benign"

            except Exception as e:
                error = str(e)

        return render_template(
            "index.html",
            features=features,
            inputs=inputs,
            prediction=prediction,
            error=error
        )

    return app


app = create_app()

if __name__ == "__main__":
    # Render uses PORT env var
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
