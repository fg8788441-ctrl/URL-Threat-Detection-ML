import joblib
import pandas as pd
from src.features import extract_features

bundle = joblib.load("models/url_model_v2.joblib")
model = bundle["model"]
names = bundle["feature_names"]

urls = [
    "https://www.bbc.com",
    "https://www.bbc.com/news",
    "https://github.com",
    "https://github.com/microsoft/vscode"
]

print("\nCONTROLLED FEATURE TEST:")

for url in urls:
    features = extract_features(url)
    original = pd.DataFrame(
        [[features[name] for name in names]],
        columns=names
    )

    probability = model.predict_proba(original)[0][1]

    print("\nURL:", url)
    print("Original phishing probability:", round(probability, 4))

    for feature, value in [
        ("https_used", 1 - features["https_used"]),
        ("path_length", 0)
    ]:
        changed = original.copy()
        changed.loc[0, feature] = value

        new_probability = model.predict_proba(changed)[0][1]

        print(
            f"After changing {feature} to {value}:",
            round(new_probability, 4)
        )
