import numpy as np
import pandas as pd
import torch
import mlflow

from driftguard_mlops.neural_network import FailureClassifier


class FailurePredictor(mlflow.pyfunc.PythonModel):

    def __init__(self, network, preprocessor, threshold):
        self.network = network
        self.preprocessor = preprocessor
        self.threshold = threshold

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network.to(self.device)
        self.network.eval()

    def predict(self, context, model_input, params=None):

        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)

        # Preprocessing
        processed = self.preprocessor.transform(model_input)

        if hasattr(processed, "toarray"):
            processed = processed.toarray()

        processed = np.asarray(processed, dtype=np.float32)

        # Convert to PyTorch tensor
        input_tensor = torch.tensor(processed, dtype=torch.float32).to(self.device)

        # Model inference
        self.network.eval()

        with torch.no_grad():
            logits = self.network(input_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy().ravel()

        # Apply classification threshold
        predictions = (probabilities >= self.threshold).astype(int)

        # Return predictions
        results = pd.DataFrame(
            {"failure_probability": probabilities, "prediction": predictions}
        )

        return results
