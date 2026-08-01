import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_gradient(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64], N: int, X: NDArray[np.float64]) -> float:
        # note that N is just len(X)
    # def get_derivative(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64], N: int, X: NDArray[np.float64], desired_weight: int) -> float:
        # return -2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N
        return -2 * np.dot(X.T,ground_truth - model_prediction) / N

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.squeeze(np.matmul(X, weights))

    learning_rate = 0.01

    def train_model(
        self,
        X: NDArray[np.float64],
        Y: NDArray[np.float64],
        num_iterations: int,
        initial_weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # For each iteration:
        #   1. Compute predictions with get_model_prediction(X, weights)
        #   2. For each weight index j, compute gradient with get_derivative()
        #   3. Update: weights[j] -= learning_rate * gradient
        # Return np.round(final_weights, 5)
        for _ in range(num_iterations):
            model_result=self.get_model_prediction(X,initial_weights)
            # for j in range(len(initial_weights)):
            #     gradient=self.get_derivative(model_result,Y,len(X),X,j)
            #     initial_weights[j]-=self.learning_rate*gradient
            gradient=self.get_gradient(model_result,Y,len(X),X)
            initial_weights-=self.learning_rate*gradient
        final_weights=initial_weights
        return np.round(final_weights,5)
            
