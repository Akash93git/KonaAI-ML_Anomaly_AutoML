import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin

class DynamicNN(nn.Module):

    def __init__(self, input_dim, num_layers, hidden_dim,
                 activation, normalization, dropout, dropout_rate):

        super().__init__()

        layers = []
        prev_dim = input_dim

        activation_dict = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "leaky_relu": nn.LeakyReLU()
        }

        for _ in range(num_layers):

            layers.append(nn.Linear(prev_dim, hidden_dim))

            if normalization == "batch":
                layers.append(nn.BatchNorm1d(hidden_dim))
            elif normalization == "layer":
                layers.append(nn.LayerNorm(hidden_dim))

            layers.append(activation_dict[activation])

            if dropout:
                layers.append(nn.Dropout(dropout_rate))

            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 2))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
    


class NeuralNetworkClassifier(BaseEstimator, ClassifierMixin):
    
    _estimator_type = "classifier"

    def __init__(
        self,
        num_layers=2,
        hidden_dim=64,
        activation="relu",
        normalization="none",
        dropout=False,
        dropout_rate=0.2,
        lr=0.001,
        batch_size=32,
        epochs=20
    ):

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.normalization = normalization
        self.dropout = dropout
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs

        self.scaler = StandardScaler()
        self.model = None


    def fit(self, X, y):

        self.classes_ = np.unique(y)

        X = self.scaler.fit_transform(X)

        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y.values.astype(int), dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)

        y_train = y.values.astype(int)
        class_counts = np.bincount(y_train)
        class_weights = 1.0 / class_counts
        sample_weights = np.array([class_weights[t] for t in y_train])
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.float),
            len(sample_weights)
        )

        loader = DataLoader(dataset, batch_size=self.batch_size, sampler=sampler)

        self.model = DynamicNN(
            input_dim=X.shape[1],
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            activation=self.activation,
            normalization=self.normalization,
            dropout=self.dropout,
            dropout_rate=self.dropout_rate
        )

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        for _ in range(self.epochs):

            self.model.train()

            for features, labels in loader:

                outputs = self.model(features)

                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        return self


    def predict(self, X):

        X = self.scaler.transform(X)

        X_tensor = torch.tensor(X, dtype=torch.float32)

        self.model.eval()

        with torch.no_grad():
            outputs = self.model(X_tensor)
            preds = torch.argmax(outputs, dim=1)

        return preds.detach().numpy()


    def predict_proba(self, X):

        X = self.scaler.transform(X)

        X_tensor = torch.tensor(X, dtype=torch.float32)

        self.model.eval()

        with torch.no_grad():

            outputs = self.model(X_tensor)
            probs = torch.softmax(outputs, dim=1)

        return probs.detach().numpy()