from sklearn.decomposition import PCA, FastICA
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

def matrix_correlation(a, b, verbose=False):
    if a.shape != b.shape:
        raise ValueError("Inputs must have the same shape")

    std_a = np.std(a, axis=0)
    std_b = np.std(b, axis=0)
    valid = (std_a > 0) & (std_b > 0)

    if verbose:
        total = a.shape[1]
        skipped = total - np.sum(valid)
        print(f"Skipped {skipped} of {total} features due to zero variance.")

    corrs = [np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(a.shape[1]) if valid[i]]
    return np.mean(corrs) if corrs else np.nan  # return nan if nothing valid


class MyComponents:
    def __init__(self, method="ica"):
        assert method in ("ica", "pca"), "method must be 'ica' or 'pca'"
        self.method = method
        self.model = None
        self.scaler = None
        self.n_components = None
        self.variance_threshold = None
        self.transformed = None
        self.non_zero_std_dims = None

    def fit(self, data, n_components=None, variance_threshold=None):
        vars = data.std(axis=0)
        self.non_zero_std_dims = np.where(vars > 0)[0]
        data = data[:, self.non_zero_std_dims]

        if n_components is None and variance_threshold is None:
            raise ValueError("You must provide either n_components or variance_threshold")

        self.scaler = StandardScaler()
        data_scaled = self.scaler.fit_transform(data)

        if self.method == "pca":
            self.model = PCA().fit(data_scaled)
            if variance_threshold is not None:
                self.variance_threshold = variance_threshold
                cumulative_variance = np.cumsum(self.model.explained_variance_ratio_)
                n_components = np.argmax(cumulative_variance >= variance_threshold) + 1
            self.n_components = n_components
            self.model = PCA(n_components=n_components).fit(data_scaled)
        else:  # ICA
            if variance_threshold is not None:
                self.variance_threshold = variance_threshold
                pca_temp = PCA().fit(data_scaled)
                cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)
                n_components = np.argmax(cumulative_variance >= variance_threshold) + 1
            self.n_components = n_components
            self.model = FastICA(n_components=n_components)

        self.transformed = self.model.fit_transform(data_scaled)
        return self.transformed, self.reconstruction_correlation(data_scaled)

    def invert(self, transformed):
        reconstructed = self.model.inverse_transform(transformed)
        return self.scaler.inverse_transform(reconstructed)

    def project(self, data):
        data = data[:, self.non_zero_std_dims]
        data_scaled = self.scaler.transform(data)
        transformed = self.model.transform(data_scaled)
        return transformed, self.reconstruction_correlation(data_scaled, transformed)

    def project_and_invert(self, data):
        transformed, _ = self.project(data)
        reconstructed = self.invert(transformed)
        original_scaled = self.scaler.transform(data[:, self.non_zero_std_dims])
        correlation = matrix_correlation(original_scaled, self.model.inverse_transform(transformed))
        return transformed, reconstructed, correlation

    def reconstruction_correlation(self, original_scaled, transformed=None):
        if transformed is None:
            transformed = self.transformed
        reconstructed = self.model.inverse_transform(transformed)
        return matrix_correlation(original_scaled, reconstructed)

    def check_fitted(self):
        if self.transformed is None:
            raise ValueError("Call fit() first.")

    @property
    def components(self):
        self.check_fitted()
        return self.model.components_

    @property
    def covariance(self):
        self.check_fitted()
        return np.cov(self.transformed, rowvar=False)

    def summary(self):
        self.check_fitted()
        print(f"Method: {self.method.upper()}")
        print(f"Components: {self.model.components_.shape}")
        if self.method == "pca":
            print(f"PCA variance threshold: {self.variance_threshold}")
            print(f"Selected PCA components: {self.n_components}")
            print(f"First 5 explained variance ratios: {self.model.explained_variance_ratio_[:5]}")

    def plot_scree(self):
        if self.method != "pca":
            print("Scree plot only available for PCA.")
            return

        evr = self.model.explained_variance_ratio_
        cumulative = np.cumsum(evr)

        plt.figure(figsize=(8, 5))
        plt.plot(evr, marker='o', label='Explained variance')
        plt.plot(cumulative, marker='s', linestyle='--', label='Cumulative variance')
        if self.variance_threshold:
            plt.axhline(y=self.variance_threshold, color='gray', linestyle=':',
                        label=f'Threshold ({self.variance_threshold})')
        plt.xlabel('Number of Components')
        plt.ylabel('Variance Explained')
        plt.title('PCA Scree Plot')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
