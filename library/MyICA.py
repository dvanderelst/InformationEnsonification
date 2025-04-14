from sklearn.decomposition import PCA, FastICA
from sklearn.preprocessing import StandardScaler
from library import ProcessTools
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm


def plot_component_distributions(X_ica, bins=50, cols=5):
    n_components = X_ica.shape[1]
    rows = (n_components + cols - 1) // cols  # ceiling division
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2))
    axes = axes.flatten()
    for i in range(n_components):
        ax = axes[i]
        component = X_ica[:, i]
        sns.histplot(component, kde=True, stat="density", bins=bins, ax=ax, color='skyblue', edgecolor='gray')
        x = np.linspace(-4, 4, 200)
        ax.plot(x, norm.pdf(x), linestyle='--', color='black', label='N(0,1)')
        ax.set_title(f'C{i + 1}', fontsize=9)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.legend().remove()

    # Hide any unused axes
    for j in range(n_components, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

class MyICA:
    def __init__(self):
        self.ica_model = None
        self.pca_model = None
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

        if variance_threshold is not None:
            self.variance_threshold = variance_threshold
            self.pca_model = PCA().fit(data_scaled)
            cumulative_variance = np.cumsum(self.pca_model.explained_variance_ratio_)
            n_components = np.argmax(cumulative_variance >= variance_threshold) + 1

        self.n_components = n_components
        self.ica_model = FastICA(n_components=n_components)
        transformed = self.ica_model.fit_transform(data_scaled)
        reconstructed = self.ica_model.inverse_transform(transformed)
        correlation = ProcessTools.matrix_correlation(data_scaled, reconstructed)
        self.transformed = transformed
        return transformed, correlation

    def invert(self, transformed):
        reconstructed = self.ica_model.inverse_transform(transformed)
        return self.scaler.inverse_transform(reconstructed)

    def project(self, data):
        data = data[:, self.non_zero_std_dims]
        data_scaled = self.scaler.transform(data)
        transformed = self.ica_model.transform(data_scaled)
        reconstructed = self.ica_model.inverse_transform(transformed)
        correlation = ProcessTools.matrix_correlation(data_scaled, reconstructed)
        return transformed, correlation

    def project_and_invert(self, data):
        data = data[:, self.non_zero_std_dims]
        transformed = self.project(data)
        reconstructed = self.invert(transformed)
        correlation = ProcessTools.matrix_correlation(data, reconstructed)
        return transformed, reconstructed, correlation

    def check_fitted(self):
        if self.transformed is None: raise ValueError("Call fit() first.")

    @property
    def components(self):
        self.check_fitted()
        return self.ica_model.components_

    @property
    def covariance(self):
        self.check_fitted()
        #rowvar=False: Assumes that each column of m is a variable, and each row is an observation
        return np.cov(self.transformed, rowvar=False)

    def summary(self):
        self.check_fitted()
        print(f"ICA components: {self.ica_model.components_.shape}")
        if self.pca_model is not None:
            print(f"PCA variance threshold: {self.variance_threshold}")
            print(f"Selected PCA components: {self.n_components}")
            print(f"First 5 explained variance ratios: {self.pca_model.explained_variance_ratio_[:5]}")

    def plot_scree(self):
        if self.pca_model is None:
            print("PCA model not available. Fit the model with variance_threshold first.")
            return

        evr = self.pca_model.explained_variance_ratio_
        cumulative = np.cumsum(evr)

        plt.figure(figsize=(8, 5))
        plt.plot(evr, marker='o', label='Explained variance')
        plt.plot(cumulative, marker='s', linestyle='--', label='Cumulative variance')
        plt.axhline(y=self.variance_threshold, color='gray', linestyle=':', label=f'Threshold ({self.variance_threshold})')
        plt.xlabel('Number of Components')
        plt.ylabel('Variance Explained')
        plt.title('PCA Scree Plot')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()