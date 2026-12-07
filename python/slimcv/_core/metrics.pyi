import numpy


class NativeCSRMatrix:
    """
    A two-dimensional compressed sparse row array with NumPy-owned buffers.
    """

    def __init__(self, data: object | None, indices: object | None, indptr: object | None, shape: object | None) -> None: ...

    @property
    def data(self) -> numpy.ndarray: ...

    @property
    def indices(self) -> numpy.ndarray: ...

    @property
    def indptr(self) -> numpy.ndarray: ...

    @property
    def shape(self) -> tuple: ...

    @property
    def dtype(self) -> numpy.dtype: ...

    @property
    def nnz(self) -> int: ...

    @property
    def ndim(self) -> int: ...

    @property
    def format(self) -> str: ...

    def toarray(self) -> numpy.ndarray: ...

    def todense(self) -> numpy.ndarray: ...

    def sum(self, axis: object | None = None, dtype: object | None = None, out: object | None = None) -> object:
        """Sum stored values. An axis reduction returns a one-dimensional array."""

def contingency_table(im_true: object | None, im_test: object | None, *, ignore_labels: object | None = None, normalize: bool = False, sparse: bool = False) -> object:
    """
    Count label pairs by true label (row) and test label (column). Set sparse=True for NativeCSRMatrix.
    """

def adapted_rand_error(image_true: object | None = None, image_test: object | None = None, *, table: object | None = None, ignore_labels: object | None = (0), alpha: float = 0.5) -> tuple:
    """
    Return adapted Rand error, precision and recall from labels or a contingency table of counts.
    """

def variation_of_information(image0: object | None = None, image1: object | None = None, *, table: object | None = None, ignore_labels: object | None = ()) -> numpy.ndarray:
    """
    Return the two conditional entropies from labels or a normalized contingency table.
    """

def mean_squared_error(image0: object | None, image1: object | None) -> object: ...

def normalized_root_mse(image_true: object | None, image_test: object | None, *, normalization: object | None = 'euclidean') -> object: ...

def peak_signal_noise_ratio(image_true: object | None, image_test: object | None, *, data_range: object | None = None) -> object: ...

def normalized_mutual_information(image0: object | None, image1: object | None, *, bins: object | None = 100) -> object: ...

def hausdorff_distance(image0: object | None, image1: object | None, method: str = 'standard') -> object: ...

def hausdorff_pair(image0: object | None, image1: object | None) -> object: ...

def structural_similarity(im1: object | None, im2: object | None, *, win_size: object | None = None, gradient: bool = False, data_range: object | None = None, channel_axis: object | None = None, gaussian_weights: bool = False, full: bool = False, K1: float = 0.01, K2: float = 0.03, sigma: float = 1.5, use_sample_covariance: bool = True) -> object: ...

__all__: list = ['mean_squared_error', 'normalized_root_mse', 'peak_signal_noise_ratio', 'normalized_mutual_information', 'adapted_rand_error', 'contingency_table', 'variation_of_information', 'structural_similarity', 'hausdorff_distance', 'hausdorff_pair']
