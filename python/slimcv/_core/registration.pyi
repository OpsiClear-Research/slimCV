import numpy


def phase_cross_correlation(reference_image: object | None, moving_image: object | None, *, upsample_factor: int = 1, space: str = 'real', disambiguate: bool = False, reference_mask: object | None = None, moving_mask: object | None = None, overlap_ratio: float = 0.3, normalization: object | None = 'phase') -> tuple: ...

def optical_flow_ilk(reference_image: object | None, moving_image: object | None, *, radius: int = 7, num_warp: int = 10, gaussian: bool = False, prefilter: bool = False, dtype: numpy.dtype = numpy.float32) -> numpy.ndarray: ...

def optical_flow_tvl1(reference_image: object | None, moving_image: object | None, *, attachment: float = 15, tightness: float = 0.3, num_warp: int = 5, num_iter: int = 10, tol: float = 0.0001, prefilter: bool = False, dtype: numpy.dtype = numpy.float32) -> numpy.ndarray: ...

__all__: tuple = ('phase_cross_correlation', 'optical_flow_ilk', 'optical_flow_tvl1')
