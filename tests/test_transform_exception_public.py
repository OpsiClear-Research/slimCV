import pickle

import numpy as np
import pytest
import slimcv


@pytest.mark.parametrize("name", [
    "AffineTransform", "EuclideanTransform", "ProjectiveTransform", "SimilarityTransform",
    "EssentialMatrixTransform", "FundamentalMatrixTransform", "ThinPlateSplineTransform",
])
def test_failed_model_raises_public_exception(name):
    src = np.zeros((8, 2))
    failed = getattr(slimcv.transform, name).from_estimate(src, src)
    assert not failed
    assert name in str(failed)
    for operation in (lambda: failed.params, lambda: failed(src)):
        with pytest.raises(slimcv.util.FailedEstimationAccessError):
            operation()


@pytest.mark.parametrize("args", [(), ("message",), ("a", "b"), (42,), ({"payload": 1},)])
def test_public_exception_state_and_pickle(args):
    cls = slimcv.util.FailedEstimationAccessError
    error = cls(*args, name="params", obj="owner")
    assert cls.__bases__ == (AttributeError,)
    assert error.name == "params" and error.obj == "owner"
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is cls and restored.args == args
