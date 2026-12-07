"""Public morphology labeling, including boolean and integer output contracts."""
import numpy as np
import pytest
import slimcv as xx

try:
    import skimage as original
    from skimage import measure as reference
except ModuleNotFoundError as exc:
    if exc.name != "skimage":
        raise
    original = reference = None


def test_public_label_owner_and_connectivity():
    assert xx.morphology.label is xx._core.morphology.label
    a = np.array([[1,0,2],[0,1,2]])
    expected = [[1,0,2],[0,1,2]]
    labels, count = xx.morphology.label(label_image=a, background=0, return_num=True, connectivity=2)
    np.testing.assert_array_equal(labels, expected)
    assert labels.dtype == np.intp and type(count) is int and count == 2
    labels, count = xx.morphology.label(a == 1, connectivity=1, return_num=True)
    np.testing.assert_array_equal(labels, [[1,0,0],[0,2,0]])
    assert labels.dtype == np.int32 and count == 2
    with pytest.raises(ValueError):
        xx.morphology.label(a, connectivity=3)


@pytest.mark.parametrize("workers", [1,4])
def test_backend_swapped_labeling_pipeline(workers):
    image=(np.random.default_rng(551).integers(0,7,(23,29))*5).astype(np.uint8)
    before=image.tobytes()
    threads=xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        def pipeline(backend):
            footprint=backend.morphology.footprint_rectangle((3,3))
            mask=backend.morphology.opening(image,footprint)>10
            return backend.morphology.label(mask,connectivity=2,return_num=True)
        actual=pipeline(xx)
        if original is not None:
            wanted=pipeline(original)
            np.testing.assert_array_equal(actual[0],wanted[0])
            assert actual[0].dtype==wanted[0].dtype and type(actual[1]) is int and actual[1]==wanted[1]
        else:
            assert actual[1] == actual[0].max() and np.any(actual[0])
        assert image.tobytes()==before and xx.get_num_threads()==workers
    finally:
        xx.set_num_threads(threads)


@pytest.mark.parametrize("dtype",[np.complex64,np.complex128,np.longdouble,object,"U3","S3"])
def test_label_casts_compatible_inputs(dtype):
    image=np.array([[0,1],[1,0]],dtype=dtype)
    actual=xx.morphology.label(image)
    expected=reference.label(image) if reference is not None else np.array([[0,1],[1,0]],dtype=np.intp)
    assert actual.dtype==expected.dtype
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize("name", ["remove_small_objects","remove_small_holes"])
def test_small_components_threshold_and_strided_out(name):
    a = np.array([0,1,1,0,1,0,1,1,1], dtype=bool)
    if name.endswith("holes"):
        a = ~a
    expected = np.array([0,0,0,0,0,0,1,1,1],dtype=bool)
    if name.endswith("holes"):
        expected = ~expected
    dest = np.zeros(2*a.size,dtype=bool)[::2]
    got = getattr(xx.morphology,name)(a, max_size=2, out=dest)
    assert got is dest
    np.testing.assert_array_equal(got,expected)
    if reference is not None:
        np.testing.assert_array_equal(got,getattr(original.morphology,name)(a,max_size=2))

def test_remaining_measure_and_segmentation_imports():
    from slimcv import measure, morphology, segmentation
    assert morphology.flood is segmentation.flood
    assert morphology.flood_fill is segmentation.flood_fill
    a = np.eye(3, dtype=bool)
    np.testing.assert_array_equal(measure.label(a),morphology.label(a))
    np.testing.assert_array_equal(segmentation.clear_border(a),np.zeros_like(a))
    assert morphology.label is xx._core.morphology.label
