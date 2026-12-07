"""Footprint geometry, decomposition and composition through the native module."""
import numpy as np
import pytest
from slimcv import _core, morphology

try:
    from skimage import morphology as reference
except ModuleNotFoundError as exc:
    if exc.name != "skimage":
        raise
    reference = None


@pytest.mark.parametrize("name", ["footprint_rectangle","diamond","disk","ball","mirror_footprint","pad_footprint"])
def test_public_footprint_identity_and_shared_core(name):
    assert getattr(morphology,name) is getattr(_core.morphology,name)
    assert getattr(morphology,name).__module__ == _core.morphology.__name__


@pytest.mark.parametrize("radius", [2.5, 3.3, -1.0, np.float64(1.5)])
def test_octahedron_fractional_grid(radius):
    axis = np.linspace(-radius, radius, int(abs(2*radius + 1)))
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    want = (abs(x) + abs(y) + abs(z) <= radius).astype(np.int16)
    got = morphology.octahedron(radius, np.int16)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)
    if reference is not None:
        np.testing.assert_array_equal(got, reference.octahedron(radius, np.int16))


@pytest.mark.parametrize("workers",[1,4])
@pytest.mark.parametrize("dtype",[np.uint8,np.float32,np.float64])
def test_backend_swapped_footprints_and_morphology(workers,dtype):
    import slimcv as xx
    image=(np.arange(17*19).reshape(17,19)%23).astype(dtype)
    old_workers=xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        def pipeline(backend):
            rectangle=backend.footprint_rectangle((3,5),dtype=np.uint8,decomposition="sequence")
            reflected=backend.mirror_footprint(rectangle)
            padded=backend.pad_footprint(backend.disk(2,dtype=np.uint8))
            return backend.dilation(backend.erosion(image,reflected),padded)
        actual=pipeline(morphology)
        if reference is not None:
            np.testing.assert_array_equal(actual,pipeline(reference))
        else:
            from test_morphology import numpy_filter
            yy,xx_coord=np.ogrid[-2:3,-2:3]
            eroded=numpy_filter("erosion",image,np.ones((3,5)))
            np.testing.assert_array_equal(actual,numpy_filter("dilation",eroded,xx_coord**2+yy**2<=4))
        assert xx.get_num_threads()==workers
    finally:
        xx.set_num_threads(old_workers)


@pytest.mark.parametrize("name,args,dec", [
    ("footprint_rectangle",((3,7,5),),"sequence"), ("footprint_rectangle",((2,6),),"separable"),
    ("disk",(8,),"sequence"), ("disk",(5,),"crosses"), ("ball",(6,),"sequence"),
    ("diamond",(4,),"sequence"), ("ellipse",(3,7),"crosses"), ("octahedron",(3,),"sequence"),
    ("octagon",(3,2),"sequence"), ("star",(4,),None)])
def test_shape_generators_and_decompositions(name,args,dec):
    options = {} if name == "star" else {"decomposition":dec}
    got = getattr(morphology,name)(*args,dtype=np.int16,**options)
    if reference is not None:
        want = getattr(reference,name)(*args,dtype=np.int16,**options)
        if isinstance(got,tuple):
            assert len(got)==len(want)
            for (a,n),(b,m) in zip(got,want):
                assert a.dtype==b.dtype and n==m
                np.testing.assert_array_equal(a,b)
        else:
            np.testing.assert_array_equal(got,want)
    dense = morphology.footprint_from_sequence(got) if isinstance(got,tuple) else got
    assert dense.any()
    if reference is not None and isinstance(got,tuple):
        np.testing.assert_array_equal(dense,reference.footprint_from_sequence(want))
    else:
        np.testing.assert_array_equal(dense,np.flip(dense))
