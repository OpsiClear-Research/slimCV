"""Exact scalar CAPI/private-getter boundaries; no original recapture or timing."""
from types import SimpleNamespace
import pytest

@pytest.mark.parametrize('count,scale,bits',[(0,1.,'0000000000000000'),(3,.5,'000000000000f83f'),(2**53,1.,'0000000000004043')])
def test_scalar_capi_preserves_primitive_words(count,scale,bits):
    import numpy as np
    from slimcv import _core
    value,status=_core.regionprops_state_scaled_count_f64(count,np.float64(scale))
    assert type(value) is np.float64 and value.tobytes().hex()==bits and status==0
    value,status=_core.regionprops_state_extent_f64(np.float64(0),np.float64(0))
    assert type(value) is np.float64 and value.tobytes().hex()=='000000000000f8ff' and status==1

@pytest.mark.parametrize('dtype',['float32','int64','python'])
def test_scalar_capi_exact_type_refusal(dtype):
    import numpy as np
    from slimcv import _core
    value=1. if dtype=='python' else getattr(np,dtype)(1)
    assert _core.regionprops_state_scaled_count_f64(3,value) is None
    assert _core.regionprops_state_extent_f64(value,np.float64(2)) is None

@pytest.mark.parametrize('workers',[1,4])
def test_cached_scalar_descriptors(workers):
    import numpy as np
    from slimcv import get_num_threads, measure, set_num_threads
    prior = get_num_threads()
    try:
        set_num_threads(workers)
        region, = measure.regionprops(np.array([[1, 1], [1, 0]], np.int16))
        assert region.area == 3 and region.area_bbox == 4
        assert region._cache['area'] == region.area
        assert type(region.extent) is np.float64 and region.extent == .75
    finally:
        set_num_threads(prior)


def test_private_compiled_getters_read_dependencies_once_in_source_order():
    import numpy as np
    from slimcv import _core
    events=[]
    class Image:
        @property
        def size(self):events.append('size');return 4
    class Probe:
        @property
        def image(self):events.append('image');return Image()
        @property
        def _pixel_area(self):events.append('pixel_area');return np.float64(.5)
        @property
        def area(self):events.append('area');return np.float64(1)
        @property
        def area_bbox(self):events.append('area_bbox');return np.float64(2)
    assert _core.regionprops_state_area_bbox_get(Probe())==np.float64(2)
    assert events==['image','size','pixel_area'];events.clear()
    assert _core.regionprops_state_extent_get(Probe())==np.float64(.5)
    assert events==['area','area_bbox']

@pytest.mark.parametrize('value_kind',['float32','negative','nonfinite','python'])
def test_getter_refusal_retains_already_evaluated_operands(value_kind):
    import numpy as np
    from slimcv import _core
    value={'float32':np.float32(2),'negative':np.float64(-1),'nonfinite':np.float64(float('inf')),'python':2.}[value_kind]
    events=[]
    class Probe:
        @property
        def image(self):events.append('image');return SimpleNamespace(size=3)
        @property
        def _pixel_area(self):events.append('pixel_area');return value
        @property
        def area(self):events.append('area');return value
        @property
        def area_bbox(self):events.append('bbox');return np.float64(2)
    result=_core.regionprops_state_area_bbox_get(Probe())
    assert type(result) is tuple and result[0]==3 and result[1] is value
    assert events==['image','pixel_area'];events.clear()
    result=_core.regionprops_state_extent_get(Probe())
    assert type(result) is tuple and result[0] is value and result[1]==np.float64(2)
    assert events==['area','bbox']

@pytest.mark.parametrize('policy',['print','log'])
def test_zero_spacing_delivers_numpy_error_policy(policy, capfd):
    import numpy as np
    from slimcv import measure
    region, = measure.regionprops(np.ones((2, 2), np.int16), spacing=(0., 0.))
    events = []
    class Log:
        def write(self, text):
            events.append(text)
    with np.errstate(all='ignore', invalid=policy, call=Log()):
        assert np.isnan(region.extent)
    if policy == 'print':
        assert 'invalid value encountered in scalar divide' in capfd.readouterr().err
    else:
        assert events == ['Warning: invalid value encountered in scalar divide\n']

@pytest.mark.parametrize('policy',['print','log'])
def test_finite_extent_under_numpy_policy(policy):
    import numpy as np
    from slimcv import measure
    region, = measure.regionprops(np.array([[1, 1], [1, 0]], np.int16))
    with np.errstate(all='ignore', invalid=policy):
        assert region.extent == .75
