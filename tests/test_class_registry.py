"""Registry mechanics only, not native class or performance evidence."""
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('class_registry_unit',Path(__file__).parents[1]/'python/slimcv/coverage.py')
registry=importlib.util.module_from_spec(spec);spec.loader.exec_module(registry)


def test_class_registry_never_inflates_image_or_metadata_counts(monkeypatch):
    functions=registry.native_functions()
    kinds={api:registry.execution_kind(api) for api in functions}
    assert sum(registry.execution_kind(api)=='metadata' for api in functions)==3
    assert not set(functions)&set(registry.native_classes())
    assert not set(functions)&set(registry.class_metadata_providers())
    assert not set(registry.native_classes())&set(registry.class_metadata_providers())
    with monkeypatch.context() as scope:
        scope.setattr(registry,'NATIVE_CLASSES',{})
        scope.setattr(registry,'CLASS_METADATA_PROVIDERS',{})
        assert registry.native_functions()==functions
        assert {api:registry.execution_kind(api) for api in functions}==kinds


@pytest.mark.parametrize('name',registry._CLASS_EXTRA_MEMBERS)
def test_class_contract_keeps_members_state_providers_and_evidence_distinct(name):
    api='transform.'+name;contract=registry.class_contract(api)
    assert contract['registered']==(api in registry.native_classes())
    assert set(contract['members'])>=set(registry._CLASS_BASE_MEMBERS)
    assert {'params','user_attributes','inverse','estimation'}==set(contract['state'])
    assert 'NumPy' in contract['providers']['fitting']
    assert 'external' in contract['workers']['math_providers']
    assert contract['parity_evidence'] is contract['performance_evidence'] is None
    contract['members'].clear()
    assert registry.class_contract(api)['members'], 'caller mutated registry facts'


def test_unknown_class_contract_is_explicit():
    with pytest.raises(KeyError):registry.class_contract('transform.UnportedClass')


def test_exception_metadata_provider_does_not_inflate_native_classes():
    assert set(registry.class_metadata_providers())=={
        'util.FailedEstimationAccessError','util.PendingSkimage2Change'}
    assert set(registry.native_classes())=={
        'feature.BRIEF','feature.CENSURE','feature.Cascade','feature.ORB','feature.SIFT',
        'filters.LPIFilter2D','future.TrainableSegmenter',
        'graph.MCP','graph.MCP_Connect','graph.MCP_Flexible','graph.MCP_Geometric','graph.RAG',
        'io.ImageCollection','io.MultiImage',
        'measure.CircleModel','measure.EllipseModel','measure.LineModelND','measure.RansacModelProtocol',
        'transform.ProjectiveTransform','transform.AffineTransform','transform.EuclideanTransform',
        'transform.SimilarityTransform','transform.EssentialMatrixTransform','transform.FundamentalMatrixTransform',
        'transform.PiecewiseAffineTransform','transform.PolynomialTransform','transform.ThinPlateSplineTransform'}
    assert not set(registry.class_metadata_providers())&set(registry.native_classes())
    contract=registry.class_contract('util.FailedEstimationAccessError')
    assert contract['implementation']=='exception-metadata-provider'
    assert 'Canonical' in contract['providers']['exception']
    assert contract['parity_evidence'] is contract['performance_evidence'] is None
