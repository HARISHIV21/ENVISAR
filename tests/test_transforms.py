import numpy as np
import pytest
from src.geometry.transforms import validate_transform, invert_transform, transform_points, estimate_object_frame


def test_transform_round_trip():
    T=np.eye(4); T[:3,3]=[1,2,3]
    p=np.array([[0.,0.,1.],[1.,0.,0.]])
    q=transform_points(transform_points(p,T),invert_transform(T))
    assert np.allclose(q,p)


def test_reject_invalid_rotation():
    T=np.eye(4); T[0,0]=2
    with pytest.raises(ValueError): validate_transform(T)


def test_estimate_object_frame():
    rng=np.random.default_rng(4)
    pts=rng.normal(size=(100,3))*[2,1,.5]+[1,2,3]
    T,_=estimate_object_frame(pts)
    assert np.allclose(T[:3,3],pts.mean(axis=0))
