"""Tests for Assignment 1: NumPy neural-network primitives.

Run: python -m pytest test_primitives.py -v
By default imports primitives.py. Override with PRIMITIVES_MODULE.
Set PRIMITIVES_MODULE to an importable module name, without .py.
Contract: dot_product supports broadcasted batches; matmul supports 2D;
batched_matrix_multiply supports rank >= 2; transpose supports 2D.
"""
import importlib
import os
import math
import numpy as np
import pytest

p = importlib.import_module(os.getenv('PRIMITIVES_MODULE', 'core.primitives'))
RTOL = 1e-10
ATOL = 1e-12


def random_array(shape, seed=42):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float64)


def check(actual, expected):
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


def call_unchanged(fn, *args, **kwargs):
    snapshots = [(a, a.copy()) for a in args if isinstance(a, np.ndarray)]
    snapshots += [(a, a.copy()) for a in kwargs.values() if isinstance(a, np.ndarray)]
    result = fn(*args, **kwargs)
    for original, snapshot in snapshots:
        np.testing.assert_array_equal(original, snapshot)
    return result


@pytest.mark.parametrize('sa,sb', [((3,), (3,)), ((0,), (0,)),
    ((8,5),(5,)), ((8,5),(8,5)), ((8,1,5),(1,12,5))])
def test_dot_product(sa, sb):
    a,b = random_array(sa),random_array(sb,43)
    check(call_unchanged(p.dot_product,a,b), np.einsum('...i,...i->...',a,b))


@pytest.mark.parametrize('sa,sb', [((),(3,)), ((3,),(4,)), ((1,),(4,)),
    ((2,3),(4,3))])
def test_dot_product_invalid(sa,sb):
    with pytest.raises(ValueError):
        p.dot_product(random_array(sa),random_array(sb))


@pytest.mark.parametrize('m,k,n', [(2,2,2),(4,3,2),(2,3,5),(1,4,1),
    (0,3,2),(3,0,2),(3,2,0)])
def test_matrix_multiply(m,k,n):
    a,b = random_array((m,k)),random_array((k,n),43)
    check(call_unchanged(p.matrix_multiply,a,b), a @ b)


@pytest.mark.parametrize('sa,sb', [((3,4),(2,3)),((3,1),(4,5)),
    ((3,),(3,2)),((2,3,4),(4,5)),((),(2,2))])
def test_matrix_multiply_invalid(sa,sb):
    with pytest.raises(ValueError):
        p.matrix_multiply(random_array(sa),random_array(sb))


@pytest.mark.parametrize('sa,sb', [((3,4),(4,5)),((8,3,4),(4,5)),
    ((8,3,4),(8,4,5)),((8,12,3,4),(8,12,4,5)),
    ((8,1,3,4),(1,12,4,5)),((2,1,4,3,4),(1,3,4,4,5)),
    ((2,1,2,1,3,2,4),(1,3,2,2,3,4,5)),
    ((2,1,3,2,4),(2,3,2,2,3,4,5)),
    ((0,3,4),(1,4,5)),((2,3,0),(1,0,5))])
def test_batched_matrix_multiply(sa,sb):
    a,b = random_array(sa),random_array(sb,43)
    check(call_unchanged(p.batched_matrix_multiply,a,b),a @ b)


@pytest.mark.parametrize('sa,sb', [((8,3,4),(12,4,5)),((8,3,1),(8,4,5)),
    ((2,3,4,5,6),(2,8,4,6,7)),((3,),(3,2)),((2,3),(3,)),((),(2,2))])
def test_batched_matrix_multiply_invalid(sa,sb):
    with pytest.raises(ValueError):
        p.batched_matrix_multiply(random_array(sa),random_array(sb))


@pytest.mark.parametrize('shape', [(2,3),(4,1),(1,4),(0,3),(3,0),(0,0)])
def test_transpose(shape):
    a = random_array(shape)
    check(call_unchanged(p.transpose,a),a.T)


@pytest.mark.parametrize('shape', [(),(3,),(2,3,4)])
def test_transpose_invalid(shape):
    with pytest.raises(ValueError):
        p.transpose(random_array(shape))


def reference_softmax(x,axis):
    # logaddexp.reduce computes log(sum(exp(x))) without overflow.
    return np.exp(x - np.logaddexp.reduce(x,axis=axis,keepdims=True))


@pytest.mark.parametrize('shape,axis', [((5,),-1),((3,4),0),((3,4),1),
    ((2,3,4),-2),((2,3,4),-1),((2,3,4),0),((2,1,3),1)])
def test_softmax(shape,axis):
    x=random_array(shape)
    actual=call_unchanged(p.softmax,x,axis=axis)
    check(actual,reference_softmax(x,axis))
    check(np.sum(actual,axis=axis),np.ones(np.sum(x,axis=axis).shape))
    assert np.all(actual >= 0)


@pytest.mark.parametrize('offset', [-1000.,0.,1000.])
def test_softmax_stability(offset):
    x=np.array([1.,2.,3.])+offset
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        check(p.softmax(x),np.array([0.09003057317038046,0.24472847105479764,0.6652409557748218]))


def test_softmax_default_axis():
    x=random_array((2,3,4))
    check(p.softmax(x),reference_softmax(x,-1))


def test_softmax_masked_values():
    x=np.array([[0.,-np.inf,1.],[-np.inf,2.,-np.inf]])
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        check(p.softmax(x),reference_softmax(x,-1))


@pytest.mark.parametrize('shape', [(),(7,),(2,3),(2,3,4),(0,3)])
@pytest.mark.parametrize('name,reference', [
    ('sigmoid',lambda x: np.exp(-np.logaddexp(0.,-x))),
    ('relu',lambda x: np.maximum(x,0.)),
    ('gelu',lambda x: 0.5*x*(1.+np.tanh(math.sqrt(2./math.pi)*(x+0.044715*x**3))))])
def test_activation(name,reference,shape):
    x=random_array(shape)
    check(call_unchanged(getattr(p,name),x),reference(x))


def test_sigmoid_extreme_values():
    x=np.array([-1000.,-100.,-10.,-1.,0.,1.,10.,100.,1000.])
    with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
        actual=p.sigmoid(x)
        expected=np.exp(-np.logaddexp(0.,-x))
    np.testing.assert_allclose(actual,expected,rtol=RTOL,atol=0.)
    assert actual.shape == x.shape
    assert np.all((actual >= 0)&(actual <= 1))


def test_relu_edge_values():
    x=np.array([-np.inf,-3.,-0.,0.,3.,np.inf,np.nan])
    check(call_unchanged(p.relu,x),np.maximum(x,0.))


@pytest.mark.parametrize('shape', [(4,),(8,4),(8,12,4),(2,3,4,5,4),(0,4)])
@pytest.mark.parametrize('with_bias',[False,True])
def test_linear(shape,with_bias):
    x,w=random_array(shape),random_array((5,4),43)
    b=random_array((5,),44) if with_bias else None
    expected=x @ w.T
    if b is not None:
        expected=expected+b
    check(call_unchanged(p.linear,x,w,b),expected)


def test_linear_default_bias():
    x,w=random_array((4,)),random_array((5,4),43)
    check(p.linear(x,w),x @ w.T)


@pytest.mark.parametrize('sx,sw,sb', [((),(5,4),None),((4,),(),(5,)),
    ((4,),(4,),None),((4,),(2,5,4),None),((3,),(5,4),None),
    ((1,),(5,4),None),((4,),(5,4),(1,)),((4,),(5,4),(1,5)),
    ((4,),(5,4),())])
def test_linear_invalid(sx,sw,sb):
    x,w=random_array(sx),random_array(sw,43)
    b=None if sb is None else random_array(sb,44)
    with pytest.raises(ValueError):
        p.linear(x,w,b)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
