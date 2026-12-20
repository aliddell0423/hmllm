from __future__ import annotations
from typing import Callable

from core.backward import unbroadcast, relu_backward, sigmoid_backward, gelu_backward, softmax_backward
from core.primitives import batched_matrix_multiply, relu, sigmoid, gelu, softmax, layer_norm, layer_norm_backward
from losses.losses import cross_entropy, cross_entropy_backward

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class Tensor:
    def __init__(
        self,
        data: FloatArray | list | float | int,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ):
        self.data: FloatArray = np.array(data, dtype=np.float64)
        self.grad: FloatArray = np.zeros_like(self.data)
        self._op = _op
        self._prev = set(_children)
        self._backward: Callable[[], None] = lambda: None

    def __repr__(self) -> str:
        return f"Tensor(data={self.data})"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def _coerce(self, other: Tensor | float | int) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor(other)

    def __add__(self, other: Tensor | float | int) -> Tensor:
        other = self._coerce(other)
        out = Tensor(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)
        out._backward = _backward
        return out

    def __mul__(self, other: Tensor | float | int) -> Tensor:
        other = self._coerce(other)
        out = Tensor(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += unbroadcast(out.grad * other.data, self.shape)
            other.grad += unbroadcast(out.grad * self.data, other.shape)
        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Tensor:
        out = Tensor(self.data ** exponent, (self,), f'**{exponent}')
        def _backward():
            self.grad += out.grad * exponent * self.data ** (exponent - 1)
        out._backward = _backward
        return out
    
    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), (self,), 'sum')
        def _backward():
            if axis is not None and not keepdims:
                new_grad = np.expand_dims(out.grad, axis=axis)
            else:
                new_grad = out.grad
            if self.grad.shape != new_grad.shape:
                new_grad = np.broadcast_to(new_grad, self.grad.shape)
 
            self.grad += new_grad
        out._backward = _backward
        return out
    
    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        out = Tensor(np.mean(self.data, axis=axis, keepdims=keepdims), (self,), 'mean')
        def _backward():
            if axis is not None and not keepdims:
                new_grad = np.expand_dims(out.grad, axis=axis)
            else:
                new_grad = out.grad
            if self.grad.shape != new_grad.shape:
                new_grad = np.broadcast_to(new_grad, self.grad.shape)
 
            if axis is None:
                self.grad += new_grad / self.data.size
            elif isinstance(axis, int):
                self.grad += new_grad / self.data.shape[axis]
            elif isinstance(axis, tuple):
                self.grad += new_grad / np.prod([self.data.shape[i] for i in axis])
        out._backward = _backward
        return out
    
    
    def __neg__(self) -> Tensor:
        return self * -1

    def __sub__(self, other: Tensor | float | int) -> Tensor:
        return self + (-other)

    def __truediv__(self, other: Tensor | float | int) -> Tensor:
        return self * (self._coerce(other) ** -1)

    def __radd__(self, other: Tensor | float | int) -> Tensor:
        return self + other

    def __rmul__(self, other: Tensor | float | int) -> Tensor:
        return self * other

    def __rsub__(self, other: Tensor | float | int) -> Tensor:
        return other + (-self)

    def __rtruediv__(self, other: Tensor | float | int) -> Tensor:
        return other * (self ** -1)
    
    def __matmul__(self, other: Tensor) -> Tensor:
        out = Tensor(batched_matrix_multiply(self.data, other.data), (self, other), 'matmul')
        def _backward():
            self.grad += unbroadcast(batched_matrix_multiply(out.grad, np.swapaxes(other.data, -2, -1)), self.grad.shape)
            other.grad += unbroadcast(batched_matrix_multiply(np.swapaxes(self.data, -2, -1), out.grad), other.grad.shape)
        out._backward = _backward
        return out
    
    def relu(self) -> Tensor:
        out = Tensor(relu(self.data), (self,), 'relu')
        def _backward():
            self.grad += relu_backward(self.data, out.grad)
        out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        out = Tensor(sigmoid(self.data), (self,), 'sigmoid')
        def _backward():
            self.grad += sigmoid_backward(self.data, out.grad)
        out._backward = _backward
        return out

    def gelu(self) -> Tensor:
        out = Tensor(gelu(self.data), (self,), 'gelu')
        def _backward():
            self.grad += gelu_backward(self.data, out.grad)
        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        out = Tensor(softmax(self.data, axis), (self,), 'softmax')
        def _backward():
            self.grad += softmax_backward(out.data, out.grad, axis)
        out._backward = _backward
        return out
    
    def _topological_sort(self) -> list[Tensor]:
        topo: list[Tensor] = []
        visited: set[Tensor] = set()
        def build_topo(v: Tensor):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        return topo

    def backward(self) -> None:
        self.grad = np.ones_like(self.data)

        for v in reversed(self._topological_sort()):
            v._backward()
    
    def transpose(
        self,
        dim0: int = -2,
        dim1: int = -1,
    ) -> Tensor:
        out = Tensor(
            np.swapaxes(self.data, dim0, dim1),
            (self,),
            'transpose'
        )

        def _backward():
            self.grad += np.swapaxes(out.grad, dim0, dim1)

        out._backward = _backward
        return out
    
    def cross_entropy(self, targets: NDArray[np.int64]) -> Tensor:
        out = Tensor(cross_entropy(self.data, targets), (self,), 'cross_entropy')
        def _backward():
            self.grad += cross_entropy_backward(self.data, targets, out.grad)
        out._backward = _backward
        return out

    def layer_norm(
        self,
        gamma: Tensor,
        beta: Tensor,
        epsilon: float = 1e-5,
    ) -> Tensor:

        out = Tensor(
            layer_norm(self.data, gamma.data, beta.data, epsilon),
            (self, gamma, beta),
            "layer_norm"
        )

        def _backward():
            dx, dgamma, dbeta = layer_norm_backward(
                self.data, gamma.data, out.grad, epsilon
            )

            self.grad += dx
            gamma.grad += dgamma
            beta.grad += dbeta

        out._backward = _backward

        return out
    
    def reshape(self, *shape: int) -> Tensor:
        out = Tensor(
            self.data.reshape(*shape),
            (self,),
            'reshape'
        )

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward

        return out
    
    def permute(self, *axes: int) -> Tensor:
        out = Tensor(
            np.transpose(self.data, axes),
            (self,),
            'permute'
        )

        def _backward():
            self.grad += np.transpose(out.grad, np.argsort(axes))

        out._backward = _backward

        return out

    def unsqueeze(self, axis: int) -> Tensor:
        return self.reshape(*np.expand_dims(self.data, axis).shape)


    def squeeze(
        self,
        axis: int | tuple[int, ...] | None = None,
    ) -> Tensor:
        return self.reshape(*np.squeeze(self.data, axis).shape)
    
    def __getitem__(self, index) -> Tensor:
        out = Tensor(
            self.data[index],
            (self,),
            'getitem'
        )

        def _backward():
            np.add.at(self.grad, index, out.grad)

        out._backward = _backward

        return out

    def masked_fill(
        self,
        mask: NDArray[np.bool_],
        value: float,
    ) -> Tensor:
        out = Tensor(
            np.where(mask, value, self.data),
            (self,),
            'masked_fill'
        )

        def _backward():
            self.grad += np.where(mask, 0, out.grad)

        out._backward = _backward

        return out

    @staticmethod
    def concat(
        tensors: list[Tensor],
        axis: int = 0,
    ) -> Tensor:
        out = Tensor(
            np.concatenate([t.data for t in tensors], axis=axis),
            tensors,
            'concat'
        )

        def _backward():
            split_sizes = [t.data.shape[axis] for t in tensors]
            split_indices = np.cumsum(split_sizes)[:-1]

            dx_list = np.split(out.grad, split_indices, axis=axis)

            for t, dx in zip(tensors, dx_list):
                t.grad += dx

            out._backward = _backward

        return out
    
    def swapaxes(
        self,
        axis1: int,
        axis2: int,
        ) -> Tensor:
        out = Tensor(
            np.swapaxes(self.data, axis1, axis2),
            (self,),
            'swapaxes'
        )

        def _backward():
            self.grad += np.swapaxes(out.grad, axis1, axis2)

        out._backward = _backward
        return out