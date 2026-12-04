from typing import Callable


class Value:
    def __init__(
        self,
        data: float,
        _children: tuple[Value, ...] = (),
        _op: str = "",
    ):
        self.data = data
        self.grad = 0.0
        self._op = _op
        self._prev = set(_children)
        self._backward: Callable[[], None] = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    @staticmethod
    def _coerce(other: Value | float | int) -> Value:
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other: Value | float | int) -> Value:
        other = self._coerce(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __radd__(self, other: Value | float | int) -> Value:
        return self + other

    def __mul__(self, other: Value | float | int) -> Value:
        other = self._coerce(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other: Value | float | int) -> Value:
        return self * other

    def __pow__(self, exponent: float) -> Value:
        out = Value(self.data ** exponent, (self,), '**')
        def _backward():
            self.grad += exponent * self.data ** (exponent - 1) * out.grad
        out._backward = _backward
        return out

    def __sub__(self, other: Value | float | int) -> Value:
        other = self._coerce(other)
        out = Value(self.data - other.data, (self, other), '-')
        def _backward():
            self.grad += out.grad
            other.grad -= out.grad
        out._backward = _backward
        return out

    def __rsub__(self, other: Value | float | int) -> Value:
        return self._coerce(other) - self

    def __truediv__(self, other: Value | float | int) -> Value:
        other = self._coerce(other)
        out = Value(self.data / other.data, (self, other), '/')
        def _backward():
            self.grad += out.grad / other.data
            other.grad -= self.data * out.grad / other.data ** 2
        out._backward = _backward
        return out

    def __rtruediv__(self, other: Value | float | int) -> Value:
        return self._coerce(other) / self

    def relu(self) -> Value:
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out
    
    def leaky_relu(self, alpha: float = 0.01) -> Value:
        out = Value(self.data if self.data > 0 else alpha * self.data, (self,), 'leaky_relu')
        def _backward():
            self.grad += (1 if out.data > 0 else alpha) * out.grad
        out._backward = _backward
        return out

    def backward(self) -> None:
        self.grad = 1.0
        for v in reversed(self._topological_sort()):
            v._backward()

    def _topological_sort(self) -> list[Value]:
        topo: list[Value] = []
        visited: set[Value] = set()
        def build_topo(v: Value):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        return topo
