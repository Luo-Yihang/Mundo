"""The objects the agent's edit code works on: the boxes of the scene program, and vectors and rotations.

A `Box` is one box of the scene with the transform attributes the code may read and assign: `location`, `scale`
(the full side lengths), `dimensions`, `rotation_quaternion` (wxyz), `rotation_euler` (radians) and `rotation_mode`,
which says whether the quaternion or the Euler angles hold the rotation. `Vector`, `Quaternion` and `Euler` are the
value types for the code's own arithmetic. Every value is held in single precision, and the transform an edit leaves
is read from the matrix of the box, so the program stores the box as it is drawn.
"""

import math

import numpy as np

F = np.float32
EPSILON = F(1.1920929e-07)  # spacing of single-precision numbers at 1
# the axes an Euler order turns about, first to last, and whether they are an odd permutation of XYZ
EULER_ORDERS = {
    "XYZ": ((0, 1, 2), False),
    "XZY": ((0, 2, 1), True),
    "YXZ": ((1, 0, 2), True),
    "YZX": ((1, 2, 0), False),
    "ZXY": ((2, 0, 1), False),
    "ZYX": ((2, 1, 0), True),
}


def _single(value):
    """A number in single precision."""
    if not isinstance(value, (int, float, np.number)):
        raise TypeError(f"expected a number, not {type(value).__name__}")
    return F(value)


def _singles(values, count, name):
    """`count` numbers in single precision."""
    values = [_single(x) for x in values]
    if len(values) != count:
        raise ValueError(f"{name} takes {count} numbers, not {len(values)}")
    return values


def _same(a, b):
    """Whether two single-precision numbers are equal or neighbours."""
    i, j = int(a.view(np.int32)), int(b.view(np.int32))
    if (i < 0) != (j < 0):
        return a == b
    return abs(i - j) <= 1


# ---- rotations; a matrix is a list of three columns. The order of the single-precision operations is part of the
# result: a rearranged formula gives a transform that differs in its last digits.


def _unit(v):
    """A 3-vector scaled to length one, and its length; a vanishing vector becomes zero."""
    d = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
    if d > F(1e-35):
        d = np.sqrt(d)
        k = F(1) / d
        return [x * k for x in v], d
    return [F(0)] * 3, F(0)


def _unit_quaternion(q):
    length = np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if length != 0:
        k = F(1) / length
        return [x * k for x in q]
    return [F(0), F(1), F(0), F(0)]


def _wrapped(angle):
    """An angle brought into -pi .. pi."""
    pi = F(math.pi)
    turn = pi * F(2)
    shifted = angle + pi
    return shifted - turn * np.floor(shifted / turn) - pi


def _axis_angle_quaternion(axis, angle):
    """The quaternion of a turn by `angle` about a unit axis."""
    half = float(F(0.5) * angle)
    s = F(math.sin(half))
    return [F(math.cos(half)), *(x * s for x in axis)]


def _quaternion_matrix(q):
    w, x, y, z = (math.sqrt(2.0) * float(c) for c in q)
    wx, wy, wz = w * x, w * y, w * z
    xx, xy, xz = x * x, x * y, x * z
    yy, yz, zz = y * y, y * z, z * z
    columns = [
        [1.0 - yy - zz, wz + xy, -wy + xz],
        [-wz + xy, 1.0 - xx - zz, wx + yz],
        [wy + xz, -wx + yz, 1.0 - xx - yy],
    ]
    return [[F(c) for c in column] for column in columns]


def _matrix_quaternion(m):
    """The quaternion, with w >= 0, of a rotation matrix."""
    if m[2][2] < 0:
        if m[0][0] > m[1][1]:
            trace = F(1) + m[0][0] - m[1][1] - m[2][2]
            s = F(2) * np.sqrt(trace)
            if m[1][2] < m[2][1]:
                s = -s
            x = F(0.25) * s
            s = F(1) / s
            q = [(m[1][2] - m[2][1]) * s, x, (m[0][1] + m[1][0]) * s, (m[2][0] + m[0][2]) * s]
            if trace == 1 and q[0] == 0 and q[2] == 0 and q[3] == 0:
                q[1] = F(1)
        else:
            trace = F(1) - m[0][0] + m[1][1] - m[2][2]
            s = F(2) * np.sqrt(trace)
            if m[2][0] < m[0][2]:
                s = -s
            y = F(0.25) * s
            s = F(1) / s
            q = [(m[2][0] - m[0][2]) * s, (m[0][1] + m[1][0]) * s, y, (m[1][2] + m[2][1]) * s]
            if trace == 1 and q[0] == 0 and q[1] == 0 and q[3] == 0:
                q[2] = F(1)
    elif m[0][0] < -m[1][1]:
        trace = F(1) - m[0][0] - m[1][1] + m[2][2]
        s = F(2) * np.sqrt(trace)
        if m[0][1] < m[1][0]:
            s = -s
        z = F(0.25) * s
        s = F(1) / s
        q = [(m[0][1] - m[1][0]) * s, (m[2][0] + m[0][2]) * s, (m[1][2] + m[2][1]) * s, z]
        if trace == 1 and q[0] == 0 and q[1] == 0 and q[2] == 0:
            q[3] = F(1)
    else:
        trace = F(1) + m[0][0] + m[1][1] + m[2][2]
        s = F(2) * np.sqrt(trace)
        w = F(0.25) * s
        s = F(1) / s
        q = [w, (m[1][2] - m[2][1]) * s, (m[2][0] - m[0][2]) * s, (m[0][1] - m[1][0]) * s]
        if trace == 1 and q[1] == 0 and q[2] == 0 and q[3] == 0:
            q[0] = F(1)
    # the matrix of a rotation gives a unit quaternion; only that of a degenerate matrix is brought to length one
    if abs(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - F(1)) >= F(0.0002) * F(3):
        q = _unit_quaternion(q)
    return q


def _euler_matrix(e, order):
    (i, j, k), odd = EULER_ORDERS[order]
    ti, tj, th = float(e[i]), float(e[j]), float(e[k])
    if odd:
        ti, tj, th = -ti, -tj, -th
    ci, cj, ch = math.cos(ti), math.cos(tj), math.cos(th)
    si, sj, sh = math.sin(ti), math.sin(tj), math.sin(th)
    cc, cs, sc, ss = ci * ch, ci * sh, si * ch, si * sh
    m = [[0.0] * 3 for _ in range(3)]
    m[i][i], m[j][i], m[k][i] = cj * ch, sj * sc - cs, sj * cc + ss
    m[i][j], m[j][j], m[k][j] = cj * sh, sj * ss + cc, sj * cs - sc
    m[i][k], m[j][k], m[k][k] = -sj, cj * si, cj * ci
    return [[F(c) for c in column] for column in m]


def _matrix_euler(m, order):
    """The Euler angles of a rotation matrix; of the two solutions, the one with the smaller angles."""
    (i, j, k), odd = EULER_ORDERS[order]

    def atan2(y, x):
        return F(math.atan2(float(y), float(x)))

    cy = F(math.hypot(float(m[i][i]), float(m[i][j])))
    first, second = [F(0)] * 3, [F(0)] * 3
    if cy > F(16) * EPSILON:
        first[i], first[j], first[k] = atan2(m[j][k], m[k][k]), atan2(-m[i][k], cy), atan2(m[i][j], m[i][i])
        second[i], second[j], second[k] = atan2(-m[j][k], -m[k][k]), atan2(-m[i][k], -cy), atan2(-m[i][j], -m[i][i])
    else:
        first[i], first[j] = atan2(-m[k][j], m[j][j]), atan2(-m[i][k], cy)
        second = list(first)
    if odd:
        first, second = [-x for x in first], [-x for x in second]
    size_first = abs(first[0]) + abs(first[1]) + abs(first[2])
    size_second = abs(second[0]) + abs(second[1]) + abs(second[2])
    return second if size_first > size_second else first


def _euler_quaternion(e, order):
    (i, j, k), odd = EULER_ORDERS[order]
    ti, tj, th = float(e[i] * F(0.5)), float(e[j] * F(-0.5 if odd else 0.5)), float(e[k] * F(0.5))
    ci, cj, ch = math.cos(ti), math.cos(tj), math.cos(th)
    si, sj, sh = math.sin(ti), math.sin(tj), math.sin(th)
    cc, cs, sc, ss = ci * ch, ci * sh, si * ch, si * sh
    a = [0.0] * 3
    a[i], a[j], a[k] = cj * sc - sj * cs, cj * ss + sj * cc, cj * cs - sj * sc
    q = [F(cj * cc + sj * ss), F(a[0]), F(a[1]), F(a[2])]
    if odd:
        q[j + 1] = -q[j + 1]
    return q


def _rotation_and_size(m):
    """A matrix split into its rotation and the lengths of its columns; a mirrored matrix gets negative lengths."""
    (a, sa), (b, sb), (c, sc) = _unit(m[0]), _unit(m[1]), _unit(m[2])
    cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    if cross[0] * c[0] + cross[1] * c[1] + cross[2] * c[2] < 0:
        return [[-x for x in column] for column in (a, b, c)], [-sa, -sb, -sc]
    return [a, b, c], [sa, sb, sc]


# ---- value types


def _component(index, name):
    def get(self):
        if index >= len(self._v):
            raise AttributeError(f"{type(self).__name__} of {len(self._v)} numbers has no component {name}")
        return float(self._v[index])

    def put(self, value):
        get(self)
        self[index] = value

    return property(get, put)


class _Fixed(type):
    """The type of the value types: edit code assigns the components of a value, never those of the type."""

    def __setattr__(cls, name, value):
        raise AttributeError(f"{cls.__name__}.{name} cannot be assigned")


class _Values(metaclass=_Fixed):
    """A fixed number of single-precision values with named components; reads give Python floats."""

    __slots__ = ("_v", "_written")

    @classmethod
    def _of(cls, values):
        new = cls.__new__(cls)
        new._v, new._written = list(values), None
        return new

    def _store(self, values):
        self._v = list(values)
        if self._written is not None:
            self._written(self._v)

    def __len__(self):
        return len(self._v)

    def __iter__(self):
        return (float(x) for x in self._v)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(float(x) for x in self._v[index])
        return float(self._v[index])

    def __setitem__(self, index, value):
        values = list(self._v)
        if isinstance(index, slice):
            new = [_single(x) for x in value]
            if len(new) != len(values[index]):
                raise ValueError("slice assignment must keep the number of components")
            values[index] = new
        else:
            values[index] = _single(value)
        self._store(values)

    def __eq__(self, other):
        if type(other) is not type(self) or len(other._v) != len(self._v):
            return False
        return all(_same(a, b) for a, b in zip(self._v, other._v))

    __hash__ = None

    def __deepcopy__(self, memo):
        return self._of(self._v)

    def __repr__(self):
        return f"{type(self).__name__}(({', '.join(repr(x) for x in self)}))"


class Vector(_Values):
    """A vector of two or more numbers: + and - with a vector, * with a vector (by component) or a number, / by a
    number, @ with a vector (dot product)."""

    __slots__ = ()
    x, y, z, w = (_component(i, name) for i, name in enumerate("xyzw"))

    def __init__(self, values=(0.0, 0.0, 0.0)):
        self._v, self._written = [_single(x) for x in values], None
        if len(self._v) < 2:
            raise ValueError("a Vector has at least two components")

    def _other(self, other, sign):
        if not isinstance(other, Vector):
            raise TypeError(f"Vector {sign} {type(other).__name__} is not supported")
        if len(other._v) != len(self._v):
            raise ValueError(f"Vector {sign} Vector needs vectors of the same size")
        return other._v

    def __add__(self, other):
        return Vector._of(a + b for a, b in zip(self._v, self._other(other, "+")))

    def __sub__(self, other):
        return Vector._of(a - b for a, b in zip(self._v, self._other(other, "-")))

    def __mul__(self, other):
        if isinstance(other, Vector):
            return Vector._of(a * b for a, b in zip(self._v, self._other(other, "*")))
        if isinstance(other, _Values):
            return NotImplemented
        k = _single(other)
        return Vector._of(a * k for a in self._v)

    __rmul__ = __mul__

    def __truediv__(self, other):
        k = _single(other)
        if k == 0:
            raise ZeroDivisionError("Vector division by zero")
        k = F(1) / k
        return Vector._of(a * k for a in self._v)

    def __matmul__(self, other):
        total = 0.0
        for a, b in zip(reversed(self._v), reversed(self._other(other, "@"))):
            total += float(a * b)
        return total

    def __neg__(self):
        return Vector._of(-a for a in self._v)

    def __iadd__(self, other):
        self._store((self + other)._v)
        return self

    def __isub__(self, other):
        self._store((self - other)._v)
        return self

    def __imul__(self, other):
        self._store((self * other)._v)
        return self

    def __itruediv__(self, other):
        self._store((self / other)._v)
        return self

    # vectors order by length; <= and >= also hold for lengths that differ by rounding only
    def _squared_lengths(self, other):
        if not isinstance(other, Vector):
            raise TypeError("a Vector orders only with a Vector")
        return sum(float(x) ** 2 for x in reversed(self._v)), sum(float(x) ** 2 for x in reversed(other._v))

    def __lt__(self, other):
        a, b = self._squared_lengths(other)
        return a < b

    def __gt__(self, other):
        a, b = self._squared_lengths(other)
        return a > b

    def __le__(self, other):
        a, b = self._squared_lengths(other)
        return a < b or abs(a - b) < 1e-6

    def __ge__(self, other):
        a, b = self._squared_lengths(other)
        return a > b or abs(a - b) < 1e-6


class Euler(_Values):
    """Three angles in radians and the order in which the axes are turned."""

    __slots__ = ("_order",)
    x, y, z = (_component(i, name) for i, name in enumerate("xyz"))

    def __init__(self, angles=(0.0, 0.0, 0.0), order="XYZ"):
        if order not in EULER_ORDERS:
            raise ValueError(f"Euler order must be one of {', '.join(EULER_ORDERS)}")
        self._v, self._written, self._order = _singles(angles, 3, "Euler"), None, order

    def __eq__(self, other):
        return _Values.__eq__(self, other) and self._order == other._order

    __hash__ = None

    def __deepcopy__(self, memo):
        return Euler(self, self._order)

    def __repr__(self):
        return f"Euler(({', '.join(repr(x) for x in self)}), {self._order!r})"


class Quaternion(_Values):
    """A rotation as wxyz: Quaternion((w, x, y, z)), Quaternion(axis, angle), or Quaternion(v) for a turn about v
    by its length. @ composes two rotations or rotates a 3-vector; +, - and * act by component."""

    __slots__ = ()
    w, x, y, z = (_component(i, name) for i, name in enumerate("wxyz"))

    def __init__(self, values=(1.0, 0.0, 0.0, 0.0), angle=None):
        values = [_single(x) for x in values]
        if angle is not None:
            axis, length = _unit(_singles(values, 3, "the axis of a Quaternion"))
            wrapped = _wrapped(_single(angle))
            values = _axis_angle_quaternion(axis, wrapped) if length != 0 else [F(1), F(0), F(0), F(0)]
        elif len(values) == 3:
            axis, length = _unit(values)
            values = _axis_angle_quaternion(axis, _wrapped(length)) if length != 0 else [F(1), F(0), F(0), F(0)]
        elif len(values) != 4:
            raise ValueError(f"Quaternion takes 3 or 4 numbers, not {len(values)}")
        self._v, self._written = values, None

    def _other(self, other, sign):
        if not isinstance(other, Quaternion):
            raise TypeError(f"Quaternion {sign} {type(other).__name__} is not supported")
        return other._v

    def __add__(self, other):
        return Quaternion._of(a + b for a, b in zip(self._v, self._other(other, "+")))

    def __sub__(self, other):
        return Quaternion._of(a - b for a, b in zip(self._v, self._other(other, "-")))

    def __mul__(self, other):
        if isinstance(other, Quaternion):
            return Quaternion._of(a * b for a, b in zip(self._v, other._v))
        if isinstance(other, _Values):
            raise TypeError(f"Quaternion * {type(other).__name__} is not supported")
        k = _single(other)
        return Quaternion._of(a * k for a in self._v)

    __rmul__ = __mul__

    def __matmul__(self, other):
        a = self._v
        if isinstance(other, Quaternion):
            b = other._v
            return Quaternion._of(
                [
                    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                    a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
                    a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
                ]
            )
        if not isinstance(other, Vector) or len(other._v) != 3:
            raise TypeError("Quaternion @ rotates a Vector of three numbers or composes with a Quaternion")
        r = other._v
        t0 = -a[1] * r[0] - a[2] * r[1] - a[3] * r[2]
        t1 = a[0] * r[0] + a[2] * r[2] - a[3] * r[1]
        t2 = a[0] * r[1] + a[3] * r[0] - a[1] * r[2]
        t3 = a[0] * r[2] + a[1] * r[1] - a[2] * r[0]
        x = t0 * -a[1] + t1 * a[0] - t2 * a[3] + t3 * a[2]
        y = t0 * -a[2] + t2 * a[0] - t3 * a[1] + t1 * a[3]
        return Vector._of([x, y, t0 * -a[3] + t3 * a[0] - t1 * a[2] + t2 * a[1]])

    def __neg__(self):
        return Quaternion._of(-a for a in self._v)


class Box:
    """One box of the scene, as the edit code sees it.

    `scale` holds the full side lengths, so `dimensions` is the same lengths without their sign. The rotation is
    `rotation_quaternion` while `rotation_mode` is "QUATERNION" and `rotation_euler` while it is an Euler order;
    changing the mode carries the rotation over."""

    __slots__ = ("_location", "_quaternion", "_euler", "_scale", "_mode")

    def __init__(self, translation, rotation, scale):
        size = _singles(scale, 3, "scale")
        columns = _quaternion_matrix(_singles(rotation, 4, "rotation"))
        turned, size = _rotation_and_size([[c * size[j] for c in columns[j]] for j in range(3)])
        self._location = Vector(_singles(translation, 3, "translation"))
        self._quaternion = Quaternion._of(_matrix_quaternion(turned))
        self._euler = Euler()
        self._scale = Vector._of(size)
        self._mode = "QUATERNION"

    @property
    def location(self):
        return self._location

    @location.setter
    def location(self, value):
        self._location._store(_singles(value, 3, "location"))

    @property
    def scale(self):
        return self._scale

    @scale.setter
    def scale(self, value):
        self._scale._store(_singles(value, 3, "scale"))

    @property
    def dimensions(self):
        view = Vector._of(abs(x) for x in self._scale._v)
        view._written = self._resize
        return view

    @dimensions.setter
    def dimensions(self, value):
        self._resize(_singles(value, 3, "dimensions"))

    def _resize(self, lengths):
        self._scale._store(np.copysign(d, s) for d, s in zip(lengths, self._scale._v))

    @property
    def rotation_quaternion(self):
        return self._quaternion

    @rotation_quaternion.setter
    def rotation_quaternion(self, value):
        self._quaternion._store(_singles(value, 4, "rotation_quaternion"))

    @property
    def rotation_euler(self):
        return self._euler

    @rotation_euler.setter
    def rotation_euler(self, value):
        self._euler._store(_singles(value, 3, "rotation_euler"))

    @property
    def rotation_mode(self):
        return self._mode

    @rotation_mode.setter
    def rotation_mode(self, mode):
        if mode != "QUATERNION" and mode not in EULER_ORDERS:
            raise ValueError(f'rotation_mode must be "QUATERNION" or one of {", ".join(EULER_ORDERS)}')
        if mode != "QUATERNION":
            if self._mode == "QUATERNION":
                self._quaternion._store(_unit_quaternion(self._quaternion._v))
                self._euler._store(_matrix_euler(_quaternion_matrix(self._quaternion._v), mode))
            self._euler._order = mode
        elif self._mode != "QUATERNION":
            self._quaternion._store(_euler_quaternion(self._euler._v, self._mode))
        self._mode = mode

    def snapshot(self):
        """Everything an edit can change, for comparison."""
        return tuple(self._location), tuple(self._quaternion), tuple(self._euler), tuple(self._scale), self._mode

    def transform(self):
        """Translation, wxyz rotation and side lengths of the box as its matrix gives them."""
        if self._mode == "QUATERNION":
            columns = _quaternion_matrix(_unit_quaternion(self._quaternion._v))
        else:
            columns = _euler_matrix(self._euler._v, self._mode)
        size = self._scale._v
        turned, size = _rotation_and_size([[size[j] * c for c in columns[j]] for j in range(3)])
        quaternion = _matrix_quaternion(turned)
        return list(self._location), [float(x) for x in quaternion], [float(x) for x in size]
