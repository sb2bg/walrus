"""The ray tracer in main.walrus, line for line, for comparison.

    python3 raytracer.py [width] [height] [samples] [out.ppm]
"""

import math
import sys
import time


class Vec:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def add(self, o):
        return Vec(self.x + o.x, self.y + o.y, self.z + o.z)

    def sub(self, o):
        return Vec(self.x - o.x, self.y - o.y, self.z - o.z)

    def scale(self, s):
        return Vec(self.x * s, self.y * s, self.z * s)

    def mul(self, o):
        return Vec(self.x * o.x, self.y * o.y, self.z * o.z)

    def dot(self, o):
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o):
        return Vec(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def length(self):
        return math.sqrt(self.dot(self))

    def unit(self):
        return self.scale(1.0 / self.length())

    def reflect(self, n):
        return self.sub(n.scale(2.0 * self.dot(n)))


class Material:
    __slots__ = ("color", "diffuse", "specular", "shine", "mirror", "ior")

    def __init__(self, color, diffuse, specular, shine, mirror, ior):
        self.color = color
        self.diffuse = diffuse
        self.specular = specular
        self.shine = shine
        self.mirror = mirror
        self.ior = ior


class Sphere:
    __slots__ = ("center", "radius", "r2", "material")

    def __init__(self, center, radius, material):
        self.center = center
        self.radius = radius
        self.r2 = radius * radius
        self.material = material

    def hit(self, origin, dir):
        oc = origin.sub(self.center)
        b = oc.dot(dir)
        disc = b * b - (oc.dot(oc) - self.r2)
        if disc < 0:
            return -1.0
        root = math.sqrt(disc)
        t = -b - root
        if t > EPS:
            return t
        t = -b + root
        if t > EPS:
            return t
        return -1.0


class Hit:
    __slots__ = ("t", "point", "normal", "material")

    def __init__(self, t, point, normal, material):
        self.t = t
        self.point = point
        self.normal = normal
        self.material = material


class Light:
    __slots__ = ("position", "color")

    def __init__(self, position, color):
        self.position = position
        self.color = color


EPS = 0.0001
MAX_DEPTH = 6
AMBIENT = 0.08
BLACK = Vec(0.0, 0.0, 0.0)
UP = Vec(0.0, 1.0, 0.0)

CHECK_LIGHT = Material(Vec(0.9, 0.9, 0.86), 0.9, 0.1, 3, 0.12, 0.0)
CHECK_DARK = Material(Vec(0.12, 0.14, 0.18), 0.9, 0.1, 3, 0.12, 0.0)

SPHERES = [
    Sphere(Vec(-2.0, 1.25, 2.2), 1.25, Material(Vec(0.95, 0.95, 0.95), 0.05, 0.9, 7, 0.9, 0.0)),
    Sphere(Vec(0.35, 0.85, -0.1), 0.85, Material(Vec(0.97, 1.0, 0.98), 0.0, 0.9, 8, 0.0, 1.5)),
    Sphere(Vec(2.4, 0.75, 1.9), 0.75, Material(Vec(0.85, 0.22, 0.16), 0.85, 0.5, 5, 0.08, 0.0)),
    Sphere(Vec(0.4, 0.45, 3.4), 0.45, Material(Vec(0.95, 0.7, 0.2), 0.6, 0.8, 6, 0.45, 0.0)),
]

RING = [
    [1.0, 0.25, 0.3], [1.0, 0.6, 0.15], [0.95, 0.9, 0.2], [0.35, 0.85, 0.3],
    [0.2, 0.75, 0.9], [0.3, 0.4, 1.0], [0.65, 0.35, 0.95], [0.95, 0.4, 0.75],
]
RING_XZ = [
    [3.6, 0.0], [2.55, 2.55], [0.0, 3.6], [-2.55, 2.55],
    [-3.6, 0.0], [-2.55, -2.55], [0.0, -3.6], [2.55, -2.55],
]
for i in range(8):
    c = RING[i]
    xz = RING_XZ[i]
    material = Material(Vec(c[0], c[1], c[2]), 0.8, 0.6, 5, 0.2, 0.0)
    SPHERES.append(Sphere(Vec(xz[0] * 0.9 + 0.2, 0.3, xz[1] * 0.9 + 1.4), 0.3, material))

LIGHTS = [
    Light(Vec(-4.0, 7.0, -3.0), Vec(0.85, 0.8, 0.75)),
    Light(Vec(5.0, 4.0, -1.5), Vec(0.35, 0.4, 0.5)),
]


def nearest(origin, dir):
    best_t = math.inf
    best = None
    for sphere in SPHERES:
        t = sphere.hit(origin, dir)
        if t > 0 and t < best_t:
            best_t = t
            best = sphere
    floor_t = -1.0
    if dir.y < 0:
        floor_t = -origin.y / dir.y
    if floor_t > EPS and floor_t < best_t:
        point = origin.add(dir.scale(floor_t))
        squares = math.floor(point.x) + math.floor(point.z)
        material = CHECK_DARK
        if squares - 2 * math.floor(squares / 2) == 0:
            material = CHECK_LIGHT
        return Hit(floor_t, point, UP, material)
    if best is None:
        return None
    point = origin.add(dir.scale(best_t))
    normal = point.sub(best.center).scale(1.0 / best.radius)
    return Hit(best_t, point, normal, best.material)


def shadowed(origin, dir, dist):
    for sphere in SPHERES:
        t = sphere.hit(origin, dir)
        if t > 0 and t < dist:
            return True
    return False


def sky(dir):
    t = dir.y
    if t < 0:
        t = 0.0
    return Vec(0.85 - 0.65 * t, 0.9 - 0.5 * t, 1.0 - 0.15 * t)


def trace(origin, dir, depth):
    hit = nearest(origin, dir)
    if hit is None:
        return sky(dir)
    m = hit.material
    if m.ior > 0:
        return glass(hit, dir, depth)
    p = hit.point
    n = hit.normal
    lifted = p.add(n.scale(EPS))
    color = m.color.scale(AMBIENT)
    for light in LIGHTS:
        to_light = light.position.sub(p)
        dist = to_light.length()
        l = to_light.scale(1.0 / dist)
        ndl = n.dot(l)
        if ndl > 0 and not shadowed(lifted, l, dist):
            color = color.add(m.color.mul(light.color).scale(m.diffuse * ndl))
            nh = n.dot(l.sub(dir).unit())
            if nh > 0:
                spec = nh
                for _ in range(m.shine):
                    spec = spec * spec
                color = color.add(light.color.scale(m.specular * spec))
    if m.mirror > 0 and depth < MAX_DEPTH:
        bounce = trace(lifted, dir.reflect(n), depth + 1)
        color = color.scale(1.0 - m.mirror).add(bounce.scale(m.mirror))
    return color


def glass(hit, dir, depth):
    if depth >= MAX_DEPTH:
        return BLACK
    m = hit.material
    n = hit.normal
    cos_i = -dir.dot(n)
    eta = 1.0 / m.ior
    if cos_i < 0:
        cos_i = -cos_i
        n = n.scale(-1.0)
        eta = m.ior
    r0 = (1.0 - m.ior) / (1.0 + m.ior)
    r0 = r0 * r0
    x = 1.0 - cos_i
    fresnel = r0 + (1.0 - r0) * x * x * x * x * x
    reflected = trace(hit.point.add(n.scale(EPS)), dir.reflect(n), depth + 1)
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    if k < 0:
        return reflected
    bent = dir.scale(eta).add(n.scale(eta * cos_i - math.sqrt(k))).unit()
    refracted = trace(hit.point.sub(n.scale(EPS)), bent, depth + 1)
    mixed = reflected.scale(fresnel).add(refracted.scale(1.0 - fresnel))
    return mixed.mul(m.color)


def channel(v):
    if v <= 0:
        return 0
    if v >= 1:
        return 255
    return math.floor(math.sqrt(v) * 255.999)


def render(width, height, samples):
    eye = Vec(0.3, 2.0, -4.6)
    forward = Vec(0.2, 0.75, 1.3).sub(eye).unit()
    right = UP.cross(forward).unit()
    up = forward.cross(right)
    half_h = 0.55
    half_w = half_h * width / height
    weight = 1.0 / (samples * samples)

    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            sum = BLACK
            for sy in range(samples):
                for sx in range(samples):
                    u = (2.0 * (x + (sx + 0.5) / samples) / width - 1.0) * half_w
                    v = (1.0 - 2.0 * (y + (sy + 0.5) / samples) / height) * half_h
                    dir = forward.add(right.scale(u)).add(up.scale(v)).unit()
                    sum = sum.add(trace(eye, dir, 0))
            c = sum.scale(weight)
            row.append(str(channel(c.x)))
            row.append(str(channel(c.y)))
            row.append(str(channel(c.z)))
        rows.append(" ".join(row))
    return f"P3\n{width} {height}\n255\n" + "\n".join(rows) + "\n"


def main():
    args = sys.argv
    width = int(args[1]) if len(args) > 1 else 640
    height = int(args[2]) if len(args) > 2 else 360
    samples = int(args[3]) if len(args) > 3 else 2
    out = args[4] if len(args) > 4 else "raytrace.ppm"
    began = time.monotonic()
    image = render(width, height, samples)
    seconds = time.monotonic() - began
    with open(out, "w") as f:
        f.write(image)
    print(f"{width}x{height}, {samples * samples} samples per pixel: {seconds} s -> {out}")


main()
