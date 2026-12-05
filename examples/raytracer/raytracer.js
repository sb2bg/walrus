// The ray tracer in main.walrus, line for line, for comparison.
//
//     node raytracer.js [width] [height] [samples] [out.ppm]

"use strict";
const fs = require("fs");

class Vec {
    constructor(x, y, z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }
    add(o) { return new Vec(this.x + o.x, this.y + o.y, this.z + o.z); }
    sub(o) { return new Vec(this.x - o.x, this.y - o.y, this.z - o.z); }
    scale(s) { return new Vec(this.x * s, this.y * s, this.z * s); }
    mul(o) { return new Vec(this.x * o.x, this.y * o.y, this.z * o.z); }
    dot(o) { return this.x * o.x + this.y * o.y + this.z * o.z; }
    cross(o) {
        return new Vec(
            this.y * o.z - this.z * o.y,
            this.z * o.x - this.x * o.z,
            this.x * o.y - this.y * o.x
        );
    }
    length() { return Math.sqrt(this.dot(this)); }
    unit() { return this.scale(1.0 / this.length()); }
    reflect(n) { return this.sub(n.scale(2.0 * this.dot(n))); }
}

class Material {
    constructor(color, diffuse, specular, shine, mirror, ior) {
        this.color = color;
        this.diffuse = diffuse;
        this.specular = specular;
        this.shine = shine;
        this.mirror = mirror;
        this.ior = ior;
    }
}

class Sphere {
    constructor(center, radius, material) {
        this.center = center;
        this.radius = radius;
        this.r2 = radius * radius;
        this.material = material;
    }
    hit(origin, dir) {
        const oc = origin.sub(this.center);
        const b = oc.dot(dir);
        const disc = b * b - (oc.dot(oc) - this.r2);
        if (disc < 0) return -1.0;
        const root = Math.sqrt(disc);
        let t = -b - root;
        if (t > EPS) return t;
        t = -b + root;
        if (t > EPS) return t;
        return -1.0;
    }
}

class Hit {
    constructor(t, point, normal, material) {
        this.t = t;
        this.point = point;
        this.normal = normal;
        this.material = material;
    }
}

class Light {
    constructor(position, color) {
        this.position = position;
        this.color = color;
    }
}

const EPS = 0.0001;
const MAX_DEPTH = 6;
const AMBIENT = 0.08;
const BLACK = new Vec(0.0, 0.0, 0.0);
const UP = new Vec(0.0, 1.0, 0.0);

const CHECK_LIGHT = new Material(new Vec(0.9, 0.9, 0.86), 0.9, 0.1, 3, 0.12, 0.0);
const CHECK_DARK = new Material(new Vec(0.12, 0.14, 0.18), 0.9, 0.1, 3, 0.12, 0.0);

const SPHERES = [
    new Sphere(new Vec(-2.0, 1.25, 2.2), 1.25, new Material(new Vec(0.95, 0.95, 0.95), 0.05, 0.9, 7, 0.9, 0.0)),
    new Sphere(new Vec(0.35, 0.85, -0.1), 0.85, new Material(new Vec(0.97, 1.0, 0.98), 0.0, 0.9, 8, 0.0, 1.5)),
    new Sphere(new Vec(2.4, 0.75, 1.9), 0.75, new Material(new Vec(0.85, 0.22, 0.16), 0.85, 0.5, 5, 0.08, 0.0)),
    new Sphere(new Vec(0.4, 0.45, 3.4), 0.45, new Material(new Vec(0.95, 0.7, 0.2), 0.6, 0.8, 6, 0.45, 0.0)),
];

const RING = [
    [1.0, 0.25, 0.3], [1.0, 0.6, 0.15], [0.95, 0.9, 0.2], [0.35, 0.85, 0.3],
    [0.2, 0.75, 0.9], [0.3, 0.4, 1.0], [0.65, 0.35, 0.95], [0.95, 0.4, 0.75],
];
const RING_XZ = [
    [3.6, 0.0], [2.55, 2.55], [0.0, 3.6], [-2.55, 2.55],
    [-3.6, 0.0], [-2.55, -2.55], [0.0, -3.6], [2.55, -2.55],
];
for (let i = 0; i < 8; i++) {
    const c = RING[i];
    const xz = RING_XZ[i];
    const material = new Material(new Vec(c[0], c[1], c[2]), 0.8, 0.6, 5, 0.2, 0.0);
    SPHERES.push(new Sphere(new Vec(xz[0] * 0.9 + 0.2, 0.3, xz[1] * 0.9 + 1.4), 0.3, material));
}

const LIGHTS = [
    new Light(new Vec(-4.0, 7.0, -3.0), new Vec(0.85, 0.8, 0.75)),
    new Light(new Vec(5.0, 4.0, -1.5), new Vec(0.35, 0.4, 0.5)),
];

function nearest(origin, dir) {
    let bestT = Infinity;
    let best = null;
    for (const sphere of SPHERES) {
        const t = sphere.hit(origin, dir);
        if (t > 0 && t < bestT) {
            bestT = t;
            best = sphere;
        }
    }
    let floorT = -1.0;
    if (dir.y < 0) floorT = -origin.y / dir.y;
    if (floorT > EPS && floorT < bestT) {
        const point = origin.add(dir.scale(floorT));
        const squares = Math.floor(point.x) + Math.floor(point.z);
        let material = CHECK_DARK;
        if (squares - 2 * Math.floor(squares / 2) === 0) material = CHECK_LIGHT;
        return new Hit(floorT, point, UP, material);
    }
    if (best === null) return null;
    const point = origin.add(dir.scale(bestT));
    const normal = point.sub(best.center).scale(1.0 / best.radius);
    return new Hit(bestT, point, normal, best.material);
}

function shadowed(origin, dir, dist) {
    for (const sphere of SPHERES) {
        const t = sphere.hit(origin, dir);
        if (t > 0 && t < dist) return true;
    }
    return false;
}

function sky(dir) {
    let t = dir.y;
    if (t < 0) t = 0.0;
    return new Vec(0.85 - 0.65 * t, 0.9 - 0.5 * t, 1.0 - 0.15 * t);
}

function trace(origin, dir, depth) {
    const hit = nearest(origin, dir);
    if (hit === null) return sky(dir);
    const m = hit.material;
    if (m.ior > 0) return glass(hit, dir, depth);
    const p = hit.point;
    const n = hit.normal;
    const lifted = p.add(n.scale(EPS));
    let color = m.color.scale(AMBIENT);
    for (const light of LIGHTS) {
        const toLight = light.position.sub(p);
        const dist = toLight.length();
        const l = toLight.scale(1.0 / dist);
        const ndl = n.dot(l);
        if (ndl > 0 && !shadowed(lifted, l, dist)) {
            color = color.add(m.color.mul(light.color).scale(m.diffuse * ndl));
            const nh = n.dot(l.sub(dir).unit());
            if (nh > 0) {
                let spec = nh;
                for (let k = 0; k < m.shine; k++) spec = spec * spec;
                color = color.add(light.color.scale(m.specular * spec));
            }
        }
    }
    if (m.mirror > 0 && depth < MAX_DEPTH) {
        const bounce = trace(lifted, dir.reflect(n), depth + 1);
        color = color.scale(1.0 - m.mirror).add(bounce.scale(m.mirror));
    }
    return color;
}

function glass(hit, dir, depth) {
    if (depth >= MAX_DEPTH) return BLACK;
    const m = hit.material;
    let n = hit.normal;
    let cosI = -dir.dot(n);
    let eta = 1.0 / m.ior;
    if (cosI < 0) {
        cosI = -cosI;
        n = n.scale(-1.0);
        eta = m.ior;
    }
    let r0 = (1.0 - m.ior) / (1.0 + m.ior);
    r0 = r0 * r0;
    const x = 1.0 - cosI;
    const fresnel = r0 + (1.0 - r0) * x * x * x * x * x;
    const reflected = trace(hit.point.add(n.scale(EPS)), dir.reflect(n), depth + 1);
    const k = 1.0 - eta * eta * (1.0 - cosI * cosI);
    if (k < 0) return reflected;
    const bent = dir.scale(eta).add(n.scale(eta * cosI - Math.sqrt(k))).unit();
    const refracted = trace(hit.point.sub(n.scale(EPS)), bent, depth + 1);
    const mixed = reflected.scale(fresnel).add(refracted.scale(1.0 - fresnel));
    return mixed.mul(m.color);
}

function channel(v) {
    if (v <= 0) return 0;
    if (v >= 1) return 255;
    return Math.floor(Math.sqrt(v) * 255.999);
}

function render(width, height, samples) {
    const eye = new Vec(0.3, 2.0, -4.6);
    const forward = new Vec(0.2, 0.75, 1.3).sub(eye).unit();
    const right = UP.cross(forward).unit();
    const up = forward.cross(right);
    const halfH = 0.55;
    const halfW = halfH * width / height;
    const weight = 1.0 / (samples * samples);

    const rows = [];
    for (let y = 0; y < height; y++) {
        const row = [];
        for (let x = 0; x < width; x++) {
            let sum = BLACK;
            for (let sy = 0; sy < samples; sy++) {
                for (let sx = 0; sx < samples; sx++) {
                    const u = (2.0 * (x + (sx + 0.5) / samples) / width - 1.0) * halfW;
                    const v = (1.0 - 2.0 * (y + (sy + 0.5) / samples) / height) * halfH;
                    const dir = forward.add(right.scale(u)).add(up.scale(v)).unit();
                    sum = sum.add(trace(eye, dir, 0));
                }
            }
            const c = sum.scale(weight);
            row.push(channel(c.x), channel(c.y), channel(c.z));
        }
        rows.push(row.join(" "));
    }
    return `P3\n${width} ${height}\n255\n` + rows.join("\n") + "\n";
}

const args = process.argv.slice(1);
const width = args.length > 1 ? parseInt(args[1], 10) : 640;
const height = args.length > 2 ? parseInt(args[2], 10) : 360;
const samples = args.length > 3 ? parseInt(args[3], 10) : 2;
const out = args.length > 4 ? args[4] : "raytrace.ppm";
const began = performance.now();
const image = render(width, height, samples);
const seconds = (performance.now() - began) / 1000;
fs.writeFileSync(out, image);
console.log(`${width}x${height}, ${samples * samples} samples per pixel: ${seconds} s -> ${out}`);
