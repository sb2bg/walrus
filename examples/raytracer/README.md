# Ray tracer

![The rendered scene](render.png)

A small Whitted-style ray tracer:

- spheres on a checkered floor
- two lights with hard shadows
- Blinn-Phong highlights
- mirrors
- a glass sphere that both refracts and reflects, using Schlick's Fresnel approximation
- anti-aliasing with a grid of samples per pixel

It writes the image as a plain-text PPM.

```bash
walrus examples/raytracer/main.walrus [width] [height] [samples] [out.ppm]
```

`samples` counts samples per side, so the default of 2 traces a 2x2 grid in
every pixel. The defaults are 640x360 with 2 samples, written to
`raytrace.ppm`. Most image viewers open PPM. To convert it to PNG, run
`magick raytrace.ppm raytrace.png`, or with Pillow
`python3 -c "from PIL import Image; Image.open('raytrace.ppm').save('raytrace.png')"`.

## The same program in other languages

`raytracer.py`, `raytracer.js` and `raytracer.lua` are line-for-line ports
that take the same arguments:

```bash
python3 examples/raytracer/raytracer.py 640 360 2 py.ppm
```

```bash
node examples/raytracer/raytracer.js 640 360 2 js.ppm
```

```bash
lua examples/raytracer/raytracer.lua 640 360 2 lua.ppm
```

The numbers only pass through `+`, `-`, `*`, `/`, `sqrt` and `floor`, which
IEEE 754 defines exactly. That makes all four programs write byte-identical
images, and you can check it with `md5sum *.ppm`.

The workload is heavy on objects. Every vector operation allocates a new
`Vec`, and every intersection test is a method call through a list of spheres.
That exercises field access, method calls, allocation and the garbage
collector more than raw arithmetic.

## Timings

These are timings for the default 640x360 image with 4 samples per pixel, about
920,000 primary rays. Each figure is the best of three runs on one Linux x86-64
machine, timing only the render.

| Runtime | Time | Relative to Walrus |
| --- | ---: | ---: |
| Node.js 22 (V8) | 0.84 s | 15.6x faster |
| LuaJIT 2.1 | 9.1 s | 1.4x faster |
| **Walrus** | **13.1 s** | 1x |
| Python 3.13 | 28.1 s | 2.1x slower |
| Lua 5.4 | 29.9 s | 2.3x slower |

Walrus runs this with its default JIT. The hot functions are compiled to
machine code, with inlined field reads and writes, direct native-to-native
calls and type speculation on field reads. It stays at about 40 MB of memory
throughout. V8's lead comes mostly from escape analysis and inline object
allocation, which remove nearly all of the short-lived `Vec`s that Walrus
still allocates on its heap.
