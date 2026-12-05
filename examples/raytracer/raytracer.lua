-- The ray tracer in main.walrus, line for line, for comparison. Runs on
-- Lua 5.4 and LuaJIT.
--
--     lua raytracer.lua [width] [height] [samples] [out.ppm]

local sqrt, floor = math.sqrt, math.floor

local Vec = {}
Vec.__index = Vec

local function vec(x, y, z)
    return setmetatable({ x = x, y = y, z = z }, Vec)
end

function Vec:add(o) return vec(self.x + o.x, self.y + o.y, self.z + o.z) end
function Vec:sub(o) return vec(self.x - o.x, self.y - o.y, self.z - o.z) end
function Vec:scale(s) return vec(self.x * s, self.y * s, self.z * s) end
function Vec:mul(o) return vec(self.x * o.x, self.y * o.y, self.z * o.z) end
function Vec:dot(o) return self.x * o.x + self.y * o.y + self.z * o.z end
function Vec:cross(o)
    return vec(
        self.y * o.z - self.z * o.y,
        self.z * o.x - self.x * o.z,
        self.x * o.y - self.y * o.x
    )
end
function Vec:length() return sqrt(self:dot(self)) end
function Vec:unit() return self:scale(1.0 / self:length()) end
function Vec:reflect(n) return self:sub(n:scale(2.0 * self:dot(n))) end

local function material(color, diffuse, specular, shine, mirror, ior)
    return { color = color, diffuse = diffuse, specular = specular, shine = shine, mirror = mirror, ior = ior }
end

local EPS = 0.0001
local MAX_DEPTH = 6
local AMBIENT = 0.08
local BLACK = vec(0.0, 0.0, 0.0)
local UP = vec(0.0, 1.0, 0.0)

local Sphere = {}
Sphere.__index = Sphere

local function sphere(center, radius, mat)
    return setmetatable({ center = center, radius = radius, r2 = radius * radius, material = mat }, Sphere)
end

function Sphere:hit(origin, dir)
    local oc = origin:sub(self.center)
    local b = oc:dot(dir)
    local disc = b * b - (oc:dot(oc) - self.r2)
    if disc < 0 then return -1.0 end
    local root = sqrt(disc)
    local t = -b - root
    if t > EPS then return t end
    t = -b + root
    if t > EPS then return t end
    return -1.0
end

local CHECK_LIGHT = material(vec(0.9, 0.9, 0.86), 0.9, 0.1, 3, 0.12, 0.0)
local CHECK_DARK = material(vec(0.12, 0.14, 0.18), 0.9, 0.1, 3, 0.12, 0.0)

local SPHERES = {
    sphere(vec(-2.0, 1.25, 2.2), 1.25, material(vec(0.95, 0.95, 0.95), 0.05, 0.9, 7, 0.9, 0.0)),
    sphere(vec(0.35, 0.85, -0.1), 0.85, material(vec(0.97, 1.0, 0.98), 0.0, 0.9, 8, 0.0, 1.5)),
    sphere(vec(2.4, 0.75, 1.9), 0.75, material(vec(0.85, 0.22, 0.16), 0.85, 0.5, 5, 0.08, 0.0)),
    sphere(vec(0.4, 0.45, 3.4), 0.45, material(vec(0.95, 0.7, 0.2), 0.6, 0.8, 6, 0.45, 0.0)),
}

local RING = {
    { 1.0, 0.25, 0.3 }, { 1.0, 0.6, 0.15 }, { 0.95, 0.9, 0.2 }, { 0.35, 0.85, 0.3 },
    { 0.2, 0.75, 0.9 }, { 0.3, 0.4, 1.0 }, { 0.65, 0.35, 0.95 }, { 0.95, 0.4, 0.75 },
}
local RING_XZ = {
    { 3.6, 0.0 }, { 2.55, 2.55 }, { 0.0, 3.6 }, { -2.55, 2.55 },
    { -3.6, 0.0 }, { -2.55, -2.55 }, { 0.0, -3.6 }, { 2.55, -2.55 },
}
for i = 1, 8 do
    local c = RING[i]
    local xz = RING_XZ[i]
    local mat = material(vec(c[1], c[2], c[3]), 0.8, 0.6, 5, 0.2, 0.0)
    SPHERES[#SPHERES + 1] = sphere(vec(xz[1] * 0.9 + 0.2, 0.3, xz[2] * 0.9 + 1.4), 0.3, mat)
end

local LIGHTS = {
    { position = vec(-4.0, 7.0, -3.0), color = vec(0.85, 0.8, 0.75) },
    { position = vec(5.0, 4.0, -1.5), color = vec(0.35, 0.4, 0.5) },
}

local function nearest(origin, dir)
    local best_t = math.huge
    local best = nil
    for _, s in ipairs(SPHERES) do
        local t = s:hit(origin, dir)
        if t > 0 and t < best_t then
            best_t = t
            best = s
        end
    end
    local floor_t = -1.0
    if dir.y < 0 then floor_t = -origin.y / dir.y end
    if floor_t > EPS and floor_t < best_t then
        local point = origin:add(dir:scale(floor_t))
        local squares = floor(point.x) + floor(point.z)
        local mat = CHECK_DARK
        if squares - 2 * floor(squares / 2) == 0 then mat = CHECK_LIGHT end
        return { t = floor_t, point = point, normal = UP, material = mat }
    end
    if best == nil then return nil end
    local point = origin:add(dir:scale(best_t))
    local normal = point:sub(best.center):scale(1.0 / best.radius)
    return { t = best_t, point = point, normal = normal, material = best.material }
end

local function shadowed(origin, dir, dist)
    for _, s in ipairs(SPHERES) do
        local t = s:hit(origin, dir)
        if t > 0 and t < dist then return true end
    end
    return false
end

local function sky(dir)
    local t = dir.y
    if t < 0 then t = 0.0 end
    return vec(0.85 - 0.65 * t, 0.9 - 0.5 * t, 1.0 - 0.15 * t)
end

local glass

local function trace(origin, dir, depth)
    local hit = nearest(origin, dir)
    if hit == nil then return sky(dir) end
    local m = hit.material
    if m.ior > 0 then return glass(hit, dir, depth) end
    local p = hit.point
    local n = hit.normal
    local lifted = p:add(n:scale(EPS))
    local color = m.color:scale(AMBIENT)
    for _, light in ipairs(LIGHTS) do
        local to_light = light.position:sub(p)
        local dist = to_light:length()
        local l = to_light:scale(1.0 / dist)
        local ndl = n:dot(l)
        if ndl > 0 and not shadowed(lifted, l, dist) then
            color = color:add(m.color:mul(light.color):scale(m.diffuse * ndl))
            local nh = n:dot(l:sub(dir):unit())
            if nh > 0 then
                local spec = nh
                for _ = 1, m.shine do spec = spec * spec end
                color = color:add(light.color:scale(m.specular * spec))
            end
        end
    end
    if m.mirror > 0 and depth < MAX_DEPTH then
        local bounce = trace(lifted, dir:reflect(n), depth + 1)
        color = color:scale(1.0 - m.mirror):add(bounce:scale(m.mirror))
    end
    return color
end

glass = function(hit, dir, depth)
    if depth >= MAX_DEPTH then return BLACK end
    local m = hit.material
    local n = hit.normal
    local cos_i = -dir:dot(n)
    local eta = 1.0 / m.ior
    if cos_i < 0 then
        cos_i = -cos_i
        n = n:scale(-1.0)
        eta = m.ior
    end
    local r0 = (1.0 - m.ior) / (1.0 + m.ior)
    r0 = r0 * r0
    local x = 1.0 - cos_i
    local fresnel = r0 + (1.0 - r0) * x * x * x * x * x
    local reflected = trace(hit.point:add(n:scale(EPS)), dir:reflect(n), depth + 1)
    local k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    if k < 0 then return reflected end
    local bent = dir:scale(eta):add(n:scale(eta * cos_i - sqrt(k))):unit()
    local refracted = trace(hit.point:sub(n:scale(EPS)), bent, depth + 1)
    local mixed = reflected:scale(fresnel):add(refracted:scale(1.0 - fresnel))
    return mixed:mul(m.color)
end

local function channel(v)
    if v <= 0 then return 0 end
    if v >= 1 then return 255 end
    return floor(sqrt(v) * 255.999)
end

local function render(width, height, samples)
    local eye = vec(0.3, 2.0, -4.6)
    local forward = vec(0.2, 0.75, 1.3):sub(eye):unit()
    local right = UP:cross(forward):unit()
    local up = forward:cross(right)
    local half_h = 0.55
    local half_w = half_h * width / height
    local weight = 1.0 / (samples * samples)

    local rows = {}
    for y = 0, height - 1 do
        local row = {}
        for x = 0, width - 1 do
            local sum = BLACK
            for sy = 0, samples - 1 do
                for sx = 0, samples - 1 do
                    local u = (2.0 * (x + (sx + 0.5) / samples) / width - 1.0) * half_w
                    local v = (1.0 - 2.0 * (y + (sy + 0.5) / samples) / height) * half_h
                    local dir = forward:add(right:scale(u)):add(up:scale(v)):unit()
                    sum = sum:add(trace(eye, dir, 0))
                end
            end
            local c = sum:scale(weight)
            row[#row + 1] = string.format("%d %d %d", channel(c.x), channel(c.y), channel(c.z))
        end
        rows[#rows + 1] = table.concat(row, " ")
    end
    return string.format("P3\n%d %d\n255\n", width, height) .. table.concat(rows, "\n") .. "\n"
end

local width = tonumber(arg[1]) or 640
local height = tonumber(arg[2]) or 360
local samples = tonumber(arg[3]) or 2
local out = arg[4] or "raytrace.ppm"
local began = os.clock()
local image = render(width, height, samples)
local seconds = os.clock() - began
local f = assert(io.open(out, "w"))
f:write(image)
f:close()
print(string.format("%dx%d, %d samples per pixel: %s s -> %s", width, height, samples * samples, seconds, out))
