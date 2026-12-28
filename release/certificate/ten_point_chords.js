// Independent fixed-point geometry for r(t) = 1 + 0.6 cos(2t).
// Input positions are exact arc fractions in millionths; output chords
// are truncated to nanounits, in lexicographic order of endpoint pairs.
const fractions = [0n, 164505n, 189813n, 331883n, 575031n, 633687n,
                   693281n, 728317n, 828480n, 900962n];
const scale = 10n ** 40n;
const panels = 524288;
const pi = 31415926535897932384626433832795028841971n;
const step = 2n * pi / BigInt(panels);
const mul = (a, b) => a * b / scale;

function rotation(t) {
    const u = mul(t, t);
    return [scale - u / 2n + mul(u, u) / 24n,
            t - mul(t, u) / 6n + mul(t, mul(u, u)) / 120n];
}
function rotate([a, b], [c, d]) {
    return [mul(a, c) - mul(b, d), mul(a, d) + mul(b, c)];
}
function point([c, s]) {
    const radius = scale + 6n * (mul(c, c) - mul(s, s)) / 10n;
    return [mul(radius, c), mul(radius, s)];
}
function integerSqrt(n) {
    if (n === 0n) return 0n;
    let z = 1n << BigInt(Math.ceil(n.toString(2).length / 2));
    for (;;) {
        const next = (z + n / z) / 2n;
        if (next >= z) return z;
        z = next;
    }
}
function distance([x, y], [u, v]) {
    return integerSqrt((x - u) ** 2n + (y - v) ** 2n);
}

const increment = rotation(step);
function* segments() {
    let direction = [scale, 0n];
    let previous = point(direction);
    for (let i = 0; i < panels; i++) {
        const next = rotate(direction, increment);
        const current = point(next);
        yield [direction, distance(previous, current)];
        direction = next;
        previous = current;
    }
}
let total = 0n;
for (const [, length] of segments()) total += length;

const points = [point([scale, 0n])];
let cumulative = 0n;
for (const [direction, length] of segments()) {
    while (points.length < fractions.length) {
        const target = fractions[points.length] * total;
        if (target > 1000000n * (cumulative + length)) break;
        const offset = step * (target - 1000000n * cumulative) / (1000000n * length);
        points.push(point(rotate(direction, rotation(offset))));
    }
    if (points.length === fractions.length) break;
    cumulative += length;
}
const chords = points.flatMap((p, i) => points.slice(i + 1).map(q =>
    Number(distance(p, q) / (scale / 1000000000n))));
console.log(JSON.stringify({frac_ppm: fractions.map(Number), chords}));
