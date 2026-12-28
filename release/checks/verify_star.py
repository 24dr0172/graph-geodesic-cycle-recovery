"""Exact checks for the eleven-point post-closure separation example.
Run with Python 3.9+ and no external packages: python3 verify_star.py
All decisions use integers. Decimal output only displays the results.
"""
from itertools import combinations
from math import isqrt
from functools import total_ordering
from collections import Counter

P = [(16,23), (1,14), (-18,28), (-21,17), (-28,16), (-12,-22),
     (-8,-22), (1,-17), (6,-19), (17,-14), (23,-3)]
n = len(P)
V = range(n)
E = list(combinations(V, 2))
T = list(combinations(V, 3))
C = [(i, (i+1)%n) for i in V]
S = 10**32

def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)

@total_ordering
class Length:
    """Sum of integer multiples of square roots of square-free integers.
    lo/S and hi/S enclose the exact number. Unresolved comparisons stop.
    """
    def __init__(self, terms):
        self.a = {r:m for r,m in terms.items() if m}
        self.lo = self.hi = 0
        for r,m in self.a.items():
            z = isqrt(r*S*S)
            w = z + int(z*z != r*S*S)
            self.lo += min(m*z, m*w)
            self.hi += max(m*z, m*w)

    def __add__(self, other):
        a = Counter(self.a)
        a.update(other.a)
        return Length(a)

    def __neg__(self):
        return Length({r:-m for r,m in self.a.items()})

    def __sub__(self, other):
        return self + (-other)

    def __abs__(self):
        return max(self, -self)

    def __eq__(self, other):
        if not isinstance(other, Length):
            return NotImplemented
        if self.a == other.a:
            return True
        require(self.hi < other.lo or other.hi < self.lo, 'overlap')
        return False

    def __lt__(self, other):
        return self != other and self.hi < other.lo

    def display(self, divisor=1):
        return f'{(self.lo+self.hi)/(2*S*divisor):.8f}'

def root(r):
    if not r:
        return Length({})
    a = 1
    for i in range(2, isqrt(r)+1):
        while r % (i*i) == 0:
            r //= i*i
            a *= i
    return Length({r:a})

zero = root(0)
def sq(i,j):
    return sum((x-y)**2 for x,y in zip(P[i],P[j]))

def bit(i,j):
    if i > j:
        i,j = j,i
    return 1 << (j*(j-1)//2 + i)

def tri(t):
    i,j,l = t
    return bit(i,j)^bit(j,l)^bit(i,l)

chain = sum(bit(i,j) for i,j in C)
c = [[root(sq(i,j)) for j in V] for i in V]
B = max(c[i][j] for i,j in C)

# Each consecutive turn about the origin is strictly between 0 and pi.
# One upward crossing of the positive x-axis implies total turn 2*pi.
require(all(y for x,y in P), 'vertex on x-axis')
require(all(P[i][0]*P[j][1] > P[i][1]*P[j][0] for i,j in C), 'angle')
require(sum(P[i][1]<0<P[j][1] for i,j in C)==1, 'winding')
require(all(len({sq(i,j) for j in V})==n for i in V), 'rank tie')
rank = [sorted(V, key=lambda j:sq(i,j)) for i in V]
def first(i,j):
    return min(rank[i].index(j),rank[j].index(i))
K = max(first(i,j) for i,j in C)
require(K==4, 'closure')

def metric(k):
    # k=0 denotes the reference polygon metric.
    d = [[None]*n for _ in V]
    for i in V:
        d[i][i] = zero
    for i,j in E:
        if (first(i,j)<=k if k else j==i+1 or (i,j)==(0,n-1)):
            d[i][j] = d[j][i] = c[i][j]
    for m in V:
        for i in V:
            for j in V:
                if d[i][m] is None or d[m][j] is None:
                    continue
                via = d[i][m]+d[m][j]
                if d[i][j] is None or via < d[i][j]:
                    d[i][j] = via
    return None if any(x is None for x in d[0]) else d

def scale(d,t):
    return max(d[i][j] for i,j in combinations(t,2))

def persistence(d):
    # Reduce triangle boundaries in filtration order over F_2. The last
    # edge of each nonzero reduced column pairs with that triangle.
    order = sorted(E,key=lambda e:scale(d,e))
    index = {bit(*e):i for i,e in enumerate(order)}
    def pivot(z):
        return max((b for b in index if z & b), key=index.get)
    basis = {}
    bars = []
    b = max(d[i][j] for i,j in C)
    death = None
    for t in sorted(T,key=lambda t:scale(d,t)):
        v = scale(d,t)
        z = tri(t)
        while z:
            p = pivot(z)
            if p not in basis:
                basis[p] = z
                u = scale(d,order[index[p]])
                if u < v:
                    bars.append((u,v))
                break
            z ^= basis[p]
        # Separately test membership of C in the triangle boundary span.
        if death is None and v >= b:
            w = chain
            while w and pivot(w) in basis:
                w ^= basis[pivot(w)]
            if not w:
                death = v
    require(death is not None and len(basis)==len(E)-n+1, 'final span')
    return bars,b,death

def twice_loss(h,b,d):
    delete = [v-u for u,v in h]
    costs = [max([d-b]+delete)]
    for j,(u,v) in enumerate(h):
        dist = max(abs(u-b),abs(v-d))
        costs.append(max([dist+dist]+delete[:j]+delete[j+1:]))
    return min(costs)

def multiple(x, a):
    return Length({r:a*m for r,m in x.a.items()})

def main():
    # Additional strict margins for the perturbation argument in the report.
    require(all(x*x+y*y < 34**2 for x,y in P), 'radii')
    require(min(P[i][0]*P[j][1]-P[i][1]*P[j][0] for i,j in C)>=83, 'det')
    require(min(multiple(c[i][rank[i][j+1]]-c[i][rank[i][j]],10000)
                for i in V for j in range(1,n-1))>root(98**2), 'rank gap')
    require(all(c[i][j]<root(27**2) for i,j in C if i!=4), 'longest edge')
    ref = metric(0)
    H,b,d = persistence(ref)
    require(H==[(b,d)] and b==B and b<d, 'reference')
    require(multiple(d-b, 100) > root(1832**2), 'reference deletion cost > 9.16')
    require(multiple(B, 100) > root(4123**2), 'post-closure entry > 41.23')
    print('Star-shaped, closure k =',K,'reference bar',b.display(),d.display())
    print('Deletion cost',(d-b).display(2))
    M,D,R = {},{},[]
    for k in range(1,n):
        A = metric(k)
        if A is None:
            print(k,'disconnected')
            continue
        bars,u,v = persistence(A)
        M[k] = max(abs(A[i][j]-ref[i][j]) for i,j in E)
        D[k] = twice_loss(bars,b,d)
        if u<v:
            R.append(k)
        diam = max(A[i][j] for i,j in E)
        print(k,'EM',M[k].display(),'ED',D[k].display(2),'bC',u.display(),
              'dC',v.display(),'diam',diam.display(),
              'bars',[(s.display(),t.display()) for s,t in bars])
        if k in (2, 3):
            ecc0 = max(A[0][j] for j in V)
            require(u - ecc0 > root(45**2), f'k={k} cone margin > 45')
            require(bars == [] and u == v, f'k={k} should have no bars and bC==dC')
            print(f'  k={k} cone check PASS: ecc(0)={ecc0.display()} < bC={u.display()}')
        if k==4:
            support = bit(3, 5) | bit(4, 5) | bit(4, 6)
            require((support & chain).bit_count() % 2 == 1, 'cocycle evaluates on C')
            odd_triangles = [t for t in T if (support & tri(t)).bit_count() % 2 == 1]
            require(min(scale(A, t) for t in odd_triangles) == scale(A, (3, 5, 10)) == v,
                    'cocycle threshold')
            require(bars == [(u, v)] and u == B, 'k=4 bar and cycle endpoints')
            require(v-u < d-b and multiple(d-v, 2) > d-b, 'k=4 deletion is cheaper')
            filling = [(0,1,2),(0,2,3),(0,3,10),(0,8,9),(0,8,10),(0,9,10),
                       (3,4,5),(3,5,10),(5,6,7),(5,7,8),(5,8,10)]
            boundary = 0
            for t in filling:
                require(scale(A, t) <= v, 'k=4 filling triangle')
                boundary ^= tri(t)
            require(boundary == chain, 'k=4 filling boundary')
            require(multiple(v-u,10)>diam+root(10**2),'10% threshold')
        if k==5:
            fill = [(0,1,10),(1,2,3),(1,3,4),(1,4,5),(1,5,10),
                    (5,6,7),(5,7,10),(7,8,10),(8,9,10)]
            z = chain
            for t in fill:
                require(scale(A,t)<=B, 'missing triangle')
                require(all(A[i][j]<root(41**2) for i,j in combinations(t,2)
                            if (i,j)!=(4,5)), 'filling margin')
                z ^= tri(t)
            require(z==0 and u==v==B, 'filling')
            require(len(bars) == 2, 'two bars at k=5')
            (u1, v1), (u2, v2) = bars
            quadrilateral = [(2, 7), (7, 10), (1, 10), (1, 2)]
            require(max(scale(A, e) for e in quadrilateral) == A[2][7] == u2, 'entry of q')
            incident = [t for t in T if 2 in t and 7 in t]
            require(min(scale(A, t) for t in incident) == v2, 'first triangle on edge 2,7')
            boundary = 0
            for t in [(0,1,2), (0,1,10), (0,2,10), (2,7,10)]:
                require(scale(A, t) <= v2, 'triangle in q filling')
                boundary ^= tri(t)
            require(boundary == sum(bit(*e) for e in quadrilateral), 'boundary equals q')
            require(v1 < B and d - v1 > root(19**2), 'earlier bar death margin')
            require(multiple(u2-B, 10) > root(76**2), 'later bar starts > 7.6 past entry')
            require(multiple(v1-u1, 100) < root(174**2), 'earlier bar deletion below 0.87')
            require(multiple(D[k], 100) < root(1634**2), 'diagram loss at k=5 below 8.17')
            require(D[k]+root(2**2)<d-b, 'off-diagonal match and gap')
        if k != 4 and k != 5:
            require(not bars, 'only k=4 and k=5 have nonempty diagrams')
        if k != 5:
            require(D[k]==d-b,'plateau')
    require(list(M)==list(range(2,n)) and R==[4], 'recovery set')
    require([i for i in M if M[i]==min(M.values())]==[4], 'metric selection')
    require([i for i in D if D[i]==min(D.values())]==[5], 'diagram selection')
    require(all(M[k]>M[4]+root(15**2) for k in M if k!=4), 'metric gap')
    print('PASS. Only k=4 recovers and minimizes EM. Only k=5 minimizes ED.')

if __name__ == '__main__':
    main()
