"""Finite checks for A Rational Filling of the Round Circle Below the Area
of the Hemisphere. Run with Python 3 and mpmath.

Sections 1-5: exact arithmetic at rational frames and on finite chains.
Sections 3 and 6: numerical quadrature and differentiation, followed by
an exact comparison of the upper bound with -181/500. Uniform estimates
and passage from prescribed planes to finite chains are proved in the text.
"""

from collections import defaultdict
from fractions import Fraction as Q
from random import Random
from time import perf_counter

import mpmath as mp


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


class C:
    """Gaussian rationals."""
    __slots__ = ("x", "y")

    def __init__(self, x=0, y=0):
        self.x = x if isinstance(x, Q) else Q(x)
        self.y = y if isinstance(y, Q) else Q(y)

    def __eq__(self, w):
        w = as_c(w)
        return self.x == w.x and self.y == w.y

    def __add__(self, w):
        if not isinstance(w, C):
            return C(self.x+w, self.y)
        return C(self.x+w.x, self.y+w.y)

    __radd__ = __add__

    def __neg__(self):
        return C(-self.x, -self.y)

    def __sub__(self, w):
        return self + (-as_c(w))

    def __rsub__(self, w):
        return as_c(w) + (-self)

    def __mul__(self, w):
        if not isinstance(w, C):
            return C(self.x*w, self.y*w)
        return C(self.x*w.x-self.y*w.y, self.x*w.y+self.y*w.x)

    __rmul__ = __mul__

    def __truediv__(self, w):
        if not isinstance(w, C):
            return C(self.x/w, self.y/w)
        a, norm = self*w.conj(), w.sq()
        return C(a.x/norm, a.y/norm)

    def __rtruediv__(self, w):
        return as_c(w)/self

    def sq(self):
        return self.x*self.x+self.y*self.y

    def conj(self):
        return C(self.x, -self.y)


def as_c(a):
    return a if isinstance(a, C) else C(a)


I = C(0, 1)


def unit(j, k):
    return C(k, j)/C(k, -j)


def derivative_row(r, zeta, u, k, kp, e, xi):
    # w=r (real), xi=dw/(1+r^2), z=e*k*u. Use the radial derivative
    # and the angular connection on this phase, without dividing by k.
    r2 = r*r
    p = 1+r2
    eta = zeta*zeta
    T = 1-r2*r2
    h = eta-r2
    z = e*k*u
    dw = p*xi
    dz = r*(xi-xi.conj())*z + e*kp*u*(xi+r2*xi.conj())
    if k:
        omega = 2*r2/p + r*(1-r2)*kp/(p*k)
        require(dz == e*u*(kp*dw.x + I*k*omega*dw.y/r), "phase derivative")
    H = z*h
    dH = dz*h-2*r*z*dw.conj()
    den = 1-r*H
    F = (r+H)/den
    dF = (dw+dH+F*(dw.conj()*H+r*dH))/den
    # Differentiate the arcsine argument in f=asin(2 Re(zeta F)/(1+|F|^2)).
    arg = 2*(zeta*F).x/(1+F.sq())
    da = (2*(zeta*dF).x-2*arg*(F.conj()*dF).x)/(1+F.sq())
    require(1-arg*arg > 0, "profile singularity")
    s = h/(1-eta*r2)
    q = 1-2*r*(1+s)*H/(1-r2)-s*H*H
    a = 2*r*p
    b = a*k-T*kp
    L = xi-e*b*u*xi.conj()
    require(r2*h-T == -s.conj()*h, "cutoff decomposition")
    require((1-eta*F*F)*den*den == (1-eta*r2)*q, "phase factorization")
    col1, col2 = 1-e*b*u, I+I*e*b*u
    require((col1.conj()*col2).y == 1-(e*b)**2, "area determinant")
    inside = L + e*kp*u*h*(xi-s.conj()*xi.conj()) + H*H*xi.conj()
    raw_direction = zeta*(1-eta*r2).conj()*q.conj()
    # df/2 = Re(raw_direction*inside)/(|raw_direction|(1+|H|^2)).
    num = (raw_direction*inside).x
    require(da*da*raw_direction.sq()*(1+H.sq())**2 ==
            4*num*num*(1-arg*arg), "squared differential")
    require(da*num >= 0 and (num == 0) == (da == 0), "differential sign")
    require(s.sq() == 1 and h*(1+r2*s) == T*s, "frame h")
    require(raw_direction.sq() > 0, "normalization")
    row = zeta*(1-eta*r2).conj()
    require(row*row/row.sq() == s, "gradient angle")
    require(row.conj()-s.conj()*row == 0, "aligned term")
    require((r*(1+s)*h/(1-r2)).sq() <= 4, "phase bound")
    require(T*T <= 4*h.sq(), "rough T bound")
    Z = (1-r2)/p
    U2 = Z*Z+(1-Z*Z)*row.x*row.x/row.sq()
    require(U2*h.sq() == (1-r2)**2, "height integral")
    v = row*h/p
    require(v.sq()+4*r2*v.x*v.x/9 <= row.sq(), "strict vertical ellipse")
    # Compare the residual without the k' term to a negative square.
    require((s*H*H).x-H.sq() == -2*(row*H).y**2/row.sq(),
            "horizontal slack")


def samples():
    rng = Random(181943)
    n = 0
    for j in range(1, 11):
        for m in range(1, 7):
            for w in [C(1), I, -I, C(-1), unit(3, 5), unit(-5, 3)]:
                for xi in (C(1), I, C(Q(2, 7), Q(-5, 11))):
                    r = Q(2**j - 1, 2**j)
                    u = unit(rng.randrange(-15, 16), 11)
                    k = Q(rng.randrange(1, 9), 8)
                    kp = -Q(rng.randrange(0, 100), m)
                    derivative_row(r, w, u, k, kp, Q(1, 2**(j+10)), xi)
                    n += 1
    return n


def check_transport():
    # Arbitrary rational jets of G(Z) and directional height t.
    for j in range(1, 16):
        Z = Q(j, 16)
        for m in range(-12, 13):
            t = Q(m, 16)
            if Z*Z+t*t > 1:
                continue
            u = Z*Z+t*t
            for g, gp in ((Q(3, 5), -2), (Q(1, 90), Q(2, 9)), (1, 0)):
                p = Z*Z*gp+Z*g
                Xq = (gp*t*t-g*Z)/u
                require(Xq == gp-p/u, "transport identity")
                require(2*Z*t+2*t*(-Z) == 0, "great circle invariant")


def check_phases():
    # Labels in turns. Incoming ell goes to ell+nearest((m-n)*turn) modulo N.
    # At a jump the sum of oriented joining intervals is a signed full circle.
    count = 0
    for N in (1, 2, 3, 7, 16, 37):
        for m in range(-11, 12):
            for n in range(-8, 9):
                d = m-n
                for ell in range(N):
                    require((ell+d+n) % N == (ell+m) % N, "matching after one turn")
                if d:
                    sign = 1 if d > 0 else -1
                    for J in (0, abs(d)-1):
                        u = Q(2*J+1, 2*abs(d))
                        left = sign*J
                        right = left+sign
                        adj = [((ell+left) % N, (ell+right) % N) for ell in range(N)]
                        require(len(set(a for a, b in adj)) == N, "all intervals")
                        require(all((b-a-sign) % N == 0 for a, b in adj), "orientation")
                        require(left-d*u == -Q(sign, 2) and
                                right-d*u == Q(sign, 2), "width")
                count += 1
    return count


def john_product(rows):
    """Maximum product of squared semiaxes for a finite symmetric row set.

    The rows give constraints a*A+b*B <= 1. Reflection symmetry permits a
    diagonal shape matrix (deleting the off-diagonal increases determinant).
    With t=A/B, maximize t/max(a*t+b)^2 on the upper envelope of these lines.
    On a single piece the maximum is at b/a or a finite endpoint.
    """
    envelope = []
    for a, b in sorted(set(rows)):
        if envelope and envelope[-1][0] == a:
            envelope.pop()  # new intercept is larger
        start = Q(0)
        while envelope:
            c, d, left = envelope[-1]
            start = (d-b)/(a-c)
            if start > left:
                break
            envelope.pop()
        envelope.append((a, b, start if envelope else Q(0)))
    best = Q(0)
    for i, (a, b, left) in enumerate(envelope):
        right = envelope[i+1][2] if i+1 < len(envelope) else None
        t = max(left, b/a) if a else right
        if right is not None:
            t = min(t, right)
        if t:
            B = 1/(a*t+b)
            if t*B*B > best:
                best, A_opt, B_opt = t*B*B, t*B, B
    require(best > 0 and all(a*A_opt+b*B_opt <= 1 for a, b in rows),
            "feasibility of finite John ellipse")
    return best


def check_ellipses():
    # Each row comes with its reflections. Optimizing over these finitely
    # many rows does not compute the John ellipse for the continuum.
    for j in range(25):
        r = Q(j, 25)
        a2 = 1+4*r*r/9
        rows = []
        for m in range(65):
            theta = unit(m, 64)
            v = theta*theta*theta*(1-r*r)/(1+r*r*theta*theta)
            D, x = (1+r*r*theta*theta).sq(), theta.x
            require((1-v.sq())*D == 4*r*r*x*x, "vertical modulus")
            require(v.x*D == (1-r*r)*x*(4*x*x-3+r*r), "vertical component")
            require(a2*v.x**2 + v.y**2 <= 1, "inscribed ellipse")
            rows.append((v.x**2, v.y**2))
        product = john_product(rows)
        require(product == 1 if j == 0 else product > a2, "finite John comparison")
    require(36*13 < 22**2, "6*sqrt(13)-18 < 4")


def add_arc(events, start, end, weight):
    """Signed interval on R/Z, split at every integer in the lift."""
    if end < start:
        start, end, weight = end, start, -weight
    while start < end:
        base = start // 1
        stop = min(end, base+1)
        events[start-base] += weight
        events[stop-base] -= weight
        start = stop


def check_chain(N, slopes):
    """Assemble oriented edge currents in turns, including the disk edges."""
    w = Q(1, N)
    require(slopes[0] == 0, "constant phase at center")
    rim = Q(0)
    for i, m in enumerate(slopes):
        seam = defaultdict(Q)
        for ell in range(N):
            seam[Q(ell, N)] += w
            seam[Q(ell+m, N) % 1] -= w
            if i == len(slopes)-1:  # the phase collapses at the rim
                rim += w
        require(not any(seam.values()), "angular seam")
    require(rim == 1, "rim current")

    disks = 0
    for m, n in zip(slopes, slopes[1:]):
        d = m-n
        jumps = [Q(2*t+1, 2*abs(d)) for t in range(abs(d))]
        cuts = [Q(0)] + jumps + [Q(1)]
        vertical = {v: defaultdict(Q) for v in cuts}
        for lo, hi in zip(cuts, cuts[1:]):
            shift = (d*(lo+hi)/2 + Q(1, 2)) // 1
            # An affine arc on this interval is specified by its slope
            # and initial phase. Give the strips orientation ds wedge dv.
            edges = defaultdict(Q)
            for ell in range(N):
                for idx, num, sign in ((ell, m, 1), (ell, n, -1),
                                       (ell, m, -1), (ell+shift, n, 1)):
                    edges[Q(num, N), ((idx+num*lo)/N) % 1] += sign*w
                for v, wt in ((lo, w), (hi, -w)):
                    start, end = (ell+m*v)/N, (ell+shift+n*v)/N
                    require(abs(end-start) <= w/2, "strip half-width")
                    add_arc(vertical[v], start, end, wt)
            require(not any(edges.values()), "horizontal arcs")
        require(not vertical[0] and not vertical[1], "end intervals")
        for v in jumps:
            sigma = 1 if d > 0 else -1
            changes = vertical[v]
            require({x: k for x, k in changes.items() if k} ==
                    {0: sigma*w, 1: -sigma*w}, "signed vertical circle")
            add_arc(changes, Q(0), Q(1), -sigma*w)
            require(not any(changes.values()), "disk boundary")
            disks += 1
    require(disks == sum(abs(m-n) for m, n in zip(slopes, slopes[1:])),
            "disk count")
    for m in range(N, 4*N+2):
        a, b = divmod(m, N)
        require(a*N+b == m and a*(N-Q(1, 1000))+b < m, "multiplicity")
    return disks


def check_chains():
    cases = [(1, [0, 4, -9, 0]), (5, [0, 3, -4, 7, 2]),
             (7, [0, -5, 11, -13, 0]), (12, [0, 5, 5, -9, 17, 4]),
             (2, [0, 32, -27, 18, -5, -5])]
    return sum(check_chain(N, slopes) for N, slopes in cases)


def K(v):
    return v**3 * (10-15*v+6*v*v)


def Kp(v):
    return 30*v*v*(1-v)**2


def Kpp(v):
    return 60*v*(1-v)*(1-2*v)


def gauss_rule(n):
    """Return a reusable Gauss-Legendre rule on an arbitrary interval."""
    x, w = mp.gauss_quadrature(n, "legendre")
    pairs = [((a+1)/2, b/2) for a, b in zip(x, w)]

    def integrate(f, start, end):
        width = end-start
        return width*mp.fsum(wt*f(start+width*t) for t, wt in pairs)

    return integrate


def height(y):
    return y*(2-y)/(1+(1-y)**2)


def density(r):
    return 4*r/(1+r*r)**2


class Transition:
    """Use v as integration variable, so y never comes from subtracting r."""
    def __init__(self, length, integrate):
        self.length = mp.mpf(length)
        self.delta = 1/self.length
        self.integrate = integrate

    def y(self, v):
        return self.delta*mp.exp(self.length*(v-1))

    def integrand(self, v):
        # Integrand of ZG in transition coordinates.
        r = 1-self.y(v)
        return (400/self.length)*r*(1+r)/(1+r*r)*Kp(v)**2

    def values(self, v, cumulative):
        y = self.y(v)
        Z = height(y)
        kp = -Kp(v)/(self.length*y)
        p = 100*(kp*y*(2-y))**2
        G = cumulative/Z
        return y, K(v), kp, G, (p-Z*G)/Z**2

    def sample_points(self):
        # Include the actual pole, where polar differentiation is singular.
        total = mp.mpf(0)
        lo = mp.mpf(0)
        for token in ("0.01", "0.05", "0.20", "0.50", "0.95", "0.98", "1"):
            v = mp.mpf(token)
            total += self.integrate(self.integrand, lo, v)
            yield self.values(v, total) + (1,)
            lo = v
        for y in (mp.mpf(1), mp.mpf("0.99"), mp.mpf("0.5")):
            Z = height(y)
            yield y, 1, 0, total/Z, -total/Z**2, 0


def check_dipole(integrate):
    """Integrate G' from its two terms, resolving the cancellation at L=10."""
    tr = Transition(10, integrate)
    total = mp.mpf(0)
    parts = []
    lo = mp.mpf(0)
    for j in range(1, 5):
        hi = mp.mpf(j)/4

        def term(v):
            partial = total+integrate(tr.integrand, lo, v)
            y, _, _, _, gp = tr.values(v, partial)
            return gp*density(1-y)*tr.length*y

        parts.append(integrate(term, lo, hi))
        total += integrate(tr.integrand, lo, hi)
        lo = hi
    # G=0 on the outer collar. On the interior G=G(1)/Z.
    lo = height(tr.delta)
    while lo < 1:
        hi = min(2*lo, mp.mpf(1))
        parts.append(integrate(lambda Z: -total/Z**2, lo, hi))
        lo = hi
    err = abs(mp.fsum(parts)-total)
    require(max(parts) > 100*total and min(parts) < -100*total, "dipole signs")
    require(err < mp.mpf("1e-50"), "dipole integral: "+mp.nstr(err, 6))
    return err


def check_raw(length, eps, integrate):
    """Differentiate the original profile in a fixed, unrotated complex plane.

    For the correction use t=-Z*tan(f_a), obtained by projecting the
    equatorial point to the tangent plane. Only the first jet of G is needed.
    Neither the factored horizontal row nor the transport identity is used.
    """
    tr = Transition(length, integrate)
    chi = mp.mpf("0.37")
    rot = mp.exp(mp.j*chi)
    labels = [mp.pi*i/16 for i in range(16)]
    labels.extend([-chi, mp.pi/2-chi, -chi+mp.mpf("1e-15")])
    zetas = [mp.exp(mp.j*a) for a in labels]
    count = 0
    for y, k, kp, G, gp, beta in tr.sample_points():
        r, Z = 1-y, height(y)
        w, scale = r*rot, (1+r*r)/2
        B = 2*r*(1+r*r)*k-y*(2-y)*(1+r*r)*kp
        om = (2*r*r+r*y*(2-y)*kp/k)/(1+r*r)
        for alpha in (mp.mpf("0.2"), mp.mpf("1.7")):
            phase = mp.exp(mp.j*alpha)
            z = eps*k*phase
            shear = eps*B*phase/rot**3
            # Unit spherical directions in the radial and transverse frame.
            # At r=0, omega/r extends as zero.
            steps = [(rot*scale, eps*kp*phase*scale),
                     (mp.j*rot*scale, mp.j*z*scale*om/r if r else 0)]
            col1, col2 = 1-shear, mp.j*(1+shear)
            g11, g22 = abs(col1)**2, abs(col2)**2
            g12 = mp.re(col1*mp.conj(col2))
            det = g11*g22-g12**2
            require(det > 0, "positive horizontal metric")
            for zeta in zetas:
                wc = mp.conj(w)
                h = zeta*zeta-wc*wc
                H = z*h
                den = 1-wc*H
                F = (w+H)/den
                Fnorm = 1+abs(F)**2
                arg = 2*mp.re(zeta*F)/Fnorm
                X = mp.re(zeta*w)/scale
                cos_f = mp.sqrt(1-X*X)

                def derivative(dw, dz):
                    dwc = mp.conj(dw)
                    dH = dz*h-2*z*wc*dwc
                    dF = (dw+dH+F*(dwc*H+wc*dH))/den
                    darg = 2*mp.re((zeta-arg*mp.conj(F))*dF)/Fnorm
                    # q = -(G/Z) X sqrt(1-X^2), X = sin f_a(w).
                    dX = mp.re((zeta-X*wc)*dw)/scale
                    dZ = -mp.re(wc*dw)/scale**2
                    dq = ((G/Z-gp)*dZ*X*cos_f-G*(1-2*X*X)*dX/cos_f)/Z
                    return darg/mp.sqrt(1-arg*arg)+eps**2*dq

                dx, dy = [derivative(dw, dz) for dw, dz in steps]
                dual = (g22*dx**2-2*g12*dx*dy+g11*dy**2)/det
                excess = (dual-1)/(2*eps**2)-(gp+100*beta)
                require(excess <= mp.mpf("1e-12"),
                        "corrected raw row: "+mp.nstr(excess, 8))
                count += 1
    return count


def check_budget(integrate):
    L = 10**6
    # Integrate the square of the polynomial K' exactly.
    energy = 900*sum(Q(c, j+5) for j, c in enumerate([1, -4, 6, -4, 1]))
    require(energy == Q(10, 7) < 4, "cutoff energy")
    sheet = 2*100*Q(16+4, L)+Q(16, L)
    disk = 8*Q(8+60+4, L)
    require(sheet+disk == Q(4592, L), "cutoff constants")
    rhs = 22-sheet-disk-Q(362, 1000)
    require(rhs > 0 and 36*13 < rhs**2, "strict rational budget")

    tr = Transition(L, integrate)
    base = lambda r: 8*r/mp.sqrt(1+4*r*r/9)
    exact = 6*mp.sqrt(13)-18
    require(abs(integrate(base, mp.mpf(0), mp.mpf(1))-exact)
            < mp.mpf("1e-50"), "vertical integral")
    require(exact < 4 and Q(16, 4) == Q(8, 2), "round disk comparison")

    def transition_disk(v):
        y = tr.y(v)
        r = 1-y
        phi = r*(1+r)/(1+r*r)
        dphi = (1+2*r-r*r)/(1+r*r)**2
        weight = 2*(1+r*r)**2/mp.sqrt(1+4*r*r/9)
        speed = (K(v)**2*density(r)*L*y +
                 K(v)*(-dphi*Kp(v)*y+phi*Kpp(v)/L) - phi*Kp(v)**2/L)
        return weight*abs(speed)

    # Split the thin layer near v=1. This numerical comparison is separate
    # from the rational inequality above and still uses bounds for beta and B.
    cuts = [mp.mpf(0), mp.mpf("0.5")] + [
        1-mp.mpf(x)/L for x in (200, 80, 40, 30, 20, 10, 2, 0)]
    spans = list(zip(cuts, cuts[1:]))
    G1 = mp.fsum(integrate(tr.integrand, a, b) for a, b in spans)
    disks = integrate(base, mp.mpf(0), 1-tr.delta)
    disks += mp.fsum(integrate(transition_disk, a, b) for a, b in spans)
    saving = 4*(1-tr.delta)**4
    require(0 < G1 <= 1600*tr.delta, "transport cost")
    require(disks <= exact+576*tr.delta, "disk sum")
    require(saving >= 4-16*tr.delta, "sheet saving")
    estimate = 2*(G1+400*tr.delta)-saving+disks
    bound = exact-4+4592*tr.delta
    require(estimate <= bound < mp.mpf("-0.362"), "numerical budget")
    return bound


def main():
    start = perf_counter()
    frames = samples()
    check_transport()
    pairs = check_phases()
    print(f"Exact differentials and transport passed ({frames} frames).")
    print(f"Exact boundary tests passed ({pairs} slope pairs, "
          f"{check_chains()} signed disks).")
    check_ellipses()
    print("Finite John ellipses passed at 25 radii. 6*sqrt(13)-18 < 4.")
    with mp.workdps(100):
        integrate = gauss_rule(48)
        print("Dipole integral error at L0=10:", mp.nstr(check_dipole(integrate), 6))
        count = check_raw(10, mp.mpf("1e-30"), integrate)
        with mp.workdps(400):
            count += check_raw(80, mp.mpf("1e-130"), integrate)
        print(f"Corrected raw profile passed ({count} rows, L0=10 and 80).")
        print("Section 6 upper bound at L0=10^6:",
              mp.nstr(check_budget(integrate), 12), "< -0.362 (exact comparison)")
    print(f"All checks passed in {perf_counter()-start:.2f} s.")


if __name__ == "__main__":
    main()
