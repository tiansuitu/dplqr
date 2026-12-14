# Mathematical findings

## 1. Exact constant-network joint ERM

Let Z be uniform on [0,1], X|Z=z be Bernoulli(p(z)), p=.1 for z<.5 and .9 otherwise. Y=X+.25+sigma(Z)G, G independent standard Gaussian. In the heteroskedastic case sigma=2 below .5 and .1 above; in the homoskedastic control sigma=.1 everywhere.

With sparsity s_n=ceil(log n) and depth L_n=s_n+1 every network is constant: input dependence needs a directed path of L_n nonzero weights. Constants in [-1,1] are feasible via the output bias. For theta unrestricted and constant m=a, median loss separates into arm 0 with location a and arm 1 with location a+theta. The exact global solution is the two arm medians, and both median intervals converge to the true medians by the strong law, so they are feasible w.p. tending to one.

Let f_L and f_H be the two conditional error densities at zero. Each arm probability is 1/2. The arm densities at the medians are g0=.9 f_L+.1 f_H and g1=.1 f_L+.9 f_H. Ordinary sample median Bahadur expansions with random arm sizes and the iid CLT give

V_actual = 1/(2 g0²)+1/(2 g1²).

The cross-covariance of the two median influence functions is zero (disjoint arms, conditional median zero). The ZW projection is p(Z), so

V_ZW = (.09/4)/(.09 (f_L+f_H)/2)².

Hetero: V_actual=1.532575, V_ZW=.633226, ratio=2.420266. The limiting nominal 95% coverage is 2 Phi(1.959964 sqrt(V_ZW/V_actual))-1=.792274. Homo: V_actual=.062832, V_ZW=.174533, coverage=.998912. Neither calculation depends on an invalid empirical orthogonality claim. The hetero example gives genuinely too narrow confidence intervals.

## 2. Balancing-sparsity shallow-sieve root-n counterexample

Let Z,V be independent uniform, p(z)=m0(z)=1/4+z²/4, X=1{V<=p(Z)}, Y=X+m0(Z)+epsilon, with independent symmetric density f(t)=c exp(-((|t|-8)_+)²), c=(16+sqrt(pi))^-1. The conditional median is zero and f is continuously differentiable. Choose A=3,B=2,gamma=6,J=1,dbar=1. Then r_n=n^(-6/13), v=E[p(1-p)]=13/60. Set K=ceil(n^(1/13)log n), hidden width w=2K+2, L=2, s=3K+3. Thus s is of balancing order, and the stated upper depth bound holds. The usual hidden-width correction is necessary.

**Claim:** any measurable exact joint ERM is consistent, but sqrt(n)(theta_hat-1) tends to +infinity in probability. ZW population-covariance Wald coverage tends to zero.

Proof. Write zeta=theta-1, e=m-m0, d=X zeta+e. For all feasible parameters (including closure of theta interval), |d|<=7.5, so F_epsilon(d)-1/2=cd exactly. Therefore the excess population loss equals c E[d²]/2, with E[d²]=v zeta²+E[(e+p zeta)²].

A feasible piecewise-linear interpolant on K equal subintervals, capped outside [0,1], uses output bias 1/4, z_+ coefficient b/K, interior hinges (z-j/K)_+ coefficient 2b/K, and (z-1)_+ coefficient -b(2K-1)/K, b=1/4. All weights and output satisfy bounds; the nonzero parameter count is 3K+3; uniform error <=b/(4K²).

Let a_n=sqrt(w log n/n). Uniformly over the full class the empirical minus population coefficient score X(I_q-1/2) and radial score m(Z)(I_q-1/2) are O_p(a_n), and the empirical tie proportion is O_p(a_n), with I_q=1{Y<q}, q=X theta+m. To see this, cover the box of 3w+2 parameters by cubes of side n^-2/(4w+2), one admissible representative per nonempty intersection. ReLU Lipschitzness gives uniform prediction/nuisance error <=n^-2. The log number of representatives is O(w log n); score differences are bounded by C n^-2+C 1{|Y-q_rep|<=n^-2}, whose strip expectation is <=2cn^-2. Hoeffding and a union bound on bounded scores and strips establish the claims. A similar finite-cover bound for the bounded loss difference from truth gives uniform error O_p(a_n).

The closed coefficient problem has a compact parameter set and continuous loss. Comparing to the feasible interpolant gives E[d²]=O_p(K^-4+a_n)=o_p(1) for every global minimizer. Identification yields zeta_hat=o_p(1), ||e_hat||_2=o_p(1); therefore the minimizers are interior in theta w.p. tending to one.

Ordinary coefficient optimality and the tie bound give P[X(I_q-1/2)]=O_p(a_n) at the fit. The one-sided path m_t=(1-t)m, t>=0, is always feasible: shrink the entire final affine row. Nonnegative right loss derivative gives P_n[m(I_q-1/2)]<=A P_n 1{Y=q}. The same uniform bound gives P[m(I_q-1/2)]<=O_p(a_n). No regular tangent-space or two-sided radial event is assumed.

Since p=m0, subtract the coefficient score from the radial score and use F_epsilon(d)-1/2=cd:

c^-1 P[(m-X)(I_q-1/2)] = ||e||² - zeta (E[p]-E[mp]).

Hence D_n zeta_hat >= ||e_hat||²-O_p(a_n), D_n=E[p]-E[mhat p] ->p v>0.

Every shallow width-w network is affine on at most w+1 intervals. For an interval of length ell, the best affine L2 approximation of a+bz² has squared integrated error b² ell^5/180 (center interval, integrate [b(u²-ell²/12)]²). Jensen gives ||m-m0||²>=b²/(180(w+1)^4) for every network. Now a_n=O(n^-6/13 log n)=o(w^-4), while sqrt(n) w^-4 asymptotic order n^(5/26)/log^4 n diverges. Thus zeta_hat>=C w^-4 w.p. tending to one and the asserted divergence follows. The stated variance is fixed finite 1/(4c²v), hence the stated Wald coverage tends to zero. QED.

This is a direct exact-ERM proof, not inference from a nonvanishing projected-score remainder. The earlier project working note suggested a related quadratic transverse-defect mechanism; this proof avoids regular tangent assumptions and establishes the actual coefficient behavior even at balancing-order sparsity. The failure exploits insufficient shallow depth allowed by A4. It does not establish failure for sufficiently deep networks with Schmidt–Hieber approximation guarantees. No globally certified numerical fit of this second, nonconvex sieve was run.
