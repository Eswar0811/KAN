/* CPU engine for rev/core.py. gcc -Ofast -march=native -fopenmp -shared -fPIC engine.c -o engine.so -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef long long I;
static void egm_out(I n, I B, I np, const float *L, const float *Vf, float *out, I nf, I f) {
#pragma omp parallel for collapse(2) schedule(static)
  for (I b = 0; b < B; b++) for (I p = 0; p < np; p++) {
    const float *l = L + (b * np + p) * n, *v = Vf + b * n; float s = 0;
#pragma omp simd reduction(+:s)
    for (I i = 0; i < n; i++) s += l[i] * v[i];
    out[(b * np + p) * nf + f] = s; }
}
#define COMMON I n, I B, const I *ptr, const int *col
int run_ap(COMMON, const double *val, const double *stim, double dt, I N, double *act, const float *L, I np, I ev, float *eg, I nf) {
  double *V = calloc(n * B, 8), *U = calloc(n * B, 8), *W = calloc(n * B, 8); float *Vf = np ? malloc(n * B * 4) : 0;
  for (I i = 0; i < n * B; i++) act[i] = INFINITY;
  for (I k = 0; k <= N; k++) {
    double t = k * dt;
    if (np && k % ev == 0 && k / ev < nf) {
#pragma omp parallel for
      for (I b = 0; b < B; b++) for (I i = 0; i < n; i++) Vf[b * n + i] = V[i * B + b];
      egm_out(n, B, np, L, Vf, eg, nf, k / ev); }
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; i++) {
      double lap[B]; for (I b = 0; b < B; b++) lap[b] = 0;
      for (I q = ptr[i]; q < ptr[i + 1]; q++) { const double *v = V + (I)col[q] * B, *a = val + q * B;
#pragma omp simd
        for (I b = 0; b < B; b++) lap[b] -= a[b] * v[b]; }
      double st = t <= 2.0 ? stim[i] : 0; const double *v = V + i * B; double *w = W + i * B, *u = U + i * B, *ac = act + i * B;
#pragma omp simd
      for (I b = 0; b < B; b++) {
        double x = v[b], y = w[b], e = 0.002 + 0.2 * y / (x + 0.3);
        u[b] = x + dt * (-8.0 * x * (x - 0.15) * (x - 1.0) - x * y + lap[b] + st);
        w[b] = y + dt * e * (-y - 8.0 * x * (x - 1.15)); }
      for (I b = 0; b < B; b++) if (u[b] >= 0.5 && v[b] < 0.5 && ac[b] > 1e300) ac[b] = t + dt * (0.5 - v[b]) / (u[b] - v[b]);
    }
    double *s = V; V = U; U = s;
  }
  int bad = 0; for (I i = 0; i < n * B; i++) if (!(V[i] > -10 && V[i] < 10)) bad = 1;
  free(V); free(U); free(W); free(Vf); return bad;
}
#define NZ(x) (fabsf(x) < 1e-3f ? 1e-3f : (x))
#define E(x) expf(x)
static inline float clampf(float x) { return x > 60.f ? 60.f : x < -60.f ? -60.f : x; }
int run_crn(COMMON, const float *val, const float *stim, const double *Y0, double dt_, I N, double *act, const float *L, I np, I ev, float *eg, I nf) {
  const I M = n * B; const float dt = dt_; float *y = malloc(21 * M * 4), *lap = malloc(M * 4), *Vf = np ? malloc(M * 4) : 0, *nv = malloc(M * 4);
  for (int s = 0; s < 21; s++) for (I i = 0; i < M; i++) y[s * M + i] = Y0[s];
  for (I i = 0; i < M; i++) act[i] = INFINITY;
#define S(k) float *restrict Y##k = y + (I)k * M
  float *restrict Y0_ = y;
  S(1);S(2);S(3);S(4);S(5);S(6);S(7);S(8);S(9);S(10);S(11);S(12);S(13);S(14);S(15);S(16);S(17);S(18);S(19);S(20);
  for (I k = 0; k <= N; k++) {
    double t = k * dt_;
    if (np && k % ev == 0 && k / ev < nf) {
#pragma omp parallel for
      for (I b = 0; b < B; b++) for (I i = 0; i < n; i++) Vf[b * n + i] = y[i * B + b];
      egm_out(n, B, np, L, Vf, eg, nf, k / ev); }
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; i++) {
      float l[B]; for (I b = 0; b < B; b++) l[b] = 0;
      for (I q = ptr[i]; q < ptr[i + 1]; q++) { const float *v = y + (I)col[q] * B, *a = val + q * B;
#pragma omp simd
        for (I b = 0; b < B; b++) l[b] -= a[b] * v[b]; }
      float st = t <= 3.0 ? 20.f * stim[i] : 0; for (I b = 0; b < B; b++) lap[i * B + b] = l[b] + st;
    }
    const float RTF = 8.3143 * 310 / 96.4867, Fc = 96.4867, Vi = 13668, Vrel = 96.48, Vup = 1109.52, sig = (exp(140 / 67.3) - 1) / 7;
    const float kc = 100.f / (Vi * Fc), nd = (87.5 * 87.5 * 87.5 + 140. * 140 * 140) * 3.18, na3 = 140. * 140 * 140;
#pragma omp parallel for simd schedule(static)
    for (I i = 0; i < M; i++) {
      float V = Y0_[i], m = Y1[i], h = Y2[i], j = Y3[i], oa = Y4[i], oi = Y5[i], ua = Y6[i], ui = Y7[i], xr = Y8[i], xs = Y9[i], d = Y10[i], f = Y11[i],
        fca = Y12[i], u = Y13[i], v = Y14[i], w = Y15[i], Na = Y16[i], Ca = Y17[i], K = Y18[i], Cr = Y19[i], Cu = Y20[i], x, q;
      float ENa = RTF * logf(140.f / Na), EK = RTF * logf(5.4f / K), ECa = RTF * .5f * logf(1.8f / Ca), vk = V - EK;
      float INa = 7.8f * m * m * m * h * j * (V - ENa), IK1 = .09f * vk / (1 + E(.07f * (V + 80))), Ito = .1652f * oa * oa * oa * oi * vk;
      float IKur = (.005f + .05f / (1 + E(-(V - 15) / 13))) * ua * ua * ua * ui * vk, IKr = .0294117649999999994f * xr * vk / (1 + E((V + 15) / 22.4f));
      float IKs = .129411759999999987f * xs * xs * vk, ICaL = .12375f * d * f * fca * (V - 65), r = 10 / Na;
      float INaK = .599338739999999981f / (1 + .1245f * E(-.1f * V / RTF) + .0365f * sig * E(-V / RTF)) / (1 + r * sqrtf(r)) * 5.4f / 6.9f;
      float ex = E(-.65f * V / RTF), INCX = 1600 * (E(.35f * V / RTF) * Na * Na * Na * 1.8f - ex * na3 * Ca) / (nd * (1 + .1f * ex));
      float IbCa = .001131f * (V - ECa), IbNa = 6.74437500000000015e-4f * (V - ENa), ICaP = .275f * Ca / (.0005f + Ca);
      float dV = -(INa + IK1 + Ito + IKur + IKr + IKs + IbNa + IbCa + INaK + ICaP + INCX + ICaL);
      x = NZ(V + 47.13f); float am = .32f * x / (1 - E(-.1f * x)), bm = .08f * E(-V / 11);
      float Vl = V < -40 ? V : -40.f;   /* keep the low-voltage branch finite */
      float ah = V < -40 ? .135f * E(-(Vl + 80) / 6.8f) : 0.f, bh = V < -40 ? 3.56f * E(.079f * Vl) + 3.1e5f * E(.35f * Vl) : 1 / (.13f * (1 + E(-(V + 10.66f) / 11.1f)));
      float aj = V < -40 ? (-127140 * E(.2444f * Vl) - 3.474e-5f * E(-.04391f * Vl)) * (Vl + 37.78f) / (1 + E(.311f * (Vl + 79.23f))) : 0.f;
      float bj = V < -40 ? .1212f * E(-.01052f * Vl) / (1 + E(-.1378f * (Vl + 40.14f))) : .3f * E(-2.535e-7f * V) / (1 + E(-.1f * (V + 32)));
      float aa = .65f / (E(-(V + 10) / 8.5f) + E(-(V - 30) / 59)), ba = .65f / (2.5f + E((V + 82) / 17));
      float aoi = 1 / (18.53f + E((V + 113.7f) / 10.95f)), boi = 1 / (35.56f + E(-(V + 1.26f) / 7.44f));
      float aui = 1 / (21 + E(-(V - 185) / 28)), bui = E((V - 158) / 16);
      x = NZ(V + 14.1f); float axr = .0003f * x / (1 - E(-x / 5)); x = NZ(V - 3.3328f); float bxr = 7.3898e-5f * x / (E(x / 5.1237f) - 1);
      x = NZ(V - 19.9f); float axs = 4e-5f * x / (1 - E(-x / 17)), bxs = 3.5e-5f * x / (E(x / 9) - 1);
      x = NZ(V + 10); q = E(-x / 6.24f); float td = (1 - q) / (.035f * x * (1 + q));
      float Irel = 30 * u * u * v * w * (Cr - Ca);
      float Fn = Vrel * Irel - .5f / Fc * (.5f * ICaL - .2f * INCX) * 100.f;                    /* in units of 1e-12 */
      float su = 1 / (1 + E(clampf(-(Fn - .34175f) / 1.367e-3f))), sv = 1 / (1 + E(clampf(-(Fn - .06835f) / 1.367e-3f)));
      x = NZ(V - 7.9f); q = E(-x / 5); float tw = 6 * (1 - q) / ((1 + .3f * q) * x), a10 = V + 10;
#define G(Y, y0, inf, rate) { float in = inf; Y[i] = in + (y0 - in) * E(-dt * (rate)); }
      G(Y1, m, am / (am + bm), am + bm) G(Y2, h, ah / (ah + bh), ah + bh) G(Y3, j, aj / (aj + bj), aj + bj)
      G(Y4, oa, 1 / (1 + E(-(V + 20.47f) / 17.54f)), 3 * (aa + ba)) G(Y5, oi, 1 / (1 + E((V + 43.1f) / 5.3f)), 3 * (aoi + boi))
      G(Y6, ua, 1 / (1 + E(-(V + 30.3f) / 9.6f)), 3 * (aa + ba)) G(Y7, ui, 1 / (1 + E((V - 99.45f) / 27.48f)), 3 * (aui + bui))
      G(Y8, xr, 1 / (1 + E(-(V + 14.1f) / 6.5f)), axr + bxr) G(Y9, xs, 1 / sqrtf(1 + E(-(V - 19.9f) / 12.7f)), 2 * (axs + bxs))
      G(Y10, d, 1 / (1 + E(-a10 / 8)), 1 / td) G(Y11, f, 1 / (1 + E((V + 28) / 6.9f)), (.0197f * E(-.00113569f * a10 * a10) + .02f) / 9)
      G(Y12, fca, 1 / (1 + Ca / .00035f), .5f) G(Y13, u, su, .125f) G(Y14, v, 1 - sv, 1 / (1.91f + 2.09f * su))
      G(Y15, w, 1 - 1 / (1 + E(-(V - 40) / 17)), 1 / tw)
      float Iup = .005f / (1 + .00092f / Ca), Ilk = .005f * Cu / 15, Itr = (Cu - Cr) / 180, c1 = Ca + .0005f, c2 = Ca + .00238f, c3 = Cr + .8f;
      Y16[i] = Na + dt * kc * (-3 * INaK - 3 * INCX - IbNa - INa);
      Y17[i] = Ca + dt * (kc * .5f * (2 * INCX - (ICaP + ICaL + IbCa)) + (Vup * (Ilk - Iup) + Irel * Vrel) / Vi) / (1 + .07f * .0005f / (c1 * c1) + .05f * .00238f / (c2 * c2));
      Y18[i] = K + dt * kc * (2 * INaK - (IK1 + Ito + IKur + IKr + IKs));
      Y19[i] = Cr + dt * (Itr - Irel) / (1 + 8 / (c3 * c3)); Y20[i] = Cu + dt * (Iup - (Ilk + Itr * Vrel / Vup));
      nv[i] = V + dt * (dV + lap[i]);
    }
#pragma omp parallel for schedule(static)
    for (I i = 0; i < M; i++) { if (nv[i] >= -40.f && Y0_[i] < -40.f && act[i] > 1e300) act[i] = t + dt_ * (-40. - Y0_[i]) / ((double)nv[i] - Y0_[i]); Y0_[i] = nv[i]; }
  }
  int bad = 0; for (I i = 0; i < M; i++) if (!(Y0_[i] > -200 && Y0_[i] < 200)) bad = 1;
  free(y); free(lap); free(Vf); free(nv); return bad;
}
