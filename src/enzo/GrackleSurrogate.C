/***********************************************************************
/
/  GRACKLE ML SURROGATE (phase-3 v0)
/
/  written by: ML-surrogate project, 2026-07-04
/
/  PURPOSE: CPU inference for the MLP+QSS chemistry surrogate trained on
/    pygrackle trajectories (primordial_chemistry=2 + Cloudy metal
/    cooling, no UVB). Replaces grackle's solve_chemistry for one grid:
/    stateless per-cell step (state, dt) -> state(t+dt), with hard
/    constraints (elemental H/He conservation, charge-balance electrons,
/    CMB temperature floor with 0.15 dex slack).
/
/    Self-contained: no Enzo/torch/onnx dependencies. Weights come from
/    scripts/export_weights.py (format documented there). Basic v0 is a
/    plain per-cell loop; batch-GEMM/OpenMP/GPU are later optimizations.
/
/    Parity-tested against the PyTorch model (GSUR_TEST_MAIN).
/
************************************************************************/

/* Enzo builds this file at -O2 with no -march (Make.mach.linux-gnu:
   MACH_OPT_HIGH = -O2), under which gcc 8 leaves the batched gemm_b/
   rmsnorm_b kernels scalar -> ~6x slower per cell (measured: 361 vs
   58 us/cell). Lift just this file to -O3 + AVX-512 so the fixed-length,
   stride-1 inner loops vectorize. The ISA list is the common AVX-512
   subset present on both the login node (Ice Lake) and the compute nodes
   (node01 Cascade Lake, node07 Skylake-SP); do NOT switch to -march=native
   here since the login node has Ice-Lake-only ops that SIGILL on Skylake. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3","unroll-loops")
#pragma GCC target("avx512f","avx512bw","avx512dq","avx512vl","fma")
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "GrackleSurrogate.h"

/* conventions locked to gsurr/physics.py: species order
   HI HII HM H2I H2II HeI HeII HeIII de; fractions of total density;
   de = n_e * m_H / rho. */
static const float INV_W[9] = {1.f, 1.f, 1.f, .5f, .5f, .25f, .25f, .25f, 1.f};
static const float CHG[9]   = {0.f, 1.f, -1.f, 0.f, .5f, 0.f, .25f, .5f, 0.f};
#define GSUR_NSPEC 9
#define GSUR_NFEAT 15
#define GSUR_NTARG 10
#define GSUR_LOG_TCONST (-8.0927773f)  /* log10((5/3-1)*mH/kB) */
#define GSUR_LFLOOR (-20.0f)
#define GSUR_LEMIN (6.5f)
#define GSUR_LEMAX (18.5f)
#define GSUR_CMB_SLACK (0.15f)

typedef struct {
  int d, L, h;
  float *feat_mean, *feat_std;
  float *embed_w, *embed_b;
  float **norm_w, **gate_w, **up_w, **down_w;
  float *normf_w, *head_w, *head_b;
  float *mu_gain, *k_scale, *k_bias;
  float *buf;                     /* scratch: x, y, t (per-cell path) */
  float *bbuf;                    /* scratch for the batched path */
  int loaded;
} gsur_net;

/* Batched block width. Cells are processed GSUR_B at a time with all
   activations laid out unit-major, cell-contiguous ([unit][GSUR_B]), so
   every hot inner loop is a fixed-length stride-1 loop with no reduction
   — this auto-vectorizes even under old compilers at -O3 (the per-cell
   gemv reductions do not, e.g. gcc 8 at -O2 runs ~30-50x slower). */
#define GSUR_B 64

static gsur_net G = {0};

static float *gsur_read(FILE *f, size_t n)
{
  float *p = (float *) malloc(n * sizeof(float));
  if (p == NULL || fread(p, sizeof(float), n, f) != n) {
    free(p);
    return NULL;
  }
  return p;
}

int GrackleSurrogateLoad(const char *path)
{
  FILE *f = fopen(path, "rb");
  int hdr[7];
  int i;
  if (f == NULL) {
    fprintf(stderr, "GSUR: cannot open weights '%s'\n", path);
    return 0;
  }
  if (fread(hdr, sizeof(int), 7, f) != 7 || hdr[0] != 0x47535552 ||
      hdr[1] != 1 || hdr[5] != GSUR_NFEAT || hdr[6] != GSUR_NTARG) {
    fprintf(stderr, "GSUR: bad weights header in '%s'\n", path);
    fclose(f);
    return 0;
  }
  G.d = hdr[2]; G.L = hdr[3]; G.h = hdr[4];
  G.feat_mean = gsur_read(f, GSUR_NFEAT);
  G.feat_std  = gsur_read(f, GSUR_NFEAT);
  G.embed_w   = gsur_read(f, (size_t) G.d * GSUR_NFEAT);
  G.embed_b   = gsur_read(f, G.d);
  G.norm_w = (float **) malloc(G.L * sizeof(float *));
  G.gate_w = (float **) malloc(G.L * sizeof(float *));
  G.up_w   = (float **) malloc(G.L * sizeof(float *));
  G.down_w = (float **) malloc(G.L * sizeof(float *));
  for (i = 0; i < G.L; i++) {
    G.norm_w[i] = gsur_read(f, G.d);
    G.gate_w[i] = gsur_read(f, (size_t) G.h * G.d);
    G.up_w[i]   = gsur_read(f, (size_t) G.h * G.d);
    G.down_w[i] = gsur_read(f, (size_t) G.d * G.h);
  }
  G.normf_w = gsur_read(f, G.d);
  G.head_w  = gsur_read(f, (size_t) 2 * GSUR_NTARG * G.d);
  G.head_b  = gsur_read(f, 2 * GSUR_NTARG);
  G.mu_gain = gsur_read(f, GSUR_NTARG);
  G.k_scale = gsur_read(f, GSUR_NTARG);
  G.k_bias  = gsur_read(f, GSUR_NTARG);
  fclose(f);
  G.buf = (float *) malloc((2 * (size_t) G.d + 2 * (size_t) G.h)
                           * sizeof(float));
  G.bbuf = (float *) malloc((size_t) GSUR_B *
                            (GSUR_NFEAT + 2 * (size_t) G.d
                             + 2 * (size_t) G.h + 2 * GSUR_NTARG + 1)
                            * sizeof(float));
  if (G.k_bias == NULL || G.buf == NULL || G.bbuf == NULL) {
    fprintf(stderr, "GSUR: truncated weights '%s'\n", path);
    return 0;
  }
  G.loaded = 1;
  fprintf(stderr, "GSUR: loaded %s (d=%d L=%d h=%d, MLP+QSS)\n",
          path, G.d, G.L, G.h);
  return 1;
}

/* y[m] = W[m,n] x[n] (+b) */
static void gemv(const float *W, const float *x, const float *b,
                 float *y, int m, int n)
{
  int i, j;
  for (i = 0; i < m; i++) {
    float s = (b != NULL) ? b[i] : 0.f;
    const float *w = W + (size_t) i * n;
    for (j = 0; j < n; j++)
      s += w[j] * x[j];
    y[i] = s;
  }
}

static void rmsnorm(const float *x, const float *w, float *y, int n)
{
  float s = 0.f;
  int i;
  for (i = 0; i < n; i++)
    s += x[i] * x[i];
  s = 1.f / sqrtf(s / n + 1e-6f);
  for (i = 0; i < n; i++)
    y[i] = x[i] * s * w[i];
}

static float gsur_logT(const float *lf, float le)
{
  float lin[GSUR_NSPEC], sH = 0.f, sHe = 0.f, nden = 0.f, fm, mu;
  int i;
  for (i = 0; i < GSUR_NSPEC; i++) {
    lin[i] = powf(10.f, lf[i]);
    nden += lin[i] * INV_W[i];
  }
  sH = lin[0] + lin[1] + lin[2] + lin[3] + lin[4];
  sHe = lin[5] + lin[6] + lin[7];
  fm = 1.f - sH - sHe;
  if (fm < 0.f) fm = 0.f;
  nden += fm / 16.f;
  mu = 1.f / ((nden > 1e-10f) ? nden : 1e-10f);
  return le + GSUR_LOG_TCONST + log10f(mu);
}

/* normalized features from a log-space state; returns analytic logT_in */
static float gsur_features(const float *lf, float le, float lnH, float ldt,
                           float z, float logZ, float *feat)
{
  float logT_in = gsur_logT(lf, le);
  int i;
  for (i = 0; i < GSUR_NSPEC; i++) feat[i] = lf[i];
  feat[9] = le; feat[10] = logT_in; feat[11] = lnH; feat[12] = ldt;
  feat[13] = z; feat[14] = logZ;
  for (i = 0; i < GSUR_NFEAT; i++)
    feat[i] = (feat[i] - G.feat_mean[i]) / G.feat_std[i];
  return logT_in;
}

/* apply_step: floors, conservation, charge, CMB slack floor */
static void gsur_apply(const float *lf, float le, const float *delta,
                       float z, float logT_in, float *out_lf, float *out_le)
{
  float lin[GSUR_NSPEC], ref[GSUR_NSPEC];
  float sum_t, sum_c, scale, fde, dfloor, nle;
  int i, grp;
  for (i = 0; i < GSUR_NSPEC; i++) {
    float v = lf[i] + delta[i];
    if (v < GSUR_LFLOOR) v = GSUR_LFLOOR;
    if (v > 0.f) v = 0.f;
    lin[i] = powf(10.f, v);
    ref[i] = powf(10.f, lf[i]);
  }
  nle = le + delta[9];
  if (nle < GSUR_LEMIN) nle = GSUR_LEMIN;
  if (nle > GSUR_LEMAX) nle = GSUR_LEMAX;

  for (grp = 0; grp < 2; grp++) {
    int lo = (grp == 0) ? 0 : 5, hi = (grp == 0) ? 5 : 8;
    sum_t = sum_c = 0.f;
    for (i = lo; i < hi; i++) { sum_t += ref[i]; sum_c += lin[i]; }
    scale = sum_t / ((sum_c > 1e-30f) ? sum_c : 1e-30f);
    for (i = lo; i < hi; i++) lin[i] *= scale;
  }
  fde = 0.f;
  for (i = 0; i < GSUR_NSPEC; i++) fde += lin[i] * CHG[i];
  if (fde < 1e-20f) fde = 1e-20f;
  lin[8] = fde;
  for (i = 0; i < GSUR_NSPEC; i++)
    out_lf[i] = log10f((lin[i] > 1e-20f) ? lin[i] : 1e-20f);

  dfloor = log10f(2.725f * (1.f + z)) - logT_in;
  if (dfloor > 0.f) dfloor = 0.f;
  if (nle < le + dfloor - GSUR_CMB_SLACK)
    nle = le + dfloor - GSUR_CMB_SLACK;
  *out_le = nle;
}

/* QSS head: raw network outputs -> per-channel deltas */
static void gsur_head_delta(const float *raw, float ldt, float *delta)
{
  int i;
  for (i = 0; i < GSUR_NTARG; i++) {
    float ly = raw[GSUR_NTARG + i] * G.k_scale[i] + G.k_bias[i] + ldt;
    if (ly < -12.f) ly = -12.f;
    if (ly > 3.f) ly = 3.f;
    delta[i] = raw[i] * G.mu_gain[i] * (-expm1f(-powf(10.f, ly)));
  }
}

/* one cell: log-space state in, log-space state out (mirrors
   ChemMamba.build_features + forward + apply_step, float32 like torch) */
static void gsur_cell(const float *lf, float le, float lnH, float ldt,
                      float z, float logZ, float *out_lf, float *out_le)
{
  float feat[GSUR_NFEAT], delta[GSUR_NTARG], raw[2 * GSUR_NTARG];
  float *x = G.buf, *y = G.buf + G.d, *t = G.buf + 2 * G.d;
  float logT_in = gsur_features(lf, le, lnH, ldt, z, logZ, feat);
  int i, l;

  gemv(G.embed_w, feat, G.embed_b, x, G.d, GSUR_NFEAT);
  for (l = 0; l < G.L; l++) {
    rmsnorm(x, G.norm_w[l], y, G.d);
    gemv(G.gate_w[l], y, NULL, t, G.h, G.d);          /* gate(y) */
    gemv(G.up_w[l], y, NULL, t + G.h, G.h, G.d);      /* up(y)   */
    for (i = 0; i < G.h; i++)
      t[i] = (t[i] / (1.f + expf(-t[i]))) * t[G.h + i];   /* SwiGLU */
    gemv(G.down_w[l], t, NULL, y, G.d, G.h);
    for (i = 0; i < G.d; i++)
      x[i] += y[i];
  }
  rmsnorm(x, G.normf_w, y, G.d);
  gemv(G.head_w, y, G.head_b, raw, 2 * GSUR_NTARG, G.d);
  gsur_head_delta(raw, ldt, delta);
  gsur_apply(lf, le, delta, z, logT_in, out_lf, out_le);
}

/* ---- batched path: unit-major [unit][GSUR_B] activations ---------- */

/* Y[m][B] = W[m,n] X[n][B] (+ b[m]); inner loop fixed B, stride 1, no
   reduction -> vectorizes at -O3 on any compiler of the last decade */
static void gemm_b(const float *__restrict__ W, const float *__restrict__ X,
                   const float *__restrict__ b, float *__restrict__ Y,
                   int m, int n)
{
  int i, k, c;
  for (i = 0; i < m; i++) {
    /* fixed-size accumulator promoted to vector registers across the
       k-loop (streaming y through L1 every k halves throughput) */
    float acc[GSUR_B];
    float *__restrict__ y = Y + (size_t) i * GSUR_B;
    const float *__restrict__ w = W + (size_t) i * n;
    const float bi = (b != NULL) ? b[i] : 0.f;
    for (c = 0; c < GSUR_B; c++) acc[c] = bi;
    for (k = 0; k < n; k++) {
      const float wk = w[k];
      const float *__restrict__ x = X + (size_t) k * GSUR_B;
      for (c = 0; c < GSUR_B; c++)
        acc[c] += wk * x[c];
    }
    for (c = 0; c < GSUR_B; c++) y[c] = acc[c];
  }
}

static void rmsnorm_b(const float *__restrict__ X,
                      const float *__restrict__ w,
                      float *__restrict__ Y, int n)
{
  float s[GSUR_B];
  int i, c;
  for (c = 0; c < GSUR_B; c++) s[c] = 0.f;
  for (i = 0; i < n; i++) {
    const float *__restrict__ x = X + (size_t) i * GSUR_B;
    for (c = 0; c < GSUR_B; c++)
      s[c] += x[c] * x[c];
  }
  for (c = 0; c < GSUR_B; c++)
    s[c] = 1.f / sqrtf(s[c] / n + 1e-6f);
  for (i = 0; i < n; i++) {
    const float *__restrict__ x = X + (size_t) i * GSUR_B;
    float *__restrict__ y = Y + (size_t) i * GSUR_B;
    const float wi = w[i];
    for (c = 0; c < GSUR_B; c++)
      y[c] = x[c] * s[c] * wi;
  }
}

/* one full block of GSUR_B cells; per-cell feature build and apply_step
   wrap the vectorized network core */
static void gsur_block(const float lf[][GSUR_NSPEC], const float *le,
                       const float *lnH, float ldt, float z,
                       const float *logZ, float out_lf[][GSUR_NSPEC],
                       float *out_le)
{
  float *fb = G.bbuf;                              /* [15][B] */
  float *xb = fb + (size_t) GSUR_NFEAT * GSUR_B;   /* [d][B]  */
  float *yb = xb + (size_t) G.d * GSUR_B;          /* [d][B]  */
  float *tb = yb + (size_t) G.d * GSUR_B;          /* [2h][B] */
  float *rb = tb + 2 * (size_t) G.h * GSUR_B;      /* [2*NTARG][B] */
  float *logT = rb + 2 * (size_t) GSUR_NTARG * GSUR_B; /* [B] */
  float feat[GSUR_NFEAT], raw[2 * GSUR_NTARG], delta[GSUR_NTARG];
  int i, l, c;

  for (c = 0; c < GSUR_B; c++) {
    logT[c] = gsur_features(lf[c], le[c], lnH[c], ldt, z, logZ[c], feat);
    for (i = 0; i < GSUR_NFEAT; i++)
      fb[(size_t) i * GSUR_B + c] = feat[i];
  }
  gemm_b(G.embed_w, fb, G.embed_b, xb, G.d, GSUR_NFEAT);
  for (l = 0; l < G.L; l++) {
    rmsnorm_b(xb, G.norm_w[l], yb, G.d);
    gemm_b(G.gate_w[l], yb, NULL, tb, G.h, G.d);
    gemm_b(G.up_w[l], yb, NULL, tb + (size_t) G.h * GSUR_B, G.h, G.d);
    {
      const size_t nhB = (size_t) G.h * GSUR_B;
      float *__restrict__ t = tb;
      const float *__restrict__ u = tb + nhB;
      size_t j;
      for (j = 0; j < nhB; j++)
        t[j] = (t[j] / (1.f + expf(-t[j]))) * u[j];    /* SwiGLU */
    }
    gemm_b(G.down_w[l], tb, NULL, yb, G.d, G.h);
    {
      const size_t ndB = (size_t) G.d * GSUR_B;
      size_t j;
      for (j = 0; j < ndB; j++)
        xb[j] += yb[j];
    }
  }
  rmsnorm_b(xb, G.normf_w, yb, G.d);
  gemm_b(G.head_w, yb, G.head_b, rb, 2 * GSUR_NTARG, G.d);

  for (c = 0; c < GSUR_B; c++) {
    for (i = 0; i < 2 * GSUR_NTARG; i++)
      raw[i] = rb[(size_t) i * GSUR_B + c];
    gsur_head_delta(raw, ldt, delta);
    gsur_apply(lf[c], le[c], delta, z, logT[c], out_lf[c], &out_le[c]);
  }
}

int GrackleSurrogateSolve(int n, double *frac, double *e_cgs,
                          const double *nH_cgs, double dt_s, double z,
                          const double *logZ)
{
  float lf[GSUR_B][GSUR_NSPEC], olf[GSUR_B][GSUR_NSPEC];
  float le[GSUR_B], ole[GSUR_B], lnH[GSUR_B], lZ[GSUR_B], ldt;
  int c0, c, i, b;
  if (!G.loaded)
    return 0;
  ldt = log10f((float) dt_s);
  for (c0 = 0; c0 < n; c0 += GSUR_B) {
    b = (n - c0 < GSUR_B) ? (n - c0) : GSUR_B;
    for (c = 0; c < b; c++) {
      for (i = 0; i < GSUR_NSPEC; i++) {
        double v = frac[(size_t) (c0 + c) * GSUR_NSPEC + i];
        lf[c][i] = log10f((float) ((v > 1e-20) ? v : 1e-20));
      }
      le[c] = log10f((float) e_cgs[c0 + c]);
      lnH[c] = log10f((float) nH_cgs[c0 + c]);
      lZ[c] = (float) logZ[c0 + c];
    }
    if (b == GSUR_B) {
      gsur_block(lf, le, lnH, ldt, (float) z, lZ, olf, ole);
    } else {
      for (c = 0; c < b; c++)
        gsur_cell(lf[c], le[c], lnH[c], ldt, (float) z, lZ[c],
                  olf[c], &ole[c]);
    }
    for (c = 0; c < b; c++) {
      for (i = 0; i < GSUR_NSPEC; i++)
        frac[(size_t) (c0 + c) * GSUR_NSPEC + i] =
          pow(10.0, (double) olf[c][i]);
      e_cgs[c0 + c] = pow(10.0, (double) ole[c]);
    }
  }
  return 1;
}

#ifdef GSUR_TEST_MAIN
/* parity test: GSUR_TEST_MAIN weights.bin parity_vectors.txt */
int main(int argc, char **argv)
{
  FILE *f;
  int n, k, i, bad = 0;
  float lf[9], olf[9], le, ole, lnH, ldt, z, lZ;
  double maxd = 0.0;
  if (argc < 3 || !GrackleSurrogateLoad(argv[1]))
    return 2;
  f = fopen(argv[2], "r");
  if (f == NULL || fscanf(f, "%d", &n) != 1)
    return 2;
  for (k = 0; k < n; k++) {
    float exp_lf[9], exp_le;
    for (i = 0; i < 9; i++) fscanf(f, "%f", &lf[i]);
    fscanf(f, "%f %f %f %f %f", &le, &lnH, &ldt, &z, &lZ);
    for (i = 0; i < 9; i++) fscanf(f, "%f", &exp_lf[i]);
    fscanf(f, "%f", &exp_le);
    gsur_cell(lf, le, lnH, ldt, z, lZ, olf, &ole);
    for (i = 0; i < 9; i++) {
      double d = fabs((double) olf[i] - exp_lf[i]);
      if (d > maxd) maxd = d;
      if (d > 5e-3) bad++;
    }
    if (fabs((double) ole - exp_le) > maxd)
      maxd = fabs((double) ole - exp_le);
    if (fabs((double) ole - exp_le) > 5e-3) bad++;
  }
  printf("GSUR parity: %d vectors, max |dlog10| = %.3e, violations = %d\n",
         n, maxd, bad);

  /* batched-path consistency: run all vectors through
     GrackleSurrogateSolve with a SHARED dt (vectors carry per-vector dt,
     so the reference here is the torch-verified per-cell path at the
     same shared dt, not the recorded outputs) */
  rewind(f);
  fscanf(f, "%d", &n);
  {
    double *dfr = (double *) malloc((size_t) n * 9 * sizeof(double));
    double *de = (double *) malloc(n * sizeof(double));
    double *dnH = (double *) malloc(n * sizeof(double));
    double *dlZ = (double *) malloc(n * sizeof(double));
    float *ref = (float *) malloc((size_t) n * 10 * sizeof(float));
    float *flf = (float *) malloc((size_t) n * 9 * sizeof(float));
    float *fle = (float *) malloc(n * sizeof(float));
    float *flnH = (float *) malloc(n * sizeof(float));
    float ldt0 = 0.f, z0 = 0.f, dum;
    double maxb = 0.0;
    int badb = 0;
    for (k = 0; k < n; k++) {
      for (i = 0; i < 9; i++) fscanf(f, "%f", &flf[k * 9 + i]);
      fscanf(f, "%f %f %f %f %f", &fle[k], &flnH[k],
             (k == 0) ? &ldt0 : &dum, &z0, &lZ);
      for (i = 0; i < 10; i++) fscanf(f, "%f", &dum);
      dlZ[k] = (double) lZ;
      for (i = 0; i < 9; i++)
        dfr[(size_t) k * 9 + i] = pow(10.0, (double) flf[k * 9 + i]);
      de[k] = pow(10.0, (double) fle[k]);
      dnH[k] = pow(10.0, (double) flnH[k]);
      gsur_cell(&flf[k * 9], fle[k], flnH[k], ldt0, z0, (float) dlZ[k],
                olf, &ole);
      for (i = 0; i < 9; i++) ref[k * 10 + i] = olf[i];
      ref[k * 10 + 9] = ole;
    }
    GrackleSurrogateSolve(n, dfr, de, dnH, pow(10.0, (double) ldt0),
                          (double) z0, dlZ);
    for (k = 0; k < n; k++) {
      for (i = 0; i < 9; i++) {
        double d = fabs(log10(dfr[(size_t) k * 9 + i])
                        - (double) ref[k * 10 + i]);
        if (d > maxb) maxb = d;
        if (d > 5e-3) badb++;
      }
      {
        double d = fabs(log10(de[k]) - (double) ref[k * 10 + 9]);
        if (d > maxb) maxb = d;
        if (d > 5e-3) badb++;
      }
    }
    printf("GSUR batched-vs-percell: %d vectors, max |dlog10| = %.3e, "
           "violations = %d\n", n, maxb, badb);
    bad += badb;
  }
  return (bad == 0) ? 0 : 1;
}
#endif
