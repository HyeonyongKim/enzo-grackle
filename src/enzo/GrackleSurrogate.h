#ifndef GRACKLE_SURROGATE_H
#define GRACKLE_SURROGATE_H
/* ML chemistry surrogate (phase-3 v0). Fractions are mass fractions of
   total density in gsurr species order (HI HII HM H2I H2II HeI HeII
   HeIII de); e in erg/g; one dt per call (grackle convention). Arrays
   are modified in place. Returns 1 on success. */
int GrackleSurrogateLoad(const char *path);
int GrackleSurrogateSolve(int n, double *frac, double *e_cgs,
                          const double *nH_cgs, double dt_s, double z,
                          const double *logZ);
#endif
