/***********************************************************************
/
/  GRID CLASS (WRAP THE GRACKLE CHEMISTRY SOLVER)
/
/  written by: Britton Smith
/  date:       April, 2013
/  modified1:
/
/  PURPOSE: Solve chemistry and cooling with grackle.
/
/  RETURNS:
/    SUCCESS or FAIL
/
************************************************************************/

#include "preincludes.h"
#include "EnzoTiming.h"     /* GRACKLE_TIMER: performance.out section */
#include "GrackleSurrogate.h"  /* phase-3 ML chemistry surrogate */
#include "performance.h"
#include "macros_and_parameters.h"
#include "typedefs.h"
#include "global_data.h"
#include "Fluxes.h"
#include "GridList.h"
#include "ExternalBoundary.h"
#include "Grid.h"
#include "CosmologyParameters.h"
#include "phys_constants.h"

/* function prototypes */

int CosmologyComputeExpansionFactor(FLOAT time, FLOAT *a, FLOAT *dadt);
int GetUnits(float *DensityUnits, float *LengthUnits,
	     float *TemperatureUnits, float *TimeUnits,
	     float *VelocityUnits, FLOAT Time);
int FindField(int field, int farray[], int numfields);

/* === GRACKLE_TIMER: chemistry wall-time accounting ====================
   (ML-surrogate project, 2026-07-03.) Accumulates per-rank wall time
   spent inside grackle's solve_chemistry. Rank 0 prints a progress line
   at most once per GRACKLE_TIMER_INTERVAL seconds; every rank prints one
   final summary at exit (incl. chemistry fraction of wall time since the
   first call). Detailed per-cycle record: performance.out section
   "GrackleWrapper". Delete this block and the stamps around
   solve_chemistry to remove. */
#include <sys/time.h>
#include <stdlib.h>
#define GRACKLE_TIMER_INTERVAL 1800.0   /* seconds of wall time */
static double gr_time = 0.0, gr_t_first = -1.0, gr_t_lastprint = -1.0;
static long long gr_calls = 0, gr_cells = 0;
static double gr_wt(void)
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec + 1.0e-6 * (double)tv.tv_usec;
}
static void gr_report(void)
{
  double wall = gr_wt() - gr_t_first;
  if (gr_cells > 0 && wall > 0.0)
    fprintf(stderr, "GRACKLE_TIMER final P%"ISYM": %.4e s chem / %.4e s "
            "wall-since-first-call = %.2f%% | %lld calls, %lld cells, "
            "%.2f us/cell\n", MyProcessorNumber, gr_time, wall,
            100.0 * gr_time / wall, gr_calls, gr_cells,
            1.0e6 * gr_time / (double)gr_cells);
}
/* === end GRACKLE_TIMER helpers ======================================== */

int grid::GrackleWrapper()
{

#ifdef USE_GRACKLE
  if (grackle_data->use_grackle == FALSE)
    return SUCCESS;

  if (ProcessorNumber != MyProcessorNumber)
    return SUCCESS;

  LCAPERF_START("grid_GrackleWrapper");

  int DeNum, HINum, HIINum, HeINum, HeIINum, HeIIINum, HMNum, H2INum, H2IINum,
      DINum, DIINum, HDINum, DensNum, GENum, Vel1Num, Vel2Num, Vel3Num, TENum;

  double dt_cool = dtFixed;
#ifdef TRANSFER
  dt_cool = (grackle_data->radiative_transfer_intermediate_step == TRUE) ? dtPhoton : dtFixed;
#endif
  
  /* Compute the size of the fields. */
 
  int i;
  int size = 1;
  for (int dim = 0; dim < GridRank; dim++)
    size *= GridDimension[dim];

  Eint32 *g_grid_dimension, *g_grid_start, *g_grid_end;
  g_grid_dimension = new Eint32[GridRank];
  g_grid_start = new Eint32[GridRank];
  g_grid_end = new Eint32[GridRank];
  for (i = 0; i < GridRank; i++) {
    g_grid_dimension[i] = (Eint32) GridDimension[i];
    g_grid_start[i] = (Eint32) GridStartIndex[i];
    g_grid_end[i] = (Eint32) GridEndIndex[i];
  }
 
  /* Find fields: density, total energy, velocity1-3. */
 
  if (this->IdentifyPhysicalQuantities(DensNum, GENum, Vel1Num, Vel2Num,
				       Vel3Num, TENum) == FAIL) {
    ENZO_FAIL("Error in IdentifyPhysicalQuantities.\n");
  }
 
  /* Find Multi-species fields. */

  DeNum = HINum = HIINum = HeINum = HeIINum = HeIIINum = HMNum = H2INum = 
    H2IINum = DINum = DIINum = HDINum = 0;
 
  if (MultiSpecies)
    if (IdentifySpeciesFields(DeNum, HINum, HIINum, HeINum, HeIINum, HeIIINum,
		      HMNum, H2INum, H2IINum, DINum, DIINum, HDINum) == FAIL) {
      ENZO_FAIL("Error in grid->IdentifySpeciesFields.\n");
    }
 
  /* Get easy to handle pointers for each variable. */
 
  float *density     = BaryonField[DensNum];
  float *totalenergy = BaryonField[TENum];
  float *gasenergy   = BaryonField[GENum];
  float *velocity1   = BaryonField[Vel1Num];
  float *velocity2   = BaryonField[Vel2Num];
  float *velocity3   = BaryonField[Vel3Num];

  float *volumetric_heating_rate = NULL;
  float *specific_heating_rate   = NULL;

  /* Compute the cooling time. */

  FLOAT a = 1.0, dadt, CurrentRedshift = 0.0, CurrentCMBTemperature = 0.0;  //#####
  float TemperatureUnits = 1, DensityUnits = 1, LengthUnits = 1,
    VelocityUnits = 1, TimeUnits = 1, aUnits = 1;

  GetUnits(&DensityUnits, &LengthUnits, &TemperatureUnits,
	   &TimeUnits, &VelocityUnits, Time);
  if (ComovingCoordinates) {
    CosmologyComputeExpansionFactor(Time+0.5*dt_cool, &a, &dadt);
    CurrentRedshift = (1 + InitialRedshift)/a - 1;  //#####
    CurrentCMBTemperature = 2.73 * (1.0 + CurrentRedshift);  //##### 
    // printf("CurrentCMBTemperature = %"FSYM"\n", CurrentCMBTemperature);  //#####

    aUnits = 1.0/(1.0 + InitialRedshift);
  } else if (RadiationFieldRedshift > -1){
    a        = 1.0 / (1.0 + RadiationFieldRedshift);
    aUnits   = 1.0;
  }
  float afloat = float(a);

  /* Update units. */

  code_units grackle_units;
  grackle_units.comoving_coordinates = (Eint32) ComovingCoordinates;
  grackle_units.density_units        = (double) DensityUnits;
  grackle_units.length_units         = (double) LengthUnits;
  grackle_units.time_units           = (double) TimeUnits;
  grackle_units.velocity_units       = (double) VelocityUnits;
  grackle_units.a_units              = (double) aUnits;
  grackle_units.a_value              = (double) a;

  /* Metal cooling codes. */
 
  int MetalNum = 0, SNColourNum = 0;
  int MetalFieldPresent = FALSE;

  // First see if there's a metal field (so we can conserve species in
  // the solver)
  MetalNum = FindField(Metallicity, FieldType, NumberOfBaryonFields);
  SNColourNum = FindField(SNColour, FieldType, NumberOfBaryonFields);
  MetalFieldPresent = (MetalNum != -1 || SNColourNum != -1);

  // Double check if there's a metal field when we have metal cooling
  if (MetalCooling && MetalFieldPresent == FALSE) {
    if (debug)
      fprintf(stderr, "Warning: No metal field found.  Turning OFF MetalCooling.\n");
    MetalCooling = FALSE;
    MetalNum = 0;
  }

  /* If both metal fields (Pop I/II and III) exist, create a field
     that contains their sum */

  float *MetalPointer = NULL;
  float *TotalMetals = NULL;

  if (MetalNum != -1 && SNColourNum != -1) {
    TotalMetals = new float[size];
    for (i = 0; i < size; i++)
      TotalMetals[i] = BaryonField[MetalNum][i] + BaryonField[SNColourNum][i];
    MetalPointer = TotalMetals;
  } // ENDIF both metal types
  else {
    if (MetalNum != -1)
      MetalPointer = BaryonField[MetalNum];
    else if (SNColourNum != -1)
      MetalPointer = BaryonField[SNColourNum];
  } // ENDELSE both metal types
 
  int temp_thermal = FALSE;
  float *thermal_energy;
  if ( UseMHD ){
    iBx = FindField(Bfield1, FieldType, NumberOfBaryonFields);
    iBy = FindField(Bfield2, FieldType, NumberOfBaryonFields);
    iBz = FindField(Bfield3, FieldType, NumberOfBaryonFields);  
  }

  if (HydroMethod==Zeus_Hydro) {
    thermal_energy = BaryonField[TENum];
  }
  else if (DualEnergyFormalism) {
    thermal_energy = BaryonField[GENum];
  }
  else {
    temp_thermal = TRUE;
    thermal_energy = new float[size];
    for (i = 0; i < size; i++) {
      thermal_energy[i] = BaryonField[TENum][i] - 
        0.5 * POW(BaryonField[Vel1Num][i], 2.0);
      if(GridRank > 1)
        thermal_energy[i] -= 0.5 * POW(BaryonField[Vel2Num][i], 2.0);
      if(GridRank > 2)
        thermal_energy[i] -= 0.5 * POW(BaryonField[Vel3Num][i], 2.0);

      if( UseMHD ) {
        thermal_energy[i] -= 0.5 * (POW(BaryonField[iBx][i], 2.0) + 
                                    POW(BaryonField[iBy][i], 2.0) + 
                                    POW(BaryonField[iBz][i], 2.0)) / 
          BaryonField[DensNum][i];
      }
    } // for (int i = 0; i < size; i++)
  }

  //
  // Put code here to assign fields to volumetric or specific
  // heating rate pointers
  //

  /* set up grackle fields object */
  grackle_field_data my_fields;

  my_fields.grid_rank = (Eint32) GridRank;
  my_fields.grid_dimension = g_grid_dimension;
  my_fields.grid_start     = g_grid_start;
  my_fields.grid_end       = g_grid_end;
  my_fields.grid_dx        = this->CellWidth[0][0];

  /* now add in the baryon fields */
  my_fields.density         = density;
  my_fields.internal_energy = thermal_energy;
  my_fields.x_velocity      = velocity1;
  my_fields.y_velocity      = velocity2;
  my_fields.z_velocity      = velocity3;
  my_fields.HI_density      = BaryonField[HINum];
  my_fields.HII_density     = BaryonField[HIINum];
  my_fields.HeI_density     = BaryonField[HeINum];
  my_fields.HeII_density    = BaryonField[HeIINum];
  my_fields.HeIII_density   = BaryonField[HeIIINum];
  my_fields.e_density       = BaryonField[DeNum];

  my_fields.HM_density      = BaryonField[HMNum];
  my_fields.H2I_density     = BaryonField[H2INum];
  my_fields.H2II_density    = BaryonField[H2IINum];

  my_fields.DI_density      = BaryonField[DINum];
  my_fields.DII_density     = BaryonField[DIINum];
  my_fields.HDI_density     = BaryonField[HDINum];

  my_fields.metal_density   = MetalPointer;

  my_fields.volumetric_heating_rate = volumetric_heating_rate;
  my_fields.specific_heating_rate   = specific_heating_rate;

#ifdef TRANSFER
  /* Find RT fields */
  int kphHINum, kphHeINum, kphHeIINum, kdissH2INum,
        gammaNum, kphHMNum, kdissH2IINum;

  IdentifyRadiativeTransferFields(kphHINum, gammaNum, kphHeINum,
                                  kphHeIINum, kdissH2INum, kphHMNum, kdissH2IINum);

  /* unit conversion from Enzo RT units to CGS */
  float rtunits = erg_eV / TimeUnits;

  if( RadiativeTransfer ){
    my_fields.RT_HI_ionization_rate   = BaryonField[kphHINum];

    if (RadiativeTransferHydrogenOnly == FALSE){
      my_fields.RT_HeI_ionization_rate  = BaryonField[kphHeINum];
      my_fields.RT_HeII_ionization_rate = BaryonField[kphHeIINum];
    }

    if (MultiSpecies > 1)
      my_fields.RT_H2_dissociation_rate = BaryonField[kdissH2INum];

    /* need to convert to CGS units */
    for( i = 0; i < size; i++) BaryonField[gammaNum][i] *= rtunits;

    my_fields.RT_heating_rate = BaryonField[gammaNum];
    

  }
#endif // TRANSFER

  /* Call the chemistry solver. */

  double gr_t0 = gr_wt();                              /* GRACKLE_TIMER */
  if (gr_t_first < 0.0) {
    gr_t_first = gr_t0;
    gr_t_lastprint = gr_t0;
    atexit(gr_report);
  }
  TIMER_START("GrackleWrapper");   /* section in performance.out */

  /* === GRACKLE-SURROGATE hook (phase-3 v0, ML-surrogate project) =====
     Set GSUR_WEIGHTS=/path/to/surrogate_weights.bin in the environment
     to replace grackle's solve_chemistry with the ML surrogate.
     Optional GSUR_REFRESH=N: each grid-solve has probability 1/N of
     using real grackle instead. DIAGNOSTIC ONLY — measured 2026-07-06:
     this does NOT bound the surrogate's slow drift (drift lives in
     quasi-conserved composition directions grackle does not restore);
     useful for A/B-testing the two solvers in one run, not for accuracy.
     v0 limits: MultiSpecies==2, no RT coupling, per-cell CPU loop.
     GRACKLE_TIMER/performance.out time whichever solver runs, so the
     surrogate's in-situ cost is measured by the same instrumentation. */
  static int gsur_on = -1;
  static double gsur_refresh_p = 0.0;
  static unsigned long long gsur_rng = 88172645463325252ULL; /* private */
  if (gsur_on < 0) {
    const char *gsur_wf = getenv("GSUR_WEIGHTS");
    const char *gsur_rf = getenv("GSUR_REFRESH");
    gsur_on = 0;
    if (gsur_wf != NULL) {
      if (MultiSpecies == 2 && GrackleSurrogateLoad(gsur_wf) == 1)
        gsur_on = 1;
      else
        fprintf(stderr, "GSUR: disabled (load failed or MultiSpecies!=2);"
                " falling back to grackle.\n");
    }
    if (gsur_on == 1 && gsur_rf != NULL && atof(gsur_rf) > 0.0) {
      gsur_refresh_p = 1.0 / atof(gsur_rf);
      gsur_rng ^= (unsigned long long) (MyProcessorNumber * 2654435761UL + 1);
      fprintf(stderr, "GSUR: hybrid refresh enabled, grackle every ~%s"
              " grid-solves per cell on average.\n", gsur_rf);
    }
  }

  int gsur_use = (gsur_on == 1);
  if (gsur_use && gsur_refresh_p > 0.0) {
    gsur_rng ^= gsur_rng << 13;                    /* xorshift64 */
    gsur_rng ^= gsur_rng >> 7;
    gsur_rng ^= gsur_rng << 17;
    if ((double) (gsur_rng >> 11) / 9007199254740992.0 < gsur_refresh_p)
      gsur_use = 0;                                /* grackle this call */
  }

  if (gsur_use == 1) {
    double *s_frac = new double[(size_t) size * 9];
    double *s_e = new double[size];
    double *s_nH = new double[size];
    double *s_lZ = new double[size];
    const double v2 = (double) VelocityUnits * (double) VelocityUnits;
    const double mh_cgs = 1.67262171e-24;
    /* logZ input must use the same solar normalization the training data
       used; the training generator reads it from the grackle config, so
       take it from the live grackle_data (parameter file value, e.g.
       0.02041 in production vs grackle default 0.01295). */
    const double solar_z = (double) grackle_data->SolarMetalFractionByMass;
    float *spf[9] = {BaryonField[HINum], BaryonField[HIINum],
                     BaryonField[HMNum], BaryonField[H2INum],
                     BaryonField[H2IINum], BaryonField[HeINum],
                     BaryonField[HeIINum], BaryonField[HeIIINum],
                     BaryonField[DeNum]};
    int sp;
    for (i = 0; i < size; i++) {
      double rho = (double) BaryonField[DensNum][i];
      for (sp = 0; sp < 9; sp++)
        s_frac[(size_t) i * 9 + sp] = (double) spf[sp][i] / rho;
      double nH_code = (double) spf[0][i] + spf[1][i] + spf[2][i]
        + spf[3][i] + spf[4][i];
      s_nH[i] = nH_code * (double) DensityUnits / mh_cgs;
      s_e[i] = (double) thermal_energy[i] * v2;
      double fmz = (MetalFieldPresent && MetalPointer != NULL)
        ? (double) MetalPointer[i] / rho : 0.0;
      s_lZ[i] = (fmz > 1e-12) ? log10(fmz / solar_z) : -10.0;
    }
    if (GrackleSurrogateSolve(size, s_frac, s_e, s_nH,
                              (double) dt_cool * (double) TimeUnits,
                              (double) CurrentRedshift, s_lZ) != 1) {
      fprintf(stderr, "Error in GrackleSurrogateSolve.\n");
      TIMER_STOP("GrackleWrapper");
      delete [] s_frac; delete [] s_e; delete [] s_nH; delete [] s_lZ;
      return FAIL;
    }
    for (i = 0; i < size; i++) {
      double rho = (double) BaryonField[DensNum][i];
      for (sp = 0; sp < 9; sp++)
        spf[sp][i] = (float) (s_frac[(size_t) i * 9 + sp] * rho);
      thermal_energy[i] = (float) (s_e[i] / v2);
    }
    delete [] s_frac; delete [] s_e; delete [] s_nH; delete [] s_lZ;

  } else {

  if (solve_chemistry(&grackle_units, &my_fields, (double) dt_cool) == FAIL){
    fprintf(stderr, "Error in Grackle solve_chemistry.\n");
    TIMER_STOP("GrackleWrapper");
    return FAIL;
  }

  }  /* end surrogate/grackle switch */

  TIMER_STOP("GrackleWrapper");
  gr_time += gr_wt() - gr_t0;                          /* GRACKLE_TIMER */
  gr_calls++;
  gr_cells += (long long) size;
  if (MyProcessorNumber == 0 &&
      gr_wt() - gr_t_lastprint > GRACKLE_TIMER_INTERVAL) {
    gr_t_lastprint = gr_wt();
    fprintf(stderr, "GRACKLE_TIMER P%"ISYM": %.4e s chem in %.4e s wall "
            "(%.2f%%) / %lld calls / %lld cells (%.2f us/cell)\n",
            MyProcessorNumber, gr_time, gr_wt() - gr_t_first,
            100.0 * gr_time / (gr_wt() - gr_t_first), gr_calls, gr_cells,
            1.0e6 * gr_time / (double)gr_cells);
  }

  if (HydroMethod != Zeus_Hydro) {
    for (i = 0; i < size; i++) {

      //##### Test for agora-cgm+clumps to impose constant CMB temperature floor by Ji-hoon Kim on Aug. 20, 2020 
      //##### This is different from how Grackle acts when CMBTemperatureFloor = 1 (namely, a heating by Cooling_net(T) = Cooling_table(T) - Cooling_table(T_CMB)) 
      //##### Modified by Hyeonyong_Kim on 2026-06-09 to use the local mean molecular weight for MultiSpecies > 0.
      //##### Modified by Hyeonyong_Kim on 2026-06-11 to add an independent Enzo hard-floor switch.
      //##### cf. in Grid_ComputePressure.C 
      //#####     pressure[i] = (Gamma - 1.0)*density*gas_energy;  
      //#####     in Grid_ComputeTemperatureField.C
      //#####     temperature[i] = max((TemperatureUnits*temperature[i]*mol_weight/max(BaryonField[DensNum][i], tiny_number)), min_temperature);  

      if ((CloudyCoolingData.EnzoHardCMBTemperatureFloor == 1) &&
          (ComovingCoordinates == 1)) {
        float inverse_mu = 1.0 / Mu;

        if (MultiSpecies > 0) {
          float number_density =
            0.25*(BaryonField[HeINum][i] + BaryonField[HeIINum][i] +
                  BaryonField[HeIIINum][i]) +
            BaryonField[HINum][i] + BaryonField[HIINum][i] +
            BaryonField[DeNum][i];

          if (MultiSpecies > 1)
            number_density += BaryonField[HMNum][i] +
              0.5*(BaryonField[H2INum][i] + BaryonField[H2IINum][i]);

          if (MetalFieldPresent)
            number_density += MetalPointer[i] / 16.0;

          inverse_mu = max(number_density, tiny_number) /
            max(BaryonField[DensNum][i], tiny_number);
        }

        const float cmb_energy_floor = CurrentCMBTemperature * inverse_mu /
          (Gamma - 1.0) / TemperatureUnits;
        thermal_energy[i] = max(thermal_energy[i], cmb_energy_floor);
      }

      BaryonField[TENum][i] = thermal_energy[i] +
        0.5 * POW(BaryonField[Vel1Num][i], 2.0);
      if(GridRank > 1)
        BaryonField[TENum][i] += 0.5 * POW(BaryonField[Vel2Num][i], 2.0);
      if(GridRank > 2)
        BaryonField[TENum][i] += 0.5 * POW(BaryonField[Vel3Num][i], 2.0);

      if( UseMHD ) {
        BaryonField[TENum][i] += 0.5 * (POW(BaryonField[iBx][i], 2.0) + 
                                        POW(BaryonField[iBy][i], 2.0) + 
                                        POW(BaryonField[iBz][i], 2.0)) / 
          BaryonField[DensNum][i];
      }

    } // for (int i = 0; i < size; i++)
  } // if (HydroMethod != Zeus_Hydro)

  if (temp_thermal == TRUE) {
    delete [] thermal_energy;
  }

#ifdef TRANSFER
  if (RadiativeTransfer){
    /* convert the RT units back to Enzo */
    for(i = 0; i < size; i ++) BaryonField[gammaNum][i] /= rtunits;

  }
#endif TRANSFER


  delete [] TotalMetals;
  delete [] g_grid_dimension;
  delete [] g_grid_start;
  delete [] g_grid_end;

  LCAPERF_STOP("grid_GrackleWrapper");

#endif
  return SUCCESS;
}
