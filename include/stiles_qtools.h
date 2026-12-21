/**
 * @file stiles_qtools.h
 * @brief The q-tools, exported by libqtools.
 *
 * libqtools carries its own copy of sTiles, hidden, so a q-tool never touches
 * the settings or the objects of a libstiles loaded in the same process.
 * macOS: each library embeds its own OpenMP runtime; a program that loads both
 * sets KMP_DUPLICATE_LIB_OK=TRUE before loading the second.
 *
 * @author
 *   Esmail Abdul Fattah<br>
 *   esmail.abdulfattah@kaust.edu.sa
 */

#ifndef _STILES_QTOOLS_HEADER_H_
#define _STILES_QTOOLS_HEADER_H_

#ifdef __cplusplus
extern "C" {
#endif

//==============================================================================
// q-tools: one call each, no handle. Q as m triplets (i, j, v), 0-based, values
// from i <= j; constraints A (nc x n, column-major) x = e. Return 0 with
// warnings in msg, or 1 with the error in msg. ordering: 9 parallel METIS (the
// usual choice), 1 RCM, 2 METIS, 3 SCOTCH, 4 ASCOTCH, 5 FSCOTCH, 6 AMD, 7 CAMD,
// 8 COLAMD; several digits (e.g. 167) take the best of those; 0 sTiles chooses.
//==============================================================================

/** Q X = B (method 0), L X = B (1) or L^T X = B (2); B is overwritten. */
int sTiles_qsolve(int n, const int* i, const int* j, const double* v, long long m, double* B, int nrhs,
                  int method, int cores, int ordering, char* msg, int msglen);
/** Q^-1 (constrained if nc > 0) on Q's lower pattern; outputs hold m + n entries. */
int sTiles_qinv(int n, const int* i, const int* j, const double* v, long long m, const double* A, int nc,
                int cores, int ordering, int* out_row, int* out_col, double* out_val, long long* nout, char* msg,
                int msglen);
/** ns samples of N(mu + Q^-1 b, Q^-1), their log densities and the mean; seed 0 = from the system. */
int sTiles_qsample(int n, const int* i, const int* j, const double* v, long long m, int ns, const double* b,
                   const double* mu, const double* A, const double* e, int nc, const double* given,
                   unsigned long seed, int cores, int ordering, double* x, double* logdens, double* mean,
                   char* msg, int msglen);
/** sTiles_qsample for ng Gaussians on one pattern, side by side (values of k at v + k m). */
int sTiles_qsample_many(int n, const int* i, const int* j, long long m, int ng, const double* v, const int* ns,
                        const double* b, const double* mu, const double* A, const double* e, int nc,
                        unsigned long seed, int cores, int ordering, double* x, double* logdens, double* mean,
                        char* msg, int msglen);
/** log|Q + d[k] I| for k < nd (constrained if nc > 0). */
int sTiles_qlogdet(int n, const int* i, const int* j, const double* v, long long m, const double* d, int nd,
                   const double* A, int nc, int cores, int ordering, double* out, char* msg, int msglen);
/** The ordering of Q (perm: old -> new, iperm: new -> old) and its name. */
int sTiles_qreordering(int n, const int* i, const int* j, long long m, int cores, int ordering, int* perm,
                       int* iperm, char* name, int namelen, char* msg, int msglen);

#ifdef __cplusplus
}
#endif

#endif /* _STILES_QTOOLS_HEADER_H_ */
