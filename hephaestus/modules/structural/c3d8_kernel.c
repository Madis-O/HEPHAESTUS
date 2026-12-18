/* c3d8_kernel.c  C99 + OpenMP matrix-free 3D hex FEA & geometric multigrid kernels
 * 8-color element sweeps give zero-atomic-contention matvec/diag and zero global K in RAM.
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define HEPH_EXPORT __declspec(dllexport)
#else
#define HEPH_EXPORT
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#define HEPH_RESTRICT __restrict
#else
#define HEPH_RESTRICT restrict
#endif

HEPH_EXPORT int c3d8_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

/* batch rebalance hook: change OMP thread count mid-run (next parallel region picks it up) */
HEPH_EXPORT void c3d8_set_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

static inline int node_idx(int ix, int iy, int iz, int nnx, int nny) {
    return ix + nnx * (iy + nny * iz);
}

static inline int elem_idx(int ex, int ey, int ez, int nx, int ny) {
    return ex + nx * (ey + ny * ez);
}

static inline void elem_nodes(
    int ex, int ey, int ez, int nnx, int nny, int out_n[8]
) {
    out_n[0] = node_idx(ex,     ey,     ez,     nnx, nny);
    out_n[1] = node_idx(ex + 1, ey,     ez,     nnx, nny);
    out_n[2] = node_idx(ex + 1, ey + 1, ez,     nnx, nny);
    out_n[3] = node_idx(ex,     ey + 1, ez,     nnx, nny);
    out_n[4] = node_idx(ex,     ey,     ez + 1, nnx, nny);
    out_n[5] = node_idx(ex + 1, ey,     ez + 1, nnx, nny);
    out_n[6] = node_idx(ex + 1, ey + 1, ez + 1, nnx, nny);
    out_n[7] = node_idx(ex,     ey + 1, ez + 1, nnx, nny);
}

static inline void wht8_1d(double v[8]) {
    const double a0 = v[0] + v[1], a1 = v[0] - v[1];
    const double a2 = v[2] + v[3], a3 = v[2] - v[3];
    const double a4 = v[4] + v[5], a5 = v[4] - v[5];
    const double a6 = v[6] + v[7], a7 = v[6] - v[7];

    const double b0 = a0 + a2, b2 = a0 - a2;
    const double b1 = a1 + a3, b3 = a1 - a3;
    const double b4 = a4 + a6, b6 = a4 - a6;
    const double b5 = a5 + a7, b7 = a5 - a7;

    v[0] = b0 + b4; v[4] = b0 - b4;
    v[1] = b1 + b5; v[5] = b1 - b5;
    v[2] = b2 + b6; v[6] = b2 - b6;
    v[3] = b3 + b7; v[7] = b3 - b7;
}

static void ke_unit_to_wh8(const double *HEPH_RESTRICT ke_unit, double B[8][9]) {
    static const int lex[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    static const int shift[3] = {1, 2, 4};
    for (int c = 0; c < 3; ++c) {
        for (int d = 0; d < 3; ++d) {
            double M[8][8];
            for (int j = 0; j < 8; ++j) {
                const int rc = 3 * lex[j] + c;
                const double *row = ke_unit + 24 * rc;
                for (int k = 0; k < 8; ++k) {
                    M[j][k] = row[3 * lex[k] + d];
                }
                wht8_1d(M[j]);
            }
            for (int md = 0; md < 8; ++md) {
                double col[8];
                for (int j = 0; j < 8; ++j) col[j] = M[j][md];
                wht8_1d(col);
                for (int mc = 0; mc < 8; ++mc) M[mc][md] = col[mc];
            }
            for (int r = 0; r < 8; ++r) {
                B[r][3 * c + d] = (1.0 / 64.0) * M[r ^ shift[c]][r ^ shift[d]];
            }
        }
    }
}

static inline void wh8_apply_local(
    const double *HEPH_RESTRICT wh8,
    double Ee,
    double wx[8], double wy[8], double wz[8]
) {
    wht8_1d(wx);
    wht8_1d(wy);
    wht8_1d(wz);
    double qx[8], qy[8], qz[8];
    for (int r = 0; r < 8; ++r) {
        const double *br = wh8 + 9 * r;
        const double vx = wx[r ^ 1];
        const double vy = wy[r ^ 2];
        const double vz = wz[r ^ 4];
        qx[r ^ 1] = Ee * (br[0] * vx + br[1] * vy + br[2] * vz);
        qy[r ^ 2] = Ee * (br[3] * vx + br[4] * vy + br[5] * vz);
        qz[r ^ 4] = Ee * (br[6] * vx + br[7] * vy + br[8] * vz);
    }
    wht8_1d(qx);
    wht8_1d(qy);
    wht8_1d(qz);
    for (int j = 0; j < 8; ++j) {
        wx[j] = qx[j];
        wy[j] = qy[j];
        wz[j] = qz[j];
    }
}

HEPH_EXPORT void c3d8_ke_to_wh8(
    const double *HEPH_RESTRICT ke_unit,
    double *HEPH_RESTRICT out_wh8
) {
    double B[8][9];
    ke_unit_to_wh8(ke_unit, B);
    for (int r = 0; r < 8; ++r) {
        for (int k = 0; k < 9; ++k) {
            out_wh8[9 * r + k] = B[r][k];
        }
    }
}

HEPH_EXPORT void c3d8_ke_wh8_apply(
    const double *HEPH_RESTRICT ke_unit,
    double Ee,
    const double *HEPH_RESTRICT ue,
    double *HEPH_RESTRICT ye
) {
    static const int lex[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    double B[8][9];
    ke_unit_to_wh8(ke_unit, B);
    double wx[8], wy[8], wz[8];
    for (int j = 0; j < 8; ++j) {
        const int base = 3 * lex[j];
        wx[j] = ue[base + 0];
        wy[j] = ue[base + 1];
        wz[j] = ue[base + 2];
    }
    wh8_apply_local(&B[0][0], Ee, wx, wy, wz);
    for (int j = 0; j < 8; ++j) {
        const int base = 3 * lex[j];
        ye[base + 0] = wx[j];
        ye[base + 1] = wy[j];
        ye[base + 2] = wz[j];
    }
}

/* Body of c3d8_matvec; expects fixed DOFs of x == 0 and runs inside `#pragma omp parallel`. */
static inline void matvec_omp_body(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT y,
    const uint8_t *HEPH_RESTRICT free_mask
) {
    const int nnx = nx + 1;
    const int nny = ny + 1;
    const int nxy = nnx * nny;
    const int n_dof = 3 * nxy * (nz + 1);
    const int off[8] = {
        0,
        3,
        3 * nnx,
        3 * (nnx + 1),
        3 * nxy,
        3 * (nxy + 1),
        3 * (nxy + nnx),
        3 * (nxy + nnx + 1),
    };
    int i;
    #pragma omp for schedule(static)
    for (i = 0; i < n_dof; ++i) {
        y[i] = 0.0;
    }

    // 8-color sweep: stride-2 elements never share a corner node, so zero write races
    for (int cz = 0; cz < 2; ++cz) {
        const int n_ez = (nz > cz) ? ((nz - 1 - cz) / 2 + 1) : 0;
        for (int cy = 0; cy < 2; ++cy) {
            const int n_ey = (ny > cy) ? ((ny - 1 - cy) / 2 + 1) : 0;
            const int n_pairs = n_ez * n_ey;
            if (n_pairs <= 0) continue;
            for (int cx = 0; cx < 2; ++cx) {
                int p_idx;
                #pragma omp for schedule(static)
                for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
                    const int ez = cz + 2 * (p_idx / n_ey);
                    const int ey = cy + 2 * (p_idx % n_ey);
                    const int row_elem_base = nx * (ey + ny * ez);
                    const int row_node_base = nnx * (ey + nny * ez);
                    for (int ex = cx; ex < nx; ex += 2) {
                        const double Ee = E_elem[ex + row_elem_base];
                        const int base0 = 3 * (ex + row_node_base);
                        const double *xb = x + base0;
                        double *yb = y + base0;

                        double wx[8], wy[8], wz[8];
                        for (int j = 0; j < 8; ++j) {
                            const double *xp = xb + off[j];
                            wx[j] = xp[0];
                            wy[j] = xp[1];
                            wz[j] = xp[2];
                        }
                        wh8_apply_local(wh8, Ee, wx, wy, wz);
                        for (int j = 0; j < 8; ++j) {
                            double *yp = yb + off[j];
                            yp[0] += wx[j];
                            yp[1] += wy[j];
                            yp[2] += wz[j];
                        }
                    }
                }
            }
        }
    }

    int k;
    #pragma omp for schedule(static)
    for (k = 0; k < n_dof; ++k) {
        if (!free_mask[k]) y[k] = 0.0;
    }
}

HEPH_EXPORT void c3d8_matvec(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT y,
    const uint8_t *HEPH_RESTRICT free_mask
) {
    #pragma omp parallel
    {
        matvec_omp_body(nx, ny, nz, wh8, E_elem, x, y, free_mask);
    }
}

static inline void invert_3x3_masked(double *m, uint8_t f0, uint8_t f1, uint8_t f2) {
    if (!f0 && !f1 && !f2) {
        for (int k = 0; k < 9; ++k) m[k] = 0.0;
        return;
    }
    if (!f0) { m[0] = 1.0; m[1] = 0.0; m[2] = 0.0; m[3] = 0.0; m[6] = 0.0; }
    if (!f1) { m[4] = 1.0; m[1] = 0.0; m[3] = 0.0; m[5] = 0.0; m[7] = 0.0; }
    if (!f2) { m[8] = 1.0; m[2] = 0.0; m[5] = 0.0; m[6] = 0.0; m[7] = 0.0; }

    const double a00 = m[0], a01 = m[1], a02 = m[2];
    const double a10 = m[3], a11 = m[4], a12 = m[5];
    const double a20 = m[6], a21 = m[7], a22 = m[8];

    const double c00 =  (a11 * a22 - a12 * a21);
    const double c01 = -(a10 * a22 - a12 * a20);
    const double c02 =  (a10 * a21 - a11 * a20);
    const double c10 = -(a01 * a22 - a02 * a21);
    const double c11 =  (a00 * a22 - a02 * a20);
    const double c12 = -(a00 * a21 - a01 * a20);
    const double c20 =  (a01 * a12 - a02 * a11);
    const double c21 = -(a00 * a12 - a02 * a10);
    const double c22 =  (a00 * a11 - a01 * a10);

    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (det <= 0.0) {
        for (int k = 0; k < 9; ++k) m[k] = 0.0;
        return;
    }
    const double inv_det = 1.0 / det;
    m[0] = f0 ? c00 * inv_det : 0.0;
    m[1] = (f0 && f1) ? c10 * inv_det : 0.0;
    m[2] = (f0 && f2) ? c20 * inv_det : 0.0;
    m[3] = (f1 && f0) ? c01 * inv_det : 0.0;
    m[4] = f1 ? c11 * inv_det : 0.0;
    m[5] = (f1 && f2) ? c21 * inv_det : 0.0;
    m[6] = (f2 && f0) ? c02 * inv_det : 0.0;
    m[7] = (f2 && f1) ? c12 * inv_det : 0.0;
    m[8] = f2 ? c22 * inv_det : 0.0;
}

HEPH_EXPORT void c3d8_block_diag_inv(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT ke_unit,
    const double *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    double *HEPH_RESTRICT d_inv
) {
    const int nnx = nx + 1;
    const int nny = ny + 1;
    const int n_nodes = nnx * nny * (nz + 1);

    // extract the 3x3 diagonal block for each local node a=0..7 from Ke_unit
    double blk_unit[8][9];
    for (int a = 0; a < 8; ++a) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                blk_unit[a][3 * r + c] = ke_unit[24 * (3 * a + r) + (3 * a + c)];
            }
        }
    }

    #pragma omp parallel
    {
        int i;
        #pragma omp for schedule(static)
        for (i = 0; i < 9 * n_nodes; ++i) {
            d_inv[i] = 0.0;
        }

        for (int cz = 0; cz < 2; ++cz) {
            const int n_ez = (nz > cz) ? ((nz - 1 - cz) / 2 + 1) : 0;
            for (int cy = 0; cy < 2; ++cy) {
                const int n_ey = (ny > cy) ? ((ny - 1 - cy) / 2 + 1) : 0;
                const int n_pairs = n_ez * n_ey;
                if (n_pairs <= 0) continue;
                for (int cx = 0; cx < 2; ++cx) {
                    int p_idx;
                    #pragma omp for schedule(static)
                    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
                        const int ez = cz + 2 * (p_idx / n_ey);
                        const int ey = cy + 2 * (p_idx % n_ey);
                        for (int ex = cx; ex < nx; ex += 2) {
                            const double Ee = E_elem[elem_idx(ex, ey, ez, nx, ny)];
                            int nids[8];
                            elem_nodes(ex, ey, ez, nnx, nny, nids);
                            for (int a = 0; a < 8; ++a) {
                                double *dst = d_inv + 9 * nids[a];
                                const double *src = blk_unit[a];
                                for (int k = 0; k < 9; ++k) {
                                    dst[k] += Ee * src[k];
                                }
                            }
                        }
                    }
                }
            }
        }

        // invert every 3x3 SPD nodal block analytically
        int nid;
        #pragma omp for schedule(static)
        for (nid = 0; nid < n_nodes; ++nid) {
            const int dbase = 3 * nid;
            invert_3x3_masked(
                d_inv + 9 * nid,
                free_mask[dbase + 0],
                free_mask[dbase + 1],
                free_mask[dbase + 2]
            );
        }
    }
}

static inline void apply_dinv_omp_body(
    int n_nodes,
    const double *HEPH_RESTRICT d_inv,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double omega
) {
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        const double *m = d_inv + 9 * nid;
        const double b0 = free_mask[db + 0] ? b[db + 0] : 0.0;
        const double b1 = free_mask[db + 1] ? b[db + 1] : 0.0;
        const double b2 = free_mask[db + 2] ? b[db + 2] : 0.0;
        x[db + 0] = free_mask[db + 0] ? omega * (m[0] * b0 + m[1] * b1 + m[2] * b2) : 0.0;
        x[db + 1] = free_mask[db + 1] ? omega * (m[3] * b0 + m[4] * b1 + m[5] * b2) : 0.0;
        x[db + 2] = free_mask[db + 2] ? omega * (m[6] * b0 + m[7] * b1 + m[8] * b2) : 0.0;
    }
}

HEPH_EXPORT void c3d8_apply_dinv(
    int n_nodes,
    const double *HEPH_RESTRICT d_inv,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double omega
) {
    #pragma omp parallel
    {
        apply_dinv_omp_body(n_nodes, d_inv, free_mask, b, x, omega);
    }
}

static inline void block_jacobi_smooth_omp_body(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    const double *HEPH_RESTRICT omegas,
    int n_sweeps,
    int reverse
) {
    const int n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    for (int s = 0; s < n_sweeps; ++s) {
        const double omega = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        matvec_omp_body(nx, ny, nz, wh8, E_elem, x, tmp_r, free_mask);
        int nid;
        #pragma omp for schedule(static)
        for (nid = 0; nid < n_nodes; ++nid) {
            const int db = 3 * nid;
            const double *m = d_inv + 9 * nid;
            const double r0 = free_mask[db + 0] ? (b[db + 0] - tmp_r[db + 0]) : 0.0;
            const double r1 = free_mask[db + 1] ? (b[db + 1] - tmp_r[db + 1]) : 0.0;
            const double r2 = free_mask[db + 2] ? (b[db + 2] - tmp_r[db + 2]) : 0.0;
            if (free_mask[db + 0]) x[db + 0] += omega * (m[0] * r0 + m[1] * r1 + m[2] * r2);
            if (free_mask[db + 1]) x[db + 1] += omega * (m[3] * r0 + m[4] * r1 + m[5] * r2);
            if (free_mask[db + 2]) x[db + 2] += omega * (m[6] * r0 + m[7] * r1 + m[8] * r2);
        }
    }
}

HEPH_EXPORT void c3d8_block_jacobi_smooth(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    double omega,
    int n_sweeps
) {
    double w_buf[16];
    for (int k = 0; k < 16; ++k) w_buf[k] = omega;
    #pragma omp parallel
    {
        for (int off = 0; off < n_sweeps; off += 16) {
            const int chunk = (n_sweeps - off < 16) ? (n_sweeps - off) : 16;
            block_jacobi_smooth_omp_body(
                nx, ny, nz, wh8, E_elem, free_mask, d_inv, b, x, tmp_r, w_buf, chunk, 0
            );
        }
    }
}

static inline int restrict_axis_1d(
    int c, int fn, int cn, int s, int f_idx[3], double w[3]
) {
    if (s == 1) {
        f_idx[0] = c;
        w[0] = 1.0;
        return 1;
    }
    if ((fn & 1) && (c == cn)) {
        f_idx[0] = fn;
        w[0] = 1.0;
        return 1;
    }
    const int fc = 2 * c;
    int cnt = 0;
    if (fc - 1 >= 0) {
        f_idx[cnt] = fc - 1;
        w[cnt] = 0.5;
        ++cnt;
    }
    f_idx[cnt] = fc;
    w[cnt] = 1.0;
    ++cnt;
    if (fc + 1 < fn) {
        f_idx[cnt] = fc + 1;
        w[cnt] = 0.5;
        ++cnt;
    }
    return cnt;
}

static inline int prolong_axis_1d(
    int f, int fn, int s, int c_idx[2], double w[2]
) {
    if (s == 1) {
        c_idx[0] = f;
        w[0] = 1.0;
        return 1;
    }
    if ((f & 1) && (f < fn)) {
        c_idx[0] = f >> 1;
        c_idx[1] = c_idx[0] + 1;
        w[0] = 0.5;
        w[1] = 0.5;
        return 2;
    }
    c_idx[0] = (f + 1) >> 1;
    w[0] = 1.0;
    return 1;
}

static inline void restrict_omp_body(
    int fnx, int fny, int fnz,
    int sx, int sy, int sz,
    const double *HEPH_RESTRICT r_fine,
    double *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    const int cnx = (sx == 2) ? ((fnx + 1) / 2) : fnx;
    const int cny = (sy == 2) ? ((fny + 1) / 2) : fny;
    const int cnz = (sz == 2) ? ((fnz + 1) / 2) : fnz;
    const int fnnx = fnx + 1, fnny = fny + 1;
    const int cnnx = cnx + 1, cnny = cny + 1, cnnz = cnz + 1;
    const int n_pairs = cnnz * cnny;

    int p_idx;
    #pragma omp for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int cz = p_idx / cnny;
        const int cy = p_idx % cnny;
        int fz_i[3], fy_i[3];
        double wz_v[3], wy_v[3];
        const int nz_cnt = restrict_axis_1d(cz, fnz, cnz, sz, fz_i, wz_v);
        const int ny_cnt = restrict_axis_1d(cy, fny, cny, sy, fy_i, wy_v);

        for (int cx = 0; cx < cnnx; ++cx) {
            int fx_i[3];
            double wx_v[3];
            const int nx_cnt = restrict_axis_1d(cx, fnx, cnx, sx, fx_i, wx_v);
            const int cb = 3 * node_idx(cx, cy, cz, cnnx, cnny);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;

            for (int kz = 0; kz < nz_cnt; ++kz) {
                const int fz = fz_i[kz];
                for (int ky = 0; ky < ny_cnt; ++ky) {
                    const int fy = fy_i[ky];
                    const double wyz = wy_v[ky] * wz_v[kz];
                    for (int kx = 0; kx < nx_cnt; ++kx) {
                        const double w = wx_v[kx] * wyz;
                        const int fb = 3 * node_idx(fx_i[kx], fy, fz, fnnx, fnny);
                        s0 += w * r_fine[fb + 0];
                        s1 += w * r_fine[fb + 1];
                        s2 += w * r_fine[fb + 2];
                    }
                }
            }
            r_coarse[cb + 0] = coarse_free_mask[cb + 0] ? s0 : 0.0;
            r_coarse[cb + 1] = coarse_free_mask[cb + 1] ? s1 : 0.0;
            r_coarse[cb + 2] = coarse_free_mask[cb + 2] ? s2 : 0.0;
        }
    }
}

HEPH_EXPORT void c3d8_restrict(
    int fnx, int fny, int fnz,
    int sx, int sy, int sz,
    const double *HEPH_RESTRICT r_fine,
    double *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    #pragma omp parallel
    {
        restrict_omp_body(fnx, fny, fnz, sx, sy, sz, r_fine, r_coarse, coarse_free_mask);
    }
}

static inline void prolong_add_omp_body(
    int fnx, int fny, int fnz,
    int sx, int sy, int sz,
    const double *HEPH_RESTRICT e_coarse,
    double *HEPH_RESTRICT x_fine,
    const uint8_t *HEPH_RESTRICT fine_free_mask
) {
    const int cnx = (sx == 2) ? ((fnx + 1) / 2) : fnx;
    const int cny = (sy == 2) ? ((fny + 1) / 2) : fny;
    const int fnnx = fnx + 1, fnny = fny + 1, fnnz = fnz + 1;
    const int cnnx = cnx + 1, cnny = cny + 1;
    const int n_pairs = fnnz * fnny;

    int p_idx;
    #pragma omp for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int fz = p_idx / fnny;
        const int fy = p_idx % fnny;
        int cz_i[2], cy_i[2];
        double wz_v[2], wy_v[2];
        const int nz_cnt = prolong_axis_1d(fz, fnz, sz, cz_i, wz_v);
        const int ny_cnt = prolong_axis_1d(fy, fny, sy, cy_i, wy_v);

        for (int fx = 0; fx < fnnx; ++fx) {
            int cx_i[2];
            double wx_v[2];
            const int nx_cnt = prolong_axis_1d(fx, fnx, sx, cx_i, wx_v);

            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int kz = 0; kz < nz_cnt; ++kz) {
                for (int ky = 0; ky < ny_cnt; ++ky) {
                    const double wyz = wy_v[ky] * wz_v[kz];
                    for (int kx = 0; kx < nx_cnt; ++kx) {
                        const double w = wx_v[kx] * wyz;
                        const int cb = 3 * node_idx(cx_i[kx], cy_i[ky], cz_i[kz], cnnx, cnny);
                        a0 += w * e_coarse[cb + 0];
                        a1 += w * e_coarse[cb + 1];
                        a2 += w * e_coarse[cb + 2];
                    }
                }
            }
            const int fb = 3 * node_idx(fx, fy, fz, fnnx, fnny);
            if (fine_free_mask[fb + 0]) x_fine[fb + 0] += a0;
            if (fine_free_mask[fb + 1]) x_fine[fb + 1] += a1;
            if (fine_free_mask[fb + 2]) x_fine[fb + 2] += a2;
        }
    }
}

HEPH_EXPORT void c3d8_prolong_add(
    int fnx, int fny, int fnz,
    int sx, int sy, int sz,
    const double *HEPH_RESTRICT e_coarse,
    double *HEPH_RESTRICT x_fine,
    const uint8_t *HEPH_RESTRICT fine_free_mask
) {
    #pragma omp parallel
    {
        prolong_add_omp_body(fnx, fny, fnz, sx, sy, sz, e_coarse, x_fine, fine_free_mask);
    }
}

HEPH_EXPORT void c3d8_elem_ce(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT u,
    double *HEPH_RESTRICT out_ce
) {
    const int nnx = nx + 1;
    const int nny = ny + 1;
    const int nxy = nnx * nny;
    const int n_pairs = nz * ny;
    const int off[8] = {
        0,
        3,
        3 * nnx,
        3 * (nnx + 1),
        3 * nxy,
        3 * (nxy + 1),
        3 * (nxy + nnx),
        3 * (nxy + nnx + 1),
    };

    int p_idx;
    #pragma omp parallel for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int ez = p_idx / ny;
        const int ey = p_idx % ny;
        const int row_elem_base = nx * (ey + ny * ez);
        const int row_node_base = nnx * (ey + nny * ez);
        for (int ex = 0; ex < nx; ++ex) {
            const double *ub = u + 3 * (ex + row_node_base);
            double wx[8], wy[8], wz[8];
            for (int j = 0; j < 8; ++j) {
                const double *up = ub + off[j];
                wx[j] = up[0];
                wy[j] = up[1];
                wz[j] = up[2];
            }
            wht8_1d(wx);
            wht8_1d(wy);
            wht8_1d(wz);
            double ce = 0.0;
            for (int r = 0; r < 8; ++r) {
                const double *br = wh8 + 9 * r;
                const double vx = wx[r ^ 1];
                const double vy = wy[r ^ 2];
                const double vz = wz[r ^ 4];
                const double tx = br[0] * vx + br[1] * vy + br[2] * vz;
                const double ty = br[3] * vx + br[4] * vy + br[5] * vz;
                const double tz = br[6] * vx + br[7] * vy + br[8] * vz;
                ce += vx * tx + vy * ty + vz * tz;
            }
            out_ce[ex + row_elem_base] = ce;
        }
    }
}

static inline void bsr3_row_dot(
    int nid,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const double *HEPH_RESTRICT x,
    double *out0, double *out1, double *out2
) {
    const int32_t k0 = indptr[nid];
    const int32_t k1 = indptr[nid + 1];
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int32_t k = k0; k < k1; ++k) {
        const double *blk = data + (size_t)k * 9;
        const double *xv = x + (size_t)indices[k] * 3;
        const double x0 = xv[0], x1 = xv[1], x2 = xv[2];
        s0 += blk[0] * x0 + blk[1] * x1 + blk[2] * x2;
        s1 += blk[3] * x0 + blk[4] * x1 + blk[5] * x2;
        s2 += blk[6] * x0 + blk[7] * x1 + blk[8] * x2;
    }
    *out0 = s0;
    *out1 = s1;
    *out2 = s2;
}

static inline void bsr3_residual_omp_body(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const double *HEPH_RESTRICT b,
    const double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT r
) {
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        double y0, y1, y2;
        bsr3_row_dot(nid, indptr, indices, data, x, &y0, &y1, &y2);
        const int db = 3 * nid;
        r[db + 0] = b[db + 0] - y0;
        r[db + 1] = b[db + 1] - y1;
        r[db + 2] = b[db + 2] - y2;
    }
}

HEPH_EXPORT void c3d8_bsr3_residual(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const double *HEPH_RESTRICT b,
    const double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT r
) {
    #pragma omp parallel
    {
        bsr3_residual_omp_body(n_nodes, indptr, indices, data, b, x, r);
    }
}

static inline void bsr3_step_omp_body(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    const double *HEPH_RESTRICT x_in,
    double *HEPH_RESTRICT x_out,
    double omega
) {
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        double y0, y1, y2;
        bsr3_row_dot(nid, indptr, indices, data, x_in, &y0, &y1, &y2);
        const double r0 = free_mask[db + 0] ? (b[db + 0] - y0) : 0.0;
        const double r1 = free_mask[db + 1] ? (b[db + 1] - y1) : 0.0;
        const double r2 = free_mask[db + 2] ? (b[db + 2] - y2) : 0.0;
        const double *m = d_inv + 9 * nid;
        x_out[db + 0] = free_mask[db + 0] ? (x_in[db + 0] + omega * (m[0] * r0 + m[1] * r1 + m[2] * r2)) : 0.0;
        x_out[db + 1] = free_mask[db + 1] ? (x_in[db + 1] + omega * (m[3] * r0 + m[4] * r1 + m[5] * r2)) : 0.0;
        x_out[db + 2] = free_mask[db + 2] ? (x_in[db + 2] + omega * (m[6] * r0 + m[7] * r1 + m[8] * r2)) : 0.0;
    }
}

static inline void bsr3_smooth_omp_body(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    const double *HEPH_RESTRICT omegas,
    int n_sweeps,
    int reverse
) {
    const int n_dof = 3 * n_nodes;
    int s = 0;
    while (s + 1 < n_sweeps) {
        const double w0 = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        const double w1 = reverse ? omegas[n_sweeps - 2 - s] : omegas[s + 1];
        bsr3_step_omp_body(n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w0);
        bsr3_step_omp_body(n_nodes, indptr, indices, data, free_mask, d_inv, b, tmp_r, x, w1);
        s += 2;
    }
    if (s < n_sweeps) {
        const double w0 = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        bsr3_step_omp_body(n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w0);
        int i;
        #pragma omp for schedule(static)
        for (i = 0; i < n_dof; ++i) {
            x[i] = tmp_r[i];
        }
    }
}

HEPH_EXPORT void c3d8_bsr3_smooth(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    double omega,
    int n_sweeps
) {
    double w_buf[16];
    for (int k = 0; k < 16; ++k) w_buf[k] = omega;
    #pragma omp parallel
    {
        for (int off = 0; off < n_sweeps; off += 16) {
            const int chunk = (n_sweeps - off < 16) ? (n_sweeps - off) : 16;
            bsr3_smooth_omp_body(
                n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w_buf, chunk, 0
            );
        }
    }
}

HEPH_EXPORT void c3d8_level0_down(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    const double *HEPH_RESTRICT omegas,
    int n_pre_smooth,
    int sx, int sy, int sz,
    double *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    const int n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    const int n_dof = 3 * n_nodes;
    #pragma omp parallel
    {
        if (n_pre_smooth > 0) {
            apply_dinv_omp_body(n_nodes, d_inv, free_mask, b, x, omegas[0]);
            if (n_pre_smooth > 1) {
                block_jacobi_smooth_omp_body(
                    nx, ny, nz, wh8, E_elem, free_mask, d_inv, b, x, tmp_r,
                    omegas + 1, n_pre_smooth - 1, 0
                );
            }
        } else {
            int zi;
            #pragma omp for schedule(static)
            for (zi = 0; zi < n_dof; ++zi) x[zi] = 0.0;
        }
        matvec_omp_body(nx, ny, nz, wh8, E_elem, x, tmp_r, free_mask);
        int i;
        #pragma omp for schedule(static)
        for (i = 0; i < n_dof; ++i) {
            tmp_r[i] = free_mask[i] ? (b[i] - tmp_r[i]) : 0.0;
        }
        restrict_omp_body(nx, ny, nz, sx, sy, sz, tmp_r, r_coarse, coarse_free_mask);
    }
}

HEPH_EXPORT void c3d8_level0_up(
    int nx, int ny, int nz,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    const double *HEPH_RESTRICT omegas,
    int n_post_smooth,
    int sx, int sy, int sz,
    const double *HEPH_RESTRICT e_coarse
) {
    #pragma omp parallel
    {
        prolong_add_omp_body(nx, ny, nz, sx, sy, sz, e_coarse, x, free_mask);
        block_jacobi_smooth_omp_body(
            nx, ny, nz, wh8, E_elem, free_mask, d_inv, b, x, tmp_r, omegas, n_post_smooth, 1
        );
    }
}

HEPH_EXPORT void c3d8_bsr3_down(
    int n_nodes,
    int nx, int ny, int nz,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    const double *HEPH_RESTRICT omegas,
    int n_pre_smooth,
    int sx, int sy, int sz,
    double *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    const int n_dof = 3 * n_nodes;
    #pragma omp parallel
    {
        if (n_pre_smooth > 0) {
            apply_dinv_omp_body(n_nodes, d_inv, free_mask, b, x, omegas[0]);
            if (n_pre_smooth > 1) {
                bsr3_smooth_omp_body(
                    n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r,
                    omegas + 1, n_pre_smooth - 1, 0
                );
            }
        } else {
            int zi;
            #pragma omp for schedule(static)
            for (zi = 0; zi < n_dof; ++zi) x[zi] = 0.0;
        }
        bsr3_residual_omp_body(n_nodes, indptr, indices, data, b, x, tmp_r);
        restrict_omp_body(nx, ny, nz, sx, sy, sz, tmp_r, r_coarse, coarse_free_mask);
    }
}

HEPH_EXPORT void c3d8_bsr3_up(
    int n_nodes,
    int nx, int ny, int nz,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT tmp_r,
    const double *HEPH_RESTRICT omegas,
    int n_post_smooth,
    int sx, int sy, int sz,
    const double *HEPH_RESTRICT e_coarse
) {
    #pragma omp parallel
    {
        prolong_add_omp_body(nx, ny, nz, sx, sy, sz, e_coarse, x, free_mask);
        bsr3_smooth_omp_body(
            n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, omegas, n_post_smooth, 1
        );
    }
}

HEPH_EXPORT double c3d8_dot(
    int n,
    const double *HEPH_RESTRICT a,
    const double *HEPH_RESTRICT b
) {
    double acc = 0.0;
    int i;
    #pragma omp parallel for schedule(static) reduction(+:acc)
    for (i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

HEPH_EXPORT double c3d8_mask_copy_norm2(
    int n,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT src,
    double *HEPH_RESTRICT dst
) {
    double acc = 0.0;
    int i;
    #pragma omp parallel for schedule(static) reduction(+:acc)
    for (i = 0; i < n; ++i) {
        const double v = free_mask[i] ? src[i] : 0.0;
        dst[i] = v;
        acc += v * v;
    }
    return acc;
}

HEPH_EXPORT double c3d8_sub_norm2(
    int n,
    const double *HEPH_RESTRICT a,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT out
) {
    double acc = 0.0;
    int i;
    #pragma omp parallel for schedule(static) reduction(+:acc)
    for (i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        out[i] = d;
        acc += d * d;
    }
    return acc;
}

HEPH_EXPORT double c3d8_pcg_axpy_norm2(
    int n,
    double alpha,
    const double *HEPH_RESTRICT p,
    const double *HEPH_RESTRICT Ap,
    double *HEPH_RESTRICT u,
    double *HEPH_RESTRICT r
) {
    double acc = 0.0;
    int i;
    #pragma omp parallel for schedule(static) reduction(+:acc)
    for (i = 0; i < n; ++i) {
        u[i] += alpha * p[i];
        const double ri = r[i] - alpha * Ap[i];
        r[i] = ri;
        acc += ri * ri;
    }
    return acc;
}

HEPH_EXPORT void c3d8_pcg_xpby(
    int n,
    double beta,
    const double *HEPH_RESTRICT z,
    double *HEPH_RESTRICT p
) {
    int i;
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n; ++i) {
        p[i] = z[i] + beta * p[i];
    }
}

HEPH_EXPORT void c3d8_bsr3_diag_inv(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    double *HEPH_RESTRICT d_inv
) {
    int nid;
    #pragma omp parallel for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        double *m = d_inv + 9 * nid;
        const int32_t k0 = indptr[nid];
        const int32_t k1 = indptr[nid + 1];
        const double *blk = NULL;
        for (int32_t k = k0; k < k1; ++k) {
            if (indices[k] == nid) {
                blk = data + (size_t)k * 9;
                break;
            }
        }
        if (blk == NULL) {
            for (int j = 0; j < 9; ++j) m[j] = 0.0;
            continue;
        }
        for (int j = 0; j < 9; ++j) m[j] = blk[j];
        invert_3x3_masked(m, 1, 1, 1);
    }
}

HEPH_EXPORT double c3d8_bsr3_lmax_est(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const double *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const double *HEPH_RESTRICT d_inv,
    double *HEPH_RESTRICT v_buf,
    double *HEPH_RESTRICT u_buf,
    double *HEPH_RESTRICT w_buf,
    int n_iters
) {
    int nid;
    double norm2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:norm2)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        for (int c = 0; c < 3; ++c) {
            const int d = db + c;
            if (free_mask[d]) {
                const double sgn = ((nid + c) & 1) ? 1.0 : -1.0;
                const double v = sgn * (1.0 + 0.03 * ((nid * 7 + c * 3) % 13));
                v_buf[d] = v;
                norm2 += v * v;
            } else {
                v_buf[d] = 0.0;
            }
        }
    }
    if (norm2 <= 0.0) return 2.0;

    const double inv_n0 = 1.0 / sqrt(norm2);
    const int n_dof = 3 * n_nodes;
    int i;
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n_dof; ++i) v_buf[i] *= inv_n0;

    double mu = 2.0;
    for (int it = 0; it < n_iters; ++it) {
        double vu = 0.0, uw = 0.0, ww = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:vu, uw, ww)
        for (nid = 0; nid < n_nodes; ++nid) {
            const int db = 3 * nid;
            double y0, y1, y2;
            bsr3_row_dot(nid, indptr, indices, data, v_buf, &y0, &y1, &y2);
            const double u0 = free_mask[db + 0] ? y0 : 0.0;
            const double u1 = free_mask[db + 1] ? y1 : 0.0;
            const double u2 = free_mask[db + 2] ? y2 : 0.0;
            u_buf[db + 0] = u0;
            u_buf[db + 1] = u1;
            u_buf[db + 2] = u2;
            const double *m = d_inv + 9 * nid;
            const double w0 = free_mask[db + 0] ? (m[0] * u0 + m[1] * u1 + m[2] * u2) : 0.0;
            const double w1 = free_mask[db + 1] ? (m[3] * u0 + m[4] * u1 + m[5] * u2) : 0.0;
            const double w2 = free_mask[db + 2] ? (m[6] * u0 + m[7] * u1 + m[8] * u2) : 0.0;
            w_buf[db + 0] = w0;
            w_buf[db + 1] = w1;
            w_buf[db + 2] = w2;
            vu += v_buf[db + 0] * u0 + v_buf[db + 1] * u1 + v_buf[db + 2] * u2;
            uw += u0 * w0 + u1 * w1 + u2 * w2;
            ww += w0 * w0 + w1 * w1 + w2 * w2;
        }
        if (vu <= 0.0 || ww <= 0.0) break;
        mu = uw / vu;
        const double inv_n = 1.0 / sqrt(ww);
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n_dof; ++i) v_buf[i] = w_buf[i] * inv_n;
    }
    return mu;
}

/* ==== Mixed-precision float32 V-cycle kernels for Flexible PCG ==== */

static inline void wht8_1d_f32(float v[8]) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    const float a4 = v[4] + v[5], a5 = v[4] - v[5];
    const float a6 = v[6] + v[7], a7 = v[6] - v[7];

    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;

    v[0] = b0 + b4; v[4] = b0 - b4;
    v[1] = b1 + b5; v[5] = b1 - b5;
    v[2] = b2 + b6; v[6] = b2 - b6;
    v[3] = b3 + b7; v[7] = b3 - b7;
}

static inline void wh8_apply_local_f32(
    const float *HEPH_RESTRICT wh8,
    float Ee,
    float wx[8], float wy[8], float wz[8]
) {
    wht8_1d_f32(wx);
    wht8_1d_f32(wy);
    wht8_1d_f32(wz);
    float qx[8], qy[8], qz[8];
    for (int r = 0; r < 8; ++r) {
        const float *br = wh8 + 9 * r;
        const float vx = wx[r ^ 1];
        const float vy = wy[r ^ 2];
        const float vz = wz[r ^ 4];
        qx[r ^ 1] = Ee * (br[0] * vx + br[1] * vy + br[2] * vz);
        qy[r ^ 2] = Ee * (br[3] * vx + br[4] * vy + br[5] * vz);
        qz[r ^ 4] = Ee * (br[6] * vx + br[7] * vy + br[8] * vz);
    }
    wht8_1d_f32(qx);
    wht8_1d_f32(qy);
    wht8_1d_f32(qz);
    for (int j = 0; j < 8; ++j) {
        wx[j] = qx[j];
        wy[j] = qy[j];
        wz[j] = qz[j];
    }
}

static inline void matvec_omp_body_f32(
    int nx, int ny, int nz,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT y,
    const uint8_t *HEPH_RESTRICT free_mask
) {
    const int nnx = nx + 1;
    const int nny = ny + 1;
    const int nxy = nnx * nny;
    const int n_dof = 3 * nxy * (nz + 1);
    const int off[8] = {
        0,
        3,
        3 * nnx,
        3 * (nnx + 1),
        3 * nxy,
        3 * (nxy + 1),
        3 * (nxy + nnx),
        3 * (nxy + nnx + 1),
    };
    int i;
    #pragma omp for schedule(static)
    for (i = 0; i < n_dof; ++i) {
        y[i] = 0.0f;
    }

    for (int cz = 0; cz < 2; ++cz) {
        const int n_ez = (nz > cz) ? ((nz - 1 - cz) / 2 + 1) : 0;
        for (int cy = 0; cy < 2; ++cy) {
            const int n_ey = (ny > cy) ? ((ny - 1 - cy) / 2 + 1) : 0;
            const int n_pairs = n_ez * n_ey;
            if (n_pairs <= 0) continue;
            for (int cx = 0; cx < 2; ++cx) {
                int p_idx;
                #pragma omp for schedule(static)
                for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
                    const int ez = cz + 2 * (p_idx / n_ey);
                    const int ey = cy + 2 * (p_idx % n_ey);
                    const int row_elem_base = nx * (ey + ny * ez);
                    const int row_node_base = nnx * (ey + nny * ez);
                    for (int ex = cx; ex < nx; ex += 2) {
                        const float Ee = E_elem[ex + row_elem_base];
                        const int base0 = 3 * (ex + row_node_base);
                        const float *xb = x + base0;
                        float *yb = y + base0;

                        float wx[8], wy[8], wz[8];
                        for (int j = 0; j < 8; ++j) {
                            const float *xp = xb + off[j];
                            wx[j] = xp[0];
                            wy[j] = xp[1];
                            wz[j] = xp[2];
                        }
                        wh8_apply_local_f32(wh8, Ee, wx, wy, wz);
                        for (int j = 0; j < 8; ++j) {
                            float *yp = yb + off[j];
                            yp[0] += wx[j];
                            yp[1] += wy[j];
                            yp[2] += wz[j];
                        }
                    }
                }
            }
        }
    }

    int k;
    #pragma omp for schedule(static)
    for (k = 0; k < n_dof; ++k) {
        if (!free_mask[k]) y[k] = 0.0f;
    }
}

static inline void apply_dinv_omp_body_f32(
    int n_nodes,
    const float *HEPH_RESTRICT d_inv,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float omega
) {
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        const float *m = d_inv + 9 * nid;
        const float b0 = free_mask[db + 0] ? b[db + 0] : 0.0f;
        const float b1 = free_mask[db + 1] ? b[db + 1] : 0.0f;
        const float b2 = free_mask[db + 2] ? b[db + 2] : 0.0f;
        x[db + 0] = free_mask[db + 0] ? omega * (m[0] * b0 + m[1] * b1 + m[2] * b2) : 0.0f;
        x[db + 1] = free_mask[db + 1] ? omega * (m[3] * b0 + m[4] * b1 + m[5] * b2) : 0.0f;
        x[db + 2] = free_mask[db + 2] ? omega * (m[6] * b0 + m[7] * b1 + m[8] * b2) : 0.0f;
    }
}

static inline void block_jacobi_smooth_omp_body_f32(
    int nx, int ny, int nz,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_sweeps,
    int reverse
) {
    const int n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    for (int s = 0; s < n_sweeps; ++s) {
        const float omega = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        matvec_omp_body_f32(nx, ny, nz, wh8, E_elem, x, tmp_r, free_mask);
        int nid;
        #pragma omp for schedule(static)
        for (nid = 0; nid < n_nodes; ++nid) {
            const int db = 3 * nid;
            const float *m = d_inv + 9 * nid;
            const float r0 = free_mask[db + 0] ? (b[db + 0] - tmp_r[db + 0]) : 0.0f;
            const float r1 = free_mask[db + 1] ? (b[db + 1] - tmp_r[db + 1]) : 0.0f;
            const float r2 = free_mask[db + 2] ? (b[db + 2] - tmp_r[db + 2]) : 0.0f;
            if (free_mask[db + 0]) x[db + 0] += omega * (m[0] * r0 + m[1] * r1 + m[2] * r2);
            if (free_mask[db + 1]) x[db + 1] += omega * (m[3] * r0 + m[4] * r1 + m[5] * r2);
            if (free_mask[db + 2]) x[db + 2] += omega * (m[6] * r0 + m[7] * r1 + m[8] * r2);
        }
    }
}

static inline int restrict_axis_1d_f32(
    int c, int fn, int cn, int s, int f_idx[3], float w[3]
) {
    if (s == 1) {
        f_idx[0] = c;
        w[0] = 1.0f;
        return 1;
    }
    if ((fn & 1) && (c == cn)) {
        f_idx[0] = fn;
        w[0] = 1.0f;
        return 1;
    }
    const int fc = 2 * c;
    int cnt = 0;
    if (fc - 1 >= 0) {
        f_idx[cnt] = fc - 1;
        w[cnt] = 0.5f;
        ++cnt;
    }
    f_idx[cnt] = fc;
    w[cnt] = 1.0f;
    ++cnt;
    if (fc + 1 < fn) {
        f_idx[cnt] = fc + 1;
        w[cnt] = 0.5f;
        ++cnt;
    }
    return cnt;
}

static inline int prolong_axis_1d_f32(
    int f, int fn, int s, int c_idx[2], float w[2]
) {
    if (s == 1) {
        c_idx[0] = f;
        w[0] = 1.0f;
        return 1;
    }
    if ((f & 1) && (f < fn)) {
        c_idx[0] = f >> 1;
        c_idx[1] = c_idx[0] + 1;
        w[0] = 0.5f;
        w[1] = 0.5f;
        return 2;
    }
    c_idx[0] = (f + 1) >> 1;
    w[0] = 1.0f;
    return 1;
}

static inline void restrict_omp_body_f32(
    int fnx, int fny, int fnz,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT r_fine,
    float *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    const int cnx = (sx == 2) ? ((fnx + 1) / 2) : fnx;
    const int cny = (sy == 2) ? ((fny + 1) / 2) : fny;
    const int cnz = (sz == 2) ? ((fnz + 1) / 2) : fnz;
    const int fnnx = fnx + 1, fnny = fny + 1;
    const int cnnx = cnx + 1, cnny = cny + 1, cnnz = cnz + 1;
    const int n_pairs = cnnz * cnny;

    int p_idx;
    #pragma omp for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int cz = p_idx / cnny;
        const int cy = p_idx % cnny;
        int fz_i[3], fy_i[3];
        float wz_v[3], wy_v[3];
        const int nz_cnt = restrict_axis_1d_f32(cz, fnz, cnz, sz, fz_i, wz_v);
        const int ny_cnt = restrict_axis_1d_f32(cy, fny, cny, sy, fy_i, wy_v);

        for (int cx = 0; cx < cnnx; ++cx) {
            int fx_i[3];
            float wx_v[3];
            const int nx_cnt = restrict_axis_1d_f32(cx, fnx, cnx, sx, fx_i, wx_v);
            const int cb = 3 * node_idx(cx, cy, cz, cnnx, cnny);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;

            for (int kz = 0; kz < nz_cnt; ++kz) {
                const int fz = fz_i[kz];
                for (int ky = 0; ky < ny_cnt; ++ky) {
                    const int fy = fy_i[ky];
                    const float wyz = wy_v[ky] * wz_v[kz];
                    for (int kx = 0; kx < nx_cnt; ++kx) {
                        const float w = wx_v[kx] * wyz;
                        const int fb = 3 * node_idx(fx_i[kx], fy, fz, fnnx, fnny);
                        s0 += w * r_fine[fb + 0];
                        s1 += w * r_fine[fb + 1];
                        s2 += w * r_fine[fb + 2];
                    }
                }
            }
            r_coarse[cb + 0] = coarse_free_mask[cb + 0] ? s0 : 0.0f;
            r_coarse[cb + 1] = coarse_free_mask[cb + 1] ? s1 : 0.0f;
            r_coarse[cb + 2] = coarse_free_mask[cb + 2] ? s2 : 0.0f;
        }
    }
}

static inline void prolong_add_omp_body_f32(
    int fnx, int fny, int fnz,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT e_coarse,
    float *HEPH_RESTRICT x_fine,
    const uint8_t *HEPH_RESTRICT fine_free_mask
) {
    const int cnx = (sx == 2) ? ((fnx + 1) / 2) : fnx;
    const int cny = (sy == 2) ? ((fny + 1) / 2) : fny;
    const int fnnx = fnx + 1, fnny = fny + 1, fnnz = fnz + 1;
    const int cnnx = cnx + 1, cnny = cny + 1;
    const int n_pairs = fnnz * fnny;

    int p_idx;
    #pragma omp for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int fz = p_idx / fnny;
        const int fy = p_idx % fnny;
        int cz_i[2], cy_i[2];
        float wz_v[2], wy_v[2];
        const int nz_cnt = prolong_axis_1d_f32(fz, fnz, sz, cz_i, wz_v);
        const int ny_cnt = prolong_axis_1d_f32(fy, fny, sy, cy_i, wy_v);

        for (int fx = 0; fx < fnnx; ++fx) {
            int cx_i[2];
            float wx_v[2];
            const int nx_cnt = prolong_axis_1d_f32(fx, fnx, sx, cx_i, wx_v);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int kz = 0; kz < nz_cnt; ++kz) {
                for (int ky = 0; ky < ny_cnt; ++ky) {
                    const float wyz = wy_v[ky] * wz_v[kz];
                    for (int kx = 0; kx < nx_cnt; ++kx) {
                        const float w = wx_v[kx] * wyz;
                        const int cb = 3 * node_idx(cx_i[kx], cy_i[ky], cz_i[kz], cnnx, cnny);
                        a0 += w * e_coarse[cb + 0];
                        a1 += w * e_coarse[cb + 1];
                        a2 += w * e_coarse[cb + 2];
                    }
                }
            }
            const int fb = 3 * node_idx(fx, fy, fz, fnnx, fnny);
            if (fine_free_mask[fb + 0]) x_fine[fb + 0] += a0;
            if (fine_free_mask[fb + 1]) x_fine[fb + 1] += a1;
            if (fine_free_mask[fb + 2]) x_fine[fb + 2] += a2;
        }
    }
}

static inline void bsr3_row_dot_f32(
    int nid,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const float *HEPH_RESTRICT x,
    float *out0, float *out1, float *out2
) {
    const int32_t k0 = indptr[nid];
    const int32_t k1 = indptr[nid + 1];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int32_t k = k0; k < k1; ++k) {
        const float *blk = data + (size_t)k * 9;
        const float *xv = x + (size_t)indices[k] * 3;
        const float x0 = xv[0], x1 = xv[1], x2 = xv[2];
        s0 += blk[0] * x0 + blk[1] * x1 + blk[2] * x2;
        s1 += blk[3] * x0 + blk[4] * x1 + blk[5] * x2;
        s2 += blk[6] * x0 + blk[7] * x1 + blk[8] * x2;
    }
    *out0 = s0;
    *out1 = s1;
    *out2 = s2;
}

static inline void bsr3_residual_omp_body_f32(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const float *HEPH_RESTRICT b,
    const float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT r
) {
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        float y0, y1, y2;
        bsr3_row_dot_f32(nid, indptr, indices, data, x, &y0, &y1, &y2);
        const int db = 3 * nid;
        r[db + 0] = b[db + 0] - y0;
        r[db + 1] = b[db + 1] - y1;
        r[db + 2] = b[db + 2] - y2;
    }
}

static inline void bsr3_step_omp_body_f32(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    const float *HEPH_RESTRICT x_in,
    float *HEPH_RESTRICT x_out,
    float omega
) {
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        float y0, y1, y2;
        bsr3_row_dot_f32(nid, indptr, indices, data, x_in, &y0, &y1, &y2);
        const float r0 = free_mask[db + 0] ? (b[db + 0] - y0) : 0.0f;
        const float r1 = free_mask[db + 1] ? (b[db + 1] - y1) : 0.0f;
        const float r2 = free_mask[db + 2] ? (b[db + 2] - y2) : 0.0f;
        const float *m = d_inv + 9 * nid;
        x_out[db + 0] = free_mask[db + 0] ? (x_in[db + 0] + omega * (m[0] * r0 + m[1] * r1 + m[2] * r2)) : 0.0f;
        x_out[db + 1] = free_mask[db + 1] ? (x_in[db + 1] + omega * (m[3] * r0 + m[4] * r1 + m[5] * r2)) : 0.0f;
        x_out[db + 2] = free_mask[db + 2] ? (x_in[db + 2] + omega * (m[6] * r0 + m[7] * r1 + m[8] * r2)) : 0.0f;
    }
}

static inline void bsr3_smooth_omp_body_f32(
    int n_nodes,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_sweeps,
    int reverse
) {
    const int n_dof = 3 * n_nodes;
    int s = 0;
    while (s + 1 < n_sweeps) {
        const float w0 = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        const float w1 = reverse ? omegas[n_sweeps - 2 - s] : omegas[s + 1];
        bsr3_step_omp_body_f32(n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w0);
        bsr3_step_omp_body_f32(n_nodes, indptr, indices, data, free_mask, d_inv, b, tmp_r, x, w1);
        s += 2;
    }
    if (s < n_sweeps) {
        const float w0 = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        bsr3_step_omp_body_f32(n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w0);
        int i;
        #pragma omp for schedule(static)
        for (i = 0; i < n_dof; ++i) {
            x[i] = tmp_r[i];
        }
    }
}

HEPH_EXPORT void c3d8_level0_down_f32(
    int nx, int ny, int nz,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_pre_smooth,
    int sx, int sy, int sz,
    float *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    const int n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    const int n_dof = 3 * n_nodes;
    #pragma omp parallel
    {
        if (n_pre_smooth > 0) {
            apply_dinv_omp_body_f32(n_nodes, d_inv, free_mask, b, x, omegas[0]);
            if (n_pre_smooth > 1) {
                block_jacobi_smooth_omp_body_f32(
                    nx, ny, nz, wh8, E_elem, free_mask, d_inv, b, x, tmp_r,
                    omegas + 1, n_pre_smooth - 1, 0
                );
            }
        } else {
            int zi;
            #pragma omp for schedule(static)
            for (zi = 0; zi < n_dof; ++zi) x[zi] = 0.0f;
        }
        matvec_omp_body_f32(nx, ny, nz, wh8, E_elem, x, tmp_r, free_mask);
        int i;
        #pragma omp for schedule(static)
        for (i = 0; i < n_dof; ++i) {
            tmp_r[i] = free_mask[i] ? (b[i] - tmp_r[i]) : 0.0f;
        }
        restrict_omp_body_f32(nx, ny, nz, sx, sy, sz, tmp_r, r_coarse, coarse_free_mask);
    }
}

HEPH_EXPORT void c3d8_level0_up_f32(
    int nx, int ny, int nz,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_post_smooth,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT e_coarse
) {
    #pragma omp parallel
    {
        prolong_add_omp_body_f32(nx, ny, nz, sx, sy, sz, e_coarse, x, free_mask);
        block_jacobi_smooth_omp_body_f32(
            nx, ny, nz, wh8, E_elem, free_mask, d_inv, b, x, tmp_r, omegas, n_post_smooth, 1
        );
    }
}

HEPH_EXPORT void c3d8_bsr3_down_f32(
    int n_nodes,
    int nx, int ny, int nz,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_pre_smooth,
    int sx, int sy, int sz,
    float *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask
) {
    const int n_dof = 3 * n_nodes;
    #pragma omp parallel
    {
        if (n_pre_smooth > 0) {
            apply_dinv_omp_body_f32(n_nodes, d_inv, free_mask, b, x, omegas[0]);
            if (n_pre_smooth > 1) {
                bsr3_smooth_omp_body_f32(
                    n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r,
                    omegas + 1, n_pre_smooth - 1, 0
                );
            }
        } else {
            int zi;
            #pragma omp for schedule(static)
            for (zi = 0; zi < n_dof; ++zi) x[zi] = 0.0f;
        }
        bsr3_residual_omp_body_f32(n_nodes, indptr, indices, data, b, x, tmp_r);
        restrict_omp_body_f32(nx, ny, nz, sx, sy, sz, tmp_r, r_coarse, coarse_free_mask);
    }
}

HEPH_EXPORT void c3d8_bsr3_up_f32(
    int n_nodes,
    int nx, int ny, int nz,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_post_smooth,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT e_coarse
) {
    #pragma omp parallel
    {
        prolong_add_omp_body_f32(nx, ny, nz, sx, sy, sz, e_coarse, x, free_mask);
        bsr3_smooth_omp_body_f32(
            n_nodes, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, omegas, n_post_smooth, 1
        );
    }
}

HEPH_EXPORT void c3d8_f64_to_f32_scaled(
    int n,
    double scale,
    const double *HEPH_RESTRICT src,
    float *HEPH_RESTRICT dst
) {
    int i;
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n; ++i) {
        dst[i] = (float)(src[i] * scale);
    }
}

HEPH_EXPORT void c3d8_f32_to_f64_scaled(
    int n,
    double scale,
    const float *HEPH_RESTRICT src,
    double *HEPH_RESTRICT dst
) {
    int i;
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n; ++i) {
        dst[i] = (double)src[i] * scale;
    }
}

HEPH_EXPORT void c3d8_pcg_pr_dots(
    int n,
    const double *HEPH_RESTRICT r,
    const double *HEPH_RESTRICT z,
    const double *HEPH_RESTRICT z_prev,
    double *HEPH_RESTRICT out_rz,
    double *HEPH_RESTRICT out_r_dz
) {
    double acc_rz = 0.0;
    double acc_rdz = 0.0;
    int i;
    #pragma omp parallel for schedule(static) reduction(+:acc_rz, acc_rdz)
    for (i = 0; i < n; ++i) {
        const double ri = r[i];
        const double zi = z[i];
        acc_rz += ri * zi;
        acc_rdz += ri * (zi - z_prev[i]);
    }
    *out_rz = acc_rz;
    *out_r_dz = acc_rdz;
}

/* ==== Batched Multi-RHS Kernels (layout [n_nodes, K, 3], K <= HEPH_BATCH_MAX) ==== */

#define HEPH_BATCH_MAX 8

static inline void matvec_batch_f64_omp_body(
    int nx, int ny, int nz, int K,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT y,
    const uint8_t *HEPH_RESTRICT free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int nnx = nx + 1;
    const int nny = ny + 1;
    const int nxy = nnx * nny;
    const int n_nodes = nxy * (nz + 1);
    const int stride_x = 3 * K;
    const int off_n[8] = {
        0,
        1,
        nnx,
        nnx + 1,
        nxy,
        nxy + 1,
        nxy + nnx,
        nxy + nnx + 1,
    };

    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        double *yn = y + (size_t)nid * stride_x;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            yn[3 * k + 0] = 0.0;
            yn[3 * k + 1] = 0.0;
            yn[3 * k + 2] = 0.0;
        }
    }

    for (int cz = 0; cz < 2; ++cz) {
        const int n_ez = (nz > cz) ? ((nz - 1 - cz) / 2 + 1) : 0;
        for (int cy = 0; cy < 2; ++cy) {
            const int n_ey = (ny > cy) ? ((ny - 1 - cy) / 2 + 1) : 0;
            const int n_pairs = n_ez * n_ey;
            if (n_pairs <= 0) continue;
            for (int cx = 0; cx < 2; ++cx) {
                int p_idx;
                #pragma omp for schedule(static)
                for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
                    const int ez = cz + 2 * (p_idx / n_ey);
                    const int ey = cy + 2 * (p_idx % n_ey);
                    const int row_elem_base = nx * (ey + ny * ez);
                    const int row_node_base = nnx * (ey + nny * ez);
                    for (int ex = cx; ex < nx; ex += 2) {
                        const double Ee = E_elem[ex + row_elem_base];
                        const int base_n = ex + row_node_base;
                        for (int k = 0; k < K; ++k) {
                            if (!active_k[k]) continue;
                            double wx[8], wy[8], wz[8];
                            for (int j = 0; j < 8; ++j) {
                                const double *xp = x + (size_t)(base_n + off_n[j]) * stride_x + 3 * k;
                                wx[j] = xp[0];
                                wy[j] = xp[1];
                                wz[j] = xp[2];
                            }
                            wh8_apply_local(wh8, Ee, wx, wy, wz);
                            for (int j = 0; j < 8; ++j) {
                                double *yp = y + (size_t)(base_n + off_n[j]) * stride_x + 3 * k;
                                yp[0] += wx[j];
                                yp[1] += wy[j];
                                yp[2] += wz[j];
                            }
                        }
                    }
                }
            }
        }
    }

    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const uint8_t fm0 = free_mask[3 * nid + 0];
        const uint8_t fm1 = free_mask[3 * nid + 1];
        const uint8_t fm2 = free_mask[3 * nid + 2];
        if (fm0 && fm1 && fm2) continue;
        double *yn = y + (size_t)nid * stride_x;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            if (!fm0) yn[3 * k + 0] = 0.0;
            if (!fm1) yn[3 * k + 1] = 0.0;
            if (!fm2) yn[3 * k + 2] = 0.0;
        }
    }
}

HEPH_EXPORT void c3d8_matvec_batch_f64(
    int nx, int ny, int nz, int K,
    const double *HEPH_RESTRICT wh8,
    const double *HEPH_RESTRICT E_elem,
    const double *HEPH_RESTRICT x,
    double *HEPH_RESTRICT y,
    const uint8_t *HEPH_RESTRICT free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    #pragma omp parallel
    {
        matvec_batch_f64_omp_body(nx, ny, nz, K, wh8, E_elem, x, y, free_mask, active_k);
    }
}

static inline void matvec_batch_f32_omp_body(
    int nx, int ny, int nz, int K,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT y,
    const uint8_t *HEPH_RESTRICT free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int nnx = nx + 1;
    const int nny = ny + 1;
    const int nxy = nnx * nny;
    const int n_nodes = nxy * (nz + 1);
    const int stride_x = 3 * K;
    const int off_n[8] = {
        0,
        1,
        nnx,
        nnx + 1,
        nxy,
        nxy + 1,
        nxy + nnx,
        nxy + nnx + 1,
    };

    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        float *yn = y + (size_t)nid * stride_x;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            yn[3 * k + 0] = 0.0f;
            yn[3 * k + 1] = 0.0f;
            yn[3 * k + 2] = 0.0f;
        }
    }

    for (int cz = 0; cz < 2; ++cz) {
        const int n_ez = (nz > cz) ? ((nz - 1 - cz) / 2 + 1) : 0;
        for (int cy = 0; cy < 2; ++cy) {
            const int n_ey = (ny > cy) ? ((ny - 1 - cy) / 2 + 1) : 0;
            const int n_pairs = n_ez * n_ey;
            if (n_pairs <= 0) continue;
            for (int cx = 0; cx < 2; ++cx) {
                int p_idx;
                #pragma omp for schedule(static)
                for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
                    const int ez = cz + 2 * (p_idx / n_ey);
                    const int ey = cy + 2 * (p_idx % n_ey);
                    const int row_elem_base = nx * (ey + ny * ez);
                    const int row_node_base = nnx * (ey + nny * ez);
                    for (int ex = cx; ex < nx; ex += 2) {
                        const float Ee = E_elem[ex + row_elem_base];
                        const int base_n = ex + row_node_base;
                        for (int k = 0; k < K; ++k) {
                            if (!active_k[k]) continue;
                            float wx[8], wy[8], wz[8];
                            for (int j = 0; j < 8; ++j) {
                                const float *xp = x + (size_t)(base_n + off_n[j]) * stride_x + 3 * k;
                                wx[j] = xp[0];
                                wy[j] = xp[1];
                                wz[j] = xp[2];
                            }
                            wh8_apply_local_f32(wh8, Ee, wx, wy, wz);
                            for (int j = 0; j < 8; ++j) {
                                float *yp = y + (size_t)(base_n + off_n[j]) * stride_x + 3 * k;
                                yp[0] += wx[j];
                                yp[1] += wy[j];
                                yp[2] += wz[j];
                            }
                        }
                    }
                }
            }
        }
    }

    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const uint8_t fm0 = free_mask[3 * nid + 0];
        const uint8_t fm1 = free_mask[3 * nid + 1];
        const uint8_t fm2 = free_mask[3 * nid + 2];
        if (fm0 && fm1 && fm2) continue;
        float *yn = y + (size_t)nid * stride_x;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            if (!fm0) yn[3 * k + 0] = 0.0f;
            if (!fm1) yn[3 * k + 1] = 0.0f;
            if (!fm2) yn[3 * k + 2] = 0.0f;
        }
    }
}

static inline void apply_dinv_batch_f32_omp_body(
    int n_nodes, int K,
    const float *HEPH_RESTRICT d_inv,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float omega,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int stride = 3 * K;
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        const float *m = d_inv + 9 * nid;
        const uint8_t f0 = free_mask[db + 0];
        const uint8_t f1 = free_mask[db + 1];
        const uint8_t f2 = free_mask[db + 2];
        const float *bn = b + (size_t)nid * stride;
        float *xn = x + (size_t)nid * stride;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const int kb = 3 * k;
            const float b0 = f0 ? bn[kb + 0] : 0.0f;
            const float b1 = f1 ? bn[kb + 1] : 0.0f;
            const float b2 = f2 ? bn[kb + 2] : 0.0f;
            xn[kb + 0] = f0 ? omega * (m[0] * b0 + m[1] * b1 + m[2] * b2) : 0.0f;
            xn[kb + 1] = f1 ? omega * (m[3] * b0 + m[4] * b1 + m[5] * b2) : 0.0f;
            xn[kb + 2] = f2 ? omega * (m[6] * b0 + m[7] * b1 + m[8] * b2) : 0.0f;
        }
    }
}

static inline void block_jacobi_smooth_batch_f32_omp_body(
    int nx, int ny, int nz, int K,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_sweeps,
    int reverse,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    const int stride = 3 * K;
    for (int s = 0; s < n_sweeps; ++s) {
        const float omega = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        matvec_batch_f32_omp_body(nx, ny, nz, K, wh8, E_elem, x, tmp_r, free_mask, active_k);
        int nid;
        #pragma omp for schedule(static)
        for (nid = 0; nid < n_nodes; ++nid) {
            const int db = 3 * nid;
            const float *m = d_inv + 9 * nid;
            const uint8_t f0 = free_mask[db + 0];
            const uint8_t f1 = free_mask[db + 1];
            const uint8_t f2 = free_mask[db + 2];
            const float *bn = b + (size_t)nid * stride;
            const float *rn = tmp_r + (size_t)nid * stride;
            float *xn = x + (size_t)nid * stride;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const int kb = 3 * k;
                const float r0 = f0 ? (bn[kb + 0] - rn[kb + 0]) : 0.0f;
                const float r1 = f1 ? (bn[kb + 1] - rn[kb + 1]) : 0.0f;
                const float r2 = f2 ? (bn[kb + 2] - rn[kb + 2]) : 0.0f;
                if (f0) xn[kb + 0] += omega * (m[0] * r0 + m[1] * r1 + m[2] * r2);
                if (f1) xn[kb + 1] += omega * (m[3] * r0 + m[4] * r1 + m[5] * r2);
                if (f2) xn[kb + 2] += omega * (m[6] * r0 + m[7] * r1 + m[8] * r2);
            }
        }
    }
}

static inline void restrict_batch_f32_omp_body(
    int fnx, int fny, int fnz, int K,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT r_fine,
    float *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int cnx = (sx == 2) ? ((fnx + 1) / 2) : fnx;
    const int cny = (sy == 2) ? ((fny + 1) / 2) : fny;
    const int cnz = (sz == 2) ? ((fnz + 1) / 2) : fnz;
    const int fnnx = fnx + 1, fnny = fny + 1;
    const int cnnx = cnx + 1, cnny = cny + 1, cnnz = cnz + 1;
    const int n_pairs = cnnz * cnny;
    const int stride = 3 * K;

    int p_idx;
    #pragma omp for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int cz = p_idx / cnny;
        const int cy = p_idx % cnny;
        int fz_i[3], fy_i[3];
        float wz_v[3], wy_v[3];
        const int nz_cnt = restrict_axis_1d_f32(cz, fnz, cnz, sz, fz_i, wz_v);
        const int ny_cnt = restrict_axis_1d_f32(cy, fny, cny, sy, fy_i, wy_v);

        for (int cx = 0; cx < cnnx; ++cx) {
            int fx_i[3];
            float wx_v[3];
            const int nx_cnt = restrict_axis_1d_f32(cx, fnx, cnx, sx, fx_i, wx_v);
            const int cnid = node_idx(cx, cy, cz, cnnx, cnny);
            const int cb = 3 * cnid;
            const uint8_t f0 = coarse_free_mask[cb + 0];
            const uint8_t f1 = coarse_free_mask[cb + 1];
            const uint8_t f2 = coarse_free_mask[cb + 2];
            float s0[HEPH_BATCH_MAX], s1[HEPH_BATCH_MAX], s2[HEPH_BATCH_MAX];
            for (int k = 0; k < K; ++k) { s0[k] = 0.0f; s1[k] = 0.0f; s2[k] = 0.0f; }

            for (int kz = 0; kz < nz_cnt; ++kz) {
                const int fz = fz_i[kz];
                for (int ky = 0; ky < ny_cnt; ++ky) {
                    const int fy = fy_i[ky];
                    const float wyz = wy_v[ky] * wz_v[kz];
                    for (int kx = 0; kx < nx_cnt; ++kx) {
                        const float w = wx_v[kx] * wyz;
                        const int fnid = node_idx(fx_i[kx], fy, fz, fnnx, fnny);
                        const float *rf = r_fine + (size_t)fnid * stride;
                        for (int k = 0; k < K; ++k) {
                            if (!active_k[k]) continue;
                            s0[k] += w * rf[3 * k + 0];
                            s1[k] += w * rf[3 * k + 1];
                            s2[k] += w * rf[3 * k + 2];
                        }
                    }
                }
            }
            float *rc = r_coarse + (size_t)cnid * stride;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                rc[3 * k + 0] = f0 ? s0[k] : 0.0f;
                rc[3 * k + 1] = f1 ? s1[k] : 0.0f;
                rc[3 * k + 2] = f2 ? s2[k] : 0.0f;
            }
        }
    }
}

static inline void prolong_add_batch_f32_omp_body(
    int fnx, int fny, int fnz, int K,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT e_coarse,
    float *HEPH_RESTRICT x_fine,
    const uint8_t *HEPH_RESTRICT fine_free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int cnx = (sx == 2) ? ((fnx + 1) / 2) : fnx;
    const int cny = (sy == 2) ? ((fny + 1) / 2) : fny;
    const int fnnx = fnx + 1, fnny = fny + 1, fnnz = fnz + 1;
    const int cnnx = cnx + 1, cnny = cny + 1;
    const int n_pairs = fnnz * fnny;
    const int stride = 3 * K;

    int p_idx;
    #pragma omp for schedule(static)
    for (p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int fz = p_idx / fnny;
        const int fy = p_idx % fnny;
        int cz_i[2], cy_i[2];
        float wz_v[2], wy_v[2];
        const int nz_cnt = prolong_axis_1d_f32(fz, fnz, sz, cz_i, wz_v);
        const int ny_cnt = prolong_axis_1d_f32(fy, fny, sy, cy_i, wy_v);

        for (int fx = 0; fx < fnnx; ++fx) {
            int cx_i[2];
            float wx_v[2];
            const int nx_cnt = prolong_axis_1d_f32(fx, fnx, sx, cx_i, wx_v);
            float a0[HEPH_BATCH_MAX], a1[HEPH_BATCH_MAX], a2[HEPH_BATCH_MAX];
            for (int k = 0; k < K; ++k) { a0[k] = 0.0f; a1[k] = 0.0f; a2[k] = 0.0f; }

            for (int kz = 0; kz < nz_cnt; ++kz) {
                for (int ky = 0; ky < ny_cnt; ++ky) {
                    const float wyz = wy_v[ky] * wz_v[kz];
                    for (int kx = 0; kx < nx_cnt; ++kx) {
                        const float w = wx_v[kx] * wyz;
                        const int cnid = node_idx(cx_i[kx], cy_i[ky], cz_i[kz], cnnx, cnny);
                        const float *ec = e_coarse + (size_t)cnid * stride;
                        for (int k = 0; k < K; ++k) {
                            if (!active_k[k]) continue;
                            a0[k] += w * ec[3 * k + 0];
                            a1[k] += w * ec[3 * k + 1];
                            a2[k] += w * ec[3 * k + 2];
                        }
                    }
                }
            }
            const int fnid = node_idx(fx, fy, fz, fnnx, fnny);
            const int fb = 3 * fnid;
            const uint8_t f0 = fine_free_mask[fb + 0];
            const uint8_t f1 = fine_free_mask[fb + 1];
            const uint8_t f2 = fine_free_mask[fb + 2];
            float *xf = x_fine + (size_t)fnid * stride;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                if (f0) xf[3 * k + 0] += a0[k];
                if (f1) xf[3 * k + 1] += a1[k];
                if (f2) xf[3 * k + 2] += a2[k];
            }
        }
    }
}

static inline void bsr3_row_dot_batch_f32(
    int nid, int K,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const float *HEPH_RESTRICT x,
    const uint8_t *HEPH_RESTRICT active_k,
    float s0[HEPH_BATCH_MAX], float s1[HEPH_BATCH_MAX], float s2[HEPH_BATCH_MAX]
) {
    const int stride = 3 * K;
    const int32_t k0 = indptr[nid];
    const int32_t k1 = indptr[nid + 1];
    for (int k = 0; k < K; ++k) { s0[k] = 0.0f; s1[k] = 0.0f; s2[k] = 0.0f; }
    for (int32_t idx = k0; idx < k1; ++idx) {
        const float *blk = data + (size_t)idx * 9;
        const float b00 = blk[0], b01 = blk[1], b02 = blk[2];
        const float b10 = blk[3], b11 = blk[4], b12 = blk[5];
        const float b20 = blk[6], b21 = blk[7], b22 = blk[8];
        const float *xv = x + (size_t)indices[idx] * stride;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const float x0 = xv[3 * k + 0], x1 = xv[3 * k + 1], x2 = xv[3 * k + 2];
            s0[k] += b00 * x0 + b01 * x1 + b02 * x2;
            s1[k] += b10 * x0 + b11 * x1 + b12 * x2;
            s2[k] += b20 * x0 + b21 * x1 + b22 * x2;
        }
    }
}

static inline void bsr3_residual_batch_f32_omp_body(
    int n_nodes, int K,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const float *HEPH_RESTRICT b,
    const float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT r,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int stride = 3 * K;
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        float y0[HEPH_BATCH_MAX], y1[HEPH_BATCH_MAX], y2[HEPH_BATCH_MAX];
        bsr3_row_dot_batch_f32(nid, K, indptr, indices, data, x, active_k, y0, y1, y2);
        const float *bn = b + (size_t)nid * stride;
        float *rn = r + (size_t)nid * stride;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const int kb = 3 * k;
            rn[kb + 0] = bn[kb + 0] - y0[k];
            rn[kb + 1] = bn[kb + 1] - y1[k];
            rn[kb + 2] = bn[kb + 2] - y2[k];
        }
    }
}

static inline void bsr3_step_batch_f32_omp_body(
    int n_nodes, int K,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    const float *HEPH_RESTRICT x_in,
    float *HEPH_RESTRICT x_out,
    float omega,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int stride = 3 * K;
    int nid;
    #pragma omp for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const int db = 3 * nid;
        const uint8_t f0 = free_mask[db + 0];
        const uint8_t f1 = free_mask[db + 1];
        const uint8_t f2 = free_mask[db + 2];
        float y0[HEPH_BATCH_MAX], y1[HEPH_BATCH_MAX], y2[HEPH_BATCH_MAX];
        bsr3_row_dot_batch_f32(nid, K, indptr, indices, data, x_in, active_k, y0, y1, y2);
        const float *m = d_inv + 9 * nid;
        const float *bn = b + (size_t)nid * stride;
        const float *xin_n = x_in + (size_t)nid * stride;
        float *xout_n = x_out + (size_t)nid * stride;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const int kb = 3 * k;
            const float r0 = f0 ? (bn[kb + 0] - y0[k]) : 0.0f;
            const float r1 = f1 ? (bn[kb + 1] - y1[k]) : 0.0f;
            const float r2 = f2 ? (bn[kb + 2] - y2[k]) : 0.0f;
            xout_n[kb + 0] = f0 ? (xin_n[kb + 0] + omega * (m[0] * r0 + m[1] * r1 + m[2] * r2)) : 0.0f;
            xout_n[kb + 1] = f1 ? (xin_n[kb + 1] + omega * (m[3] * r0 + m[4] * r1 + m[5] * r2)) : 0.0f;
            xout_n[kb + 2] = f2 ? (xin_n[kb + 2] + omega * (m[6] * r0 + m[7] * r1 + m[8] * r2)) : 0.0f;
        }
    }
}

static inline void bsr3_smooth_batch_f32_omp_body(
    int n_nodes, int K,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_sweeps,
    int reverse,
    const uint8_t *HEPH_RESTRICT active_k
) {
    const int stride = 3 * K;
    int s = 0;
    while (s + 1 < n_sweeps) {
        const float w0 = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        const float w1 = reverse ? omegas[n_sweeps - 2 - s] : omegas[s + 1];
        bsr3_step_batch_f32_omp_body(n_nodes, K, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w0, active_k);
        bsr3_step_batch_f32_omp_body(n_nodes, K, indptr, indices, data, free_mask, d_inv, b, tmp_r, x, w1, active_k);
        s += 2;
    }
    if (s < n_sweeps) {
        const float w0 = reverse ? omegas[n_sweeps - 1 - s] : omegas[s];
        bsr3_step_batch_f32_omp_body(n_nodes, K, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, w0, active_k);
        int nid;
        #pragma omp for schedule(static)
        for (nid = 0; nid < n_nodes; ++nid) {
            const float *tn = tmp_r + (size_t)nid * stride;
            float *xn = x + (size_t)nid * stride;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                xn[3 * k + 0] = tn[3 * k + 0];
                xn[3 * k + 1] = tn[3 * k + 1];
                xn[3 * k + 2] = tn[3 * k + 2];
            }
        }
    }
}

HEPH_EXPORT void c3d8_level0_down_batch_f32(
    int nx, int ny, int nz, int K,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_pre_smooth,
    int sx, int sy, int sz,
    float *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    const int n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    const int stride = 3 * K;
    #pragma omp parallel
    {
        if (n_pre_smooth > 0) {
            apply_dinv_batch_f32_omp_body(n_nodes, K, d_inv, free_mask, b, x, omegas[0], active_k);
            if (n_pre_smooth > 1) {
                block_jacobi_smooth_batch_f32_omp_body(
                    nx, ny, nz, K, wh8, E_elem, free_mask, d_inv, b, x, tmp_r,
                    omegas + 1, n_pre_smooth - 1, 0, active_k
                );
            }
        } else {
            int nid;
            #pragma omp for schedule(static)
            for (nid = 0; nid < n_nodes; ++nid) {
                float *xn = x + (size_t)nid * stride;
                for (int k = 0; k < K; ++k) {
                    if (!active_k[k]) continue;
                    xn[3 * k + 0] = 0.0f;
                    xn[3 * k + 1] = 0.0f;
                    xn[3 * k + 2] = 0.0f;
                }
            }
        }
        matvec_batch_f32_omp_body(nx, ny, nz, K, wh8, E_elem, x, tmp_r, free_mask, active_k);
        int nid;
        #pragma omp for schedule(static)
        for (nid = 0; nid < n_nodes; ++nid) {
            const int db = 3 * nid;
            const uint8_t f0 = free_mask[db + 0];
            const uint8_t f1 = free_mask[db + 1];
            const uint8_t f2 = free_mask[db + 2];
            const float *bn = b + (size_t)nid * stride;
            float *rn = tmp_r + (size_t)nid * stride;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const int kb = 3 * k;
                rn[kb + 0] = f0 ? (bn[kb + 0] - rn[kb + 0]) : 0.0f;
                rn[kb + 1] = f1 ? (bn[kb + 1] - rn[kb + 1]) : 0.0f;
                rn[kb + 2] = f2 ? (bn[kb + 2] - rn[kb + 2]) : 0.0f;
            }
        }
        restrict_batch_f32_omp_body(nx, ny, nz, K, sx, sy, sz, tmp_r, r_coarse, coarse_free_mask, active_k);
    }
}

HEPH_EXPORT void c3d8_level0_up_batch_f32(
    int nx, int ny, int nz, int K,
    const float *HEPH_RESTRICT wh8,
    const float *HEPH_RESTRICT E_elem,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_post_smooth,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT e_coarse,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    #pragma omp parallel
    {
        prolong_add_batch_f32_omp_body(nx, ny, nz, K, sx, sy, sz, e_coarse, x, free_mask, active_k);
        block_jacobi_smooth_batch_f32_omp_body(
            nx, ny, nz, K, wh8, E_elem, free_mask, d_inv, b, x, tmp_r, omegas, n_post_smooth, 1, active_k
        );
    }
}

HEPH_EXPORT void c3d8_bsr3_down_batch_f32(
    int n_nodes, int nx, int ny, int nz, int K,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_pre_smooth,
    int sx, int sy, int sz,
    float *HEPH_RESTRICT r_coarse,
    const uint8_t *HEPH_RESTRICT coarse_free_mask,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    const int stride = 3 * K;
    #pragma omp parallel
    {
        if (n_pre_smooth > 0) {
            apply_dinv_batch_f32_omp_body(n_nodes, K, d_inv, free_mask, b, x, omegas[0], active_k);
            if (n_pre_smooth > 1) {
                bsr3_smooth_batch_f32_omp_body(
                    n_nodes, K, indptr, indices, data, free_mask, d_inv, b, x, tmp_r,
                    omegas + 1, n_pre_smooth - 1, 0, active_k
                );
            }
        } else {
            int nid;
            #pragma omp for schedule(static)
            for (nid = 0; nid < n_nodes; ++nid) {
                float *xn = x + (size_t)nid * stride;
                for (int k = 0; k < K; ++k) {
                    if (!active_k[k]) continue;
                    xn[3 * k + 0] = 0.0f;
                    xn[3 * k + 1] = 0.0f;
                    xn[3 * k + 2] = 0.0f;
                }
            }
        }
        bsr3_residual_batch_f32_omp_body(n_nodes, K, indptr, indices, data, b, x, tmp_r, active_k);
        restrict_batch_f32_omp_body(nx, ny, nz, K, sx, sy, sz, tmp_r, r_coarse, coarse_free_mask, active_k);
    }
}

HEPH_EXPORT void c3d8_bsr3_up_batch_f32(
    int n_nodes, int nx, int ny, int nz, int K,
    const int32_t *HEPH_RESTRICT indptr,
    const int32_t *HEPH_RESTRICT indices,
    const float *HEPH_RESTRICT data,
    const uint8_t *HEPH_RESTRICT free_mask,
    const float *HEPH_RESTRICT d_inv,
    const float *HEPH_RESTRICT b,
    float *HEPH_RESTRICT x,
    float *HEPH_RESTRICT tmp_r,
    const float *HEPH_RESTRICT omegas,
    int n_post_smooth,
    int sx, int sy, int sz,
    const float *HEPH_RESTRICT e_coarse,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    #pragma omp parallel
    {
        prolong_add_batch_f32_omp_body(nx, ny, nz, K, sx, sy, sz, e_coarse, x, free_mask, active_k);
        bsr3_smooth_batch_f32_omp_body(
            n_nodes, K, indptr, indices, data, free_mask, d_inv, b, x, tmp_r, omegas, n_post_smooth, 1, active_k
        );
    }
}

HEPH_EXPORT void c3d8_batch_sub_norm2_f64(
    int n_nodes, int K,
    const double *HEPH_RESTRICT a,
    const double *HEPH_RESTRICT b,
    double *HEPH_RESTRICT out,
    const uint8_t *HEPH_RESTRICT active_k,
    double *HEPH_RESTRICT out_norm2
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    for (int k = 0; k < K; ++k) {
        if (active_k[k]) out_norm2[k] = 0.0;
    }
    const int stride = 3 * K;
    #pragma omp parallel
    {
        double loc[HEPH_BATCH_MAX];
        for (int k = 0; k < K; ++k) loc[k] = 0.0;
        int nid;
        #pragma omp for schedule(static) nowait
        for (nid = 0; nid < n_nodes; ++nid) {
            const size_t off = (size_t)nid * stride;
            const double *an = a + off;
            const double *bn = b + off;
            double *on = out + off;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const int kb = 3 * k;
                const double d0 = an[kb + 0] - bn[kb + 0];
                const double d1 = an[kb + 1] - bn[kb + 1];
                const double d2 = an[kb + 2] - bn[kb + 2];
                on[kb + 0] = d0;
                on[kb + 1] = d1;
                on[kb + 2] = d2;
                loc[k] += d0 * d0 + d1 * d1 + d2 * d2;
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < K; ++k) {
                if (active_k[k]) out_norm2[k] += loc[k];
            }
        }
    }
}

HEPH_EXPORT void c3d8_batch_dots_f64(
    int n_nodes, int K,
    const double *HEPH_RESTRICT a,
    const double *HEPH_RESTRICT b,
    const uint8_t *HEPH_RESTRICT active_k,
    double *HEPH_RESTRICT out_dots
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    for (int k = 0; k < K; ++k) {
        if (active_k[k]) out_dots[k] = 0.0;
    }
    const int stride = 3 * K;
    #pragma omp parallel
    {
        double loc[HEPH_BATCH_MAX];
        for (int k = 0; k < K; ++k) loc[k] = 0.0;
        int nid;
        #pragma omp for schedule(static) nowait
        for (nid = 0; nid < n_nodes; ++nid) {
            const size_t off = (size_t)nid * stride;
            const double *an = a + off;
            const double *bn = b + off;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const int kb = 3 * k;
                loc[k] += an[kb + 0] * bn[kb + 0] + an[kb + 1] * bn[kb + 1] + an[kb + 2] * bn[kb + 2];
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < K; ++k) {
                if (active_k[k]) out_dots[k] += loc[k];
            }
        }
    }
}

HEPH_EXPORT void c3d8_batch_pr_dots_f64(
    int n_nodes, int K,
    const double *HEPH_RESTRICT r,
    const double *HEPH_RESTRICT z,
    const double *HEPH_RESTRICT z_prev,
    const uint8_t *HEPH_RESTRICT active_k,
    double *HEPH_RESTRICT out_rz,
    double *HEPH_RESTRICT out_rdz
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    for (int k = 0; k < K; ++k) {
        if (active_k[k]) {
            out_rz[k] = 0.0;
            out_rdz[k] = 0.0;
        }
    }
    const int stride = 3 * K;
    #pragma omp parallel
    {
        double loc_rz[HEPH_BATCH_MAX];
        double loc_rdz[HEPH_BATCH_MAX];
        for (int k = 0; k < K; ++k) { loc_rz[k] = 0.0; loc_rdz[k] = 0.0; }
        int nid;
        #pragma omp for schedule(static) nowait
        for (nid = 0; nid < n_nodes; ++nid) {
            const size_t off = (size_t)nid * stride;
            const double *rn = r + off;
            const double *zn = z + off;
            const double *zpn = z_prev + off;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const int kb = 3 * k;
                const double r0 = rn[kb + 0], r1 = rn[kb + 1], r2 = rn[kb + 2];
                const double z0 = zn[kb + 0], z1 = zn[kb + 1], z2 = zn[kb + 2];
                loc_rz[k] += r0 * z0 + r1 * z1 + r2 * z2;
                loc_rdz[k] += r0 * (z0 - zpn[kb + 0]) + r1 * (z1 - zpn[kb + 1]) + r2 * (z2 - zpn[kb + 2]);
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < K; ++k) {
                if (active_k[k]) {
                    out_rz[k] += loc_rz[k];
                    out_rdz[k] += loc_rdz[k];
                }
            }
        }
    }
}

HEPH_EXPORT void c3d8_batch_axpy_norm2_f64(
    int n_nodes, int K,
    const double *HEPH_RESTRICT alphas,
    const double *HEPH_RESTRICT p,
    const double *HEPH_RESTRICT Ap,
    double *HEPH_RESTRICT u,
    double *HEPH_RESTRICT r,
    const uint8_t *HEPH_RESTRICT active_k,
    double *HEPH_RESTRICT out_rnorm2
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    for (int k = 0; k < K; ++k) {
        if (active_k[k]) out_rnorm2[k] = 0.0;
    }
    const int stride = 3 * K;
    #pragma omp parallel
    {
        double loc[HEPH_BATCH_MAX];
        for (int k = 0; k < K; ++k) loc[k] = 0.0;
        int nid;
        #pragma omp for schedule(static) nowait
        for (nid = 0; nid < n_nodes; ++nid) {
            const size_t off = (size_t)nid * stride;
            const double *pn = p + off;
            const double *apn = Ap + off;
            double *un = u + off;
            double *rn = r + off;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const int kb = 3 * k;
                const double a = alphas[k];
                un[kb + 0] += a * pn[kb + 0];
                un[kb + 1] += a * pn[kb + 1];
                un[kb + 2] += a * pn[kb + 2];
                const double r0 = rn[kb + 0] - a * apn[kb + 0];
                const double r1 = rn[kb + 1] - a * apn[kb + 1];
                const double r2 = rn[kb + 2] - a * apn[kb + 2];
                rn[kb + 0] = r0;
                rn[kb + 1] = r1;
                rn[kb + 2] = r2;
                loc[k] += r0 * r0 + r1 * r1 + r2 * r2;
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < K; ++k) {
                if (active_k[k]) out_rnorm2[k] += loc[k];
            }
        }
    }
}

HEPH_EXPORT void c3d8_batch_xpby_f64(
    int n_nodes, int K,
    const double *HEPH_RESTRICT betas,
    const double *HEPH_RESTRICT z,
    double *HEPH_RESTRICT p,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    const int stride = 3 * K;
    int nid;
    #pragma omp parallel for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const size_t off = (size_t)nid * stride;
        const double *zn = z + off;
        double *pn = p + off;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const int kb = 3 * k;
            const double b = betas[k];
            pn[kb + 0] = zn[kb + 0] + b * pn[kb + 0];
            pn[kb + 1] = zn[kb + 1] + b * pn[kb + 1];
            pn[kb + 2] = zn[kb + 2] + b * pn[kb + 2];
        }
    }
}

HEPH_EXPORT void c3d8_batch_f64_to_f32_scaled(
    int n_nodes, int K,
    const double *HEPH_RESTRICT inv_scales,
    const double *HEPH_RESTRICT src,
    float *HEPH_RESTRICT dst,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    const int stride = 3 * K;
    int nid;
    #pragma omp parallel for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const size_t off = (size_t)nid * stride;
        const double *sn = src + off;
        float *dn = dst + off;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const int kb = 3 * k;
            const double s = inv_scales[k];
            dn[kb + 0] = (float)(sn[kb + 0] * s);
            dn[kb + 1] = (float)(sn[kb + 1] * s);
            dn[kb + 2] = (float)(sn[kb + 2] * s);
        }
    }
}

HEPH_EXPORT void c3d8_batch_f32_to_f64_scaled(
    int n_nodes, int K,
    const double *HEPH_RESTRICT scales,
    const float *HEPH_RESTRICT src,
    double *HEPH_RESTRICT dst,
    const uint8_t *HEPH_RESTRICT active_k
) {
    if (K > HEPH_BATCH_MAX) K = HEPH_BATCH_MAX;
    const int stride = 3 * K;
    int nid;
    #pragma omp parallel for schedule(static)
    for (nid = 0; nid < n_nodes; ++nid) {
        const size_t off = (size_t)nid * stride;
        const float *sn = src + off;
        double *dn = dst + off;
        for (int k = 0; k < K; ++k) {
            if (!active_k[k]) continue;
            const int kb = 3 * k;
            const double s = scales[k];
            dn[kb + 0] = (double)sn[kb + 0] * s;
            dn[kb + 1] = (double)sn[kb + 1] * s;
            dn[kb + 2] = (double)sn[kb + 2] * s;
        }
    }
}
