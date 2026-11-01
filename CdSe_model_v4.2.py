"""
CdSe QD 生物合成模型 v4.2 — H2Se 损失项版
==========================================
v4.1 → v4.2 核心改动:
  加入 H2Se 损失项 (挥发 + 毒性):
    v_loss = k_loss * [H2Se]
    d[H2Se]/dt = v_red - v_m17 - v_loss
  
  生物学依据: H2Se 是挥发性、有毒性的气体中间体。
  若不被 Met25 快速捕获, 会逃逸出细胞或毒害细胞。
  Met25 过表达 → 更快捕获 H2Se → 更少损失 → 更多硒流向 SeCys → QD。

  v4.2 标定: k_loss=0.135 (使 Met25 f=3 → QD/WT=1.5x, 实验锚点)
             k_qd=1.95e12 (恢复 WT QD=83)
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')

# ============================================================
# 参数
# ============================================================
V_med = 1.0; N_cells = 1e9
SeO3_0 = 1e-3; Cd_0 = 1e-3

# 摄取
Vmax_SeO3_base = 1.2e-20;  Km_SeO3 = 1e-4
Vmax_Cd   = 8e-21;         Km_Cd   = 1e-5
GAMMA = 1.50

# GSH 参数 (归一化, GSH_WT=1.0)
GSH_WT  = 1.0
K_GSH   = 0.05    # GSH 半饱和 — Se 还原
K_GSH_cd= 1.0     # GSH 半饱和 — Cd 螯合/QD 合成
GSH_min = 0.006

# SeO3 → H2Se
Vmax_red = 2e-20; Km_red = 1e-20

# H2Se → SeHCy (Met17 = Met25)
k_Met17 = 1e-1

# H2Se 损失 (挥发 + 毒性)  [v4.2 新增]
k_loss = 0.135

# 转硫途径: SeHCy → SeCys
k_trans_base = 1e-6; k_trans_cd = 3e-4

# SeCys 基础消耗
k_sc_use = 1e-4

# SAM 循环
k_Met6 = 5e-4; k_sam_base = 1e-8; k_sam_cd = 3e-4
k_mt = 2e-2; k_sah = 2e-2

# QD 合成
k_qd = 1.95e12

# Cd 解毒 & 诱导
k_Ycf1 = 5e-4
tau_ind  = 7200
T1 = 86400; T2 = 172800


def growth_factor(f_Met6):
    if f_Met6 <= 0:
        return 0.01
    return f_Met6 ** GAMMA


def make_ode(f_GSH1, f_Met25, f_Met6):
    gf_m = growth_factor(f_Met6)
    Vmax_SeO3 = Vmax_SeO3_base * gf_m

    gsh_level = max(GSH_min, GSH_WT * f_GSH1)
    gsh_red = gsh_level / (K_GSH + gsh_level)
    gsh_cd  = gsh_level / (K_GSH_cd + gsh_level)
    Vmax_red_eff = Vmax_red * gf_m
    k_m17_eff = k_Met17 * f_Met25

    # Stage 1: 8 states
    def stage1(t, y):
        SeO3, s3i, h2s, nC, nHCy, nM, nAM, nAH = y
        u       = Vmax_SeO3 * SeO3 / (Km_SeO3 + SeO3)
        v_red   = Vmax_red_eff * gsh_red * s3i / (Km_red + s3i)
        v_m17   = k_m17_eff * h2s
        v_loss  = k_loss * h2s
        vm6     = k_Met6 * f_Met6 * nHCy
        v_trans = k_trans_base * nHCy
        vsam    = k_sam_base * nM
        vmt     = k_mt * nAM
        vsah    = k_sah * nAH
        v_sc    = k_sc_use * nC
        return [
            -(N_cells * u) / V_med,
            u - v_red,
            v_red - v_m17 - v_loss,
            v_trans - v_sc,
            v_m17 + vsah - vm6 - v_trans,
            vm6 - vsam,
            vsam - vmt,
            vmt - vsah,
        ]

    # Stage 2: 12 states
    def stage2(t, y):
        SeO3, Cd, s3i, h2s, nC, nHCy, nM, nAM, nAH, nCd, nQ, f_ind = y
        u       = Vmax_SeO3 * SeO3 / (Km_SeO3 + SeO3)
        uCd     = Vmax_Cd * Cd / (Km_Cd + Cd)
        v_red   = Vmax_red_eff * gsh_red * s3i / (Km_red + s3i)
        v_m17   = k_m17_eff * h2s
        v_loss  = k_loss * h2s
        vm6     = k_Met6 * f_Met6 * nHCy
        f_eff   = f_ind
        v_trans = k_trans_base * nHCy + k_trans_cd * nHCy * f_eff
        vsam    = k_sam_base * nM + k_sam_cd * nM * f_eff
        vmt     = k_mt * nAM
        vsah    = k_sah * nAH
        v_sc    = k_sc_use * nC
        qd      = k_qd * nC * nCd * gsh_cd
        cbd     = uCd
        df      = (1.0 - f_ind) / tau_ind
        return [
            -(N_cells * u) / V_med,
            -(N_cells * uCd) / V_med,
            u - v_red,
            v_red - v_m17 - v_loss,
            v_trans - v_sc - qd,
            v_m17 + vsah - vm6 - v_trans,
            vm6 - vsam,
            vsam - vmt,
            vmt - vsah,
            cbd - qd - k_Ycf1 * nCd,
            qd,
            df
        ]

    return stage1, stage2


def simulate(f_GSH1=1.0, f_Met25=1.0, f_Met6=1.0):
    s1, s2 = make_ode(f_GSH1, f_Met25, f_Met6)
    y0_1 = [SeO3_0, 0, 0, 0, 0, 0, 1e-20, 0]
    r1 = solve_ivp(s1, (0, T1), y0_1, method='LSODA', rtol=1e-8, atol=1e-28, max_step=3600)
    y1 = r1.y[:, -1]
    y0_2 = [y1[0], Cd_0, y1[1], y1[2], y1[3], y1[4], y1[5], y1[6], y1[7], 0, 0, 0]
    r2 = solve_ivp(s2, (T1, T2), y0_2, method='LSODA', rtol=1e-8, atol=1e-28, max_step=3600)
    qd  = r2.y[10, -1] * 1e18
    tot = (y1[1] + y1[2] + y1[3] + y1[4] + y1[5] + y1[6] + y1[7]) * 1e18
    sm  = y1[5] * 1e18
    sc  = y1[3] * 1e18
    hcy = y1[4] * 1e18
    s3i = y1[1] * 1e18
    sp  = sm / tot * 100 if tot > 0.01 else 0
    return qd, sp, sm, tot, sc, hcy, s3i, growth_factor(f_Met6)


if __name__ == '__main__':
    print("=" * 60)
    print("  CdSe QD v4.2 — H2Se 损失项版")
    print("  v4.1 → v4.2: d[H2Se]/dt -= k_loss * [H2Se]")
    print(f"  k_loss={k_loss}, k_qd={k_qd:.2e}")
    print("=" * 60)

    r_wt = simulate(1, 1, 1)
    wt_qd = r_wt[0]
    print(f"\n  WT QD = {wt_qd:.1f} amol")

    met6_vals = np.linspace(0, 5, 51)
    results = {}
    for fm6 in met6_vals:
        results[fm6] = simulate(1, 1, fm6)

    m3_qd = results[3.0][0]
    print(f"\n  文献锚点验证")
    print(f"  WT QD:      {wt_qd:.1f} amol   (文献 83)")
    print(f"  M3/WT QD:   {m3_qd/wt_qd:.2f}x       (文献 3.2x)")
    print(f"  SeMet%(WT): {results[1.0][1]:.1f}%       (文献 >90%)")

    # 交叉验证
    print(f"\n  交叉验证")
    tests = [
        ("WT",          1.0, 1.0, 1.0),
        ("P_GAL1-MET6", 1.0, 1.0, 3.0),
        ("Met25 f=2",   1.0, 2.0, 1.0),
        ("Met25 f=3",   1.0, 3.0, 1.0),
        ("Met25 f=5",   1.0, 5.0, 1.0),
        ("gsh1 KO",     0.0, 1.0, 1.0),
        ("met25 KO",    1.0, 0.0, 1.0),
        ("met6 KO",     1.0, 1.0, 0.0),
        ("MET6 x0.5",   1.0, 1.0, 0.5),
        ("GSH1 x5",     5.0, 1.0, 1.0),
    ]
    print(f"  {'基因型':<14} {'QD':>8} {'SeMet%':>7} {'QD/WT':>7}")
    for name, fg, fm25, fm6 in tests:
        r = simulate(fg, fm25, fm6)
        ratio = r[0]/wt_qd if wt_qd > 0.1 else 0
        print(f"  {name:<14} {r[0]:>8.1f} {r[1]:>6.1f}% {ratio:>6.2f}x")

    print(f"\n  Met25 过表达效应: f=2 -> {simulate(1,2,1)[0]/wt_qd:.2f}x, "
          f"f=3 -> {simulate(1,3,1)[0]/wt_qd:.2f}x, f=5 -> {simulate(1,5,1)[0]/wt_qd:.2f}x")

    # ============================================================
    # 图1: f_Met6 扫描 6 面板
    # ============================================================
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fm6_arr = np.array(met6_vals)

    ax = axes[0, 0]
    qds = [results[v][0] for v in met6_vals]
    ax.plot(fm6_arr, qds, '-', color='#2196F3', lw=2.5, label='v4.2')
    ax.axhline(y=wt_qd, color='#666', ls='--', lw=1, label=f'WT={wt_qd:.0f}')
    ax.axhline(y=wt_qd*3.2, color='#FF5722', ls='--', lw=1.2, label='lit 3.2x')
    ax.axvline(x=1, color='#999', ls=':', lw=1); ax.axvline(x=3, color='#999', ls=':', lw=1)
    ax.set_xlabel('f_Met6'); ax.set_ylabel('QD (amol/cell)')
    ax.set_title('f_Met6 -> QD yield'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    tots = [results[v][3] for v in met6_vals]
    sms  = [results[v][2] for v in met6_vals]
    ax.plot(fm6_arr, tots, '-', color='#4CAF50', lw=2.5, label='total Se')
    ax.plot(fm6_arr, sms,  '-', color='#FF9800', lw=2.5, label='SeMet')
    ax.axvline(x=1, color='#999', ls=':', lw=1)
    ax.set_xlabel('f_Met6'); ax.set_ylabel('amol/cell')
    ax.set_title('f_Met6 -> total Se & SeMet'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    gfs = [results[v][7] for v in met6_vals]
    ax.plot(fm6_arr, gfs, '-', color='#9C27B0', lw=2.5)
    ax.axhline(y=1.0, color='#666', ls='--', lw=1, label='WT=1.0')
    ax.set_xlabel('f_Met6'); ax.set_ylabel('growth factor')
    ax.set_title('growth coupling: f^1.50'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    smps = [results[v][1] for v in met6_vals]
    ax.plot(fm6_arr, smps, '-', color='#009688', lw=2.5)
    ax.axhline(y=90, color='#666', ls='--', lw=1, label='lit >90%')
    ax.set_xlabel('f_Met6'); ax.set_ylabel('SeMet%')
    ax.set_title('f_Met6 -> SeMet%'); ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(0, 105)

    ax = axes[1, 1]
    scs  = [results[v][4] for v in met6_vals]
    hcys = [results[v][5] for v in met6_vals]
    ax.plot(fm6_arr, hcys, '-', color='#E91E63', lw=2, label='SeHCy')
    ax2 = ax.twinx()
    ax2.plot(fm6_arr, scs, '-', color='#3F51B5', lw=2, label='SeCys')
    ax2.set_ylabel('SeCys', color='#3F51B5'); ax.set_ylabel('SeHCy', color='#E91E63')
    ax.set_xlabel('f_Met6')
    ax.set_title('f_Met6 -> SeCys & SeHCy pools')
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1+l2, lb1+lb2, fontsize=8, loc='upper left'); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    s1_wt, s2_wt = make_ode(1.0, 1.0, 1.0)
    y0_1 = [SeO3_0, 0, 0, 0, 0, 0, 1e-20, 0]
    r1 = solve_ivp(s1_wt, (0, T1), y0_1, method='LSODA', rtol=1e-8, atol=1e-28, max_step=3600)
    y1 = r1.y[:, -1]
    t_s2 = np.linspace(0, (T2-T1)/3600, 200)
    y0_2 = [y1[0], Cd_0, y1[1], y1[2], y1[3], y1[4], y1[5], y1[6], y1[7], 0, 0, 0]
    sol2 = solve_ivp(s2_wt, (T1, T2), y0_2, method='LSODA', t_eval=T1+t_s2*3600,
                     rtol=1e-8, atol=1e-28, max_step=3600)
    ax.plot(t_s2, sol2.y[10]*1e18, color='#FF5722', lw=2.5, label='QD')
    ax2b = ax.twinx()
    ax2b.plot(t_s2, sol2.y[9]*1e18, color='#795548', lw=2, ls='--', label='free Cd2+')
    ax.set_xlabel('Time after Cd (h)'); ax.set_ylabel('QD', color='#FF5722')
    ax2b.set_ylabel('free Cd2+', color='#795548')
    ax.set_title('Stage 2: QD & Cd dynamics (WT)')
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2b.get_legend_handles_labels()
    ax.legend(l1+l2, lb1+lb2, fontsize=8, loc='upper left'); ax.grid(alpha=0.3)

    plt.tight_layout(pad=2)
    plt.savefig('D:/CdSe_model_v4.2_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Fig1 saved: CdSe_model_v4.2_plot.png")

    # ============================================================
    # 图2: WT 48h 全程浓度曲线
    # ============================================================
    fig2, axes2 = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    s1, s2 = make_ode(1.0, 1.0, 1.0)
    y0_1 = [SeO3_0, 0, 0, 0, 0, 0, 1e-20, 0]
    t1 = np.linspace(0, T1/3600, 300)
    sol1 = solve_ivp(s1, (0, T1), y0_1, method='LSODA', t_eval=t1*3600, rtol=1e-8, atol=1e-28, max_step=3600)
    y1 = sol1.y[:, -1]
    t2 = np.linspace(0, (T2-T1)/3600, 300)
    y0_2 = [y1[0], Cd_0, y1[1], y1[2], y1[3], y1[4], y1[5], y1[6], y1[7], 0, 0, 0]
    sol2 = solve_ivp(s2, (T1, T2), y0_2, method='LSODA', t_eval=T1+t2*3600, rtol=1e-8, atol=1e-28, max_step=3600)
    t_full = np.concatenate([t1, 24 + t2])
    sc = 1e18

    se_s1 = (sol1.y[1]+sol1.y[2]+sol1.y[3]+sol1.y[4]+sol1.y[5]+sol1.y[6]+sol1.y[7]) * sc
    se_s2 = (sol2.y[2]+sol2.y[3]+sol2.y[4]+sol2.y[5]+sol2.y[6]+sol2.y[7]+sol2.y[8]) * sc
    se_full = np.concatenate([se_s1, se_s2])
    sm_full = np.concatenate([sol1.y[5]*sc, sol2.y[6]*sc])
    sc_full = np.concatenate([sol1.y[3]*sc, sol2.y[4]*sc])

    axes2[0].plot(t_full, se_full, color='#4CAF50', lw=2.5)
    axes2[0].axvline(x=24, color='#FF5722', ls='--', lw=1.5, label='Cd addition')
    axes2[0].set_ylabel('Total Se (amol/cell)')
    axes2[0].set_title('WT 48h: Total intracellular selenium'); axes2[0].legend(fontsize=8); axes2[0].grid(alpha=0.3)

    axes2[1].plot(t_full, sm_full, color='#FF9800', lw=2.5)
    axes2[1].axvline(x=24, color='#FF5722', ls='--', lw=1.5, label='Cd addition')
    axes2[1].set_ylabel('SeMet (amol/cell)')
    axes2[1].set_title('WT 48h: SeMet storage'); axes2[1].legend(fontsize=8); axes2[1].grid(alpha=0.3)

    axes2[2].plot(t_full, sc_full, color='#3F51B5', lw=2.5)
    axes2[2].axvline(x=24, color='#FF5722', ls='--', lw=1.5, label='Cd addition')
    axes2[2].set_ylabel('SeCys (amol/cell)'); axes2[2].set_xlabel('Time (h)')
    axes2[2].set_title('WT 48h: SeCys (QD precursor)'); axes2[2].legend(fontsize=8); axes2[2].grid(alpha=0.3)

    plt.tight_layout(pad=2)
    plt.savefig('D:/CdSe_model_v4.2_timecourse.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Fig2 saved: CdSe_model_v4.2_timecourse.png")

    # ============================================================
    # 图3: f_GSH1 / f_Met25 调控图 (重点: f_Met25 现在有响应)
    # ============================================================
    fig3, axes3 = plt.subplots(1, 3, figsize=(18, 6))
    gsh1_arr = np.linspace(0, 5, 26)
    met25_arr = np.linspace(0, 3, 16)

    qd_gsh1 = [simulate(g, 1, 1)[0] for g in gsh1_arr]
    ax = axes3[0]
    ax.plot(gsh1_arr, qd_gsh1, '-', color='#2196F3', lw=2.5)
    ax.axvline(x=1, color='#999', ls=':', lw=1); ax.axhline(y=wt_qd, color='#666', ls='--', lw=1)
    ax.set_xlabel('f_GSH1'); ax.set_ylabel('QD (amol/cell)')
    ax.set_title('f_GSH1 -> QD (GSH-QD coupled)'); ax.grid(alpha=0.3)

    qd_met25 = [simulate(1, m, 1)[0] for m in met25_arr]
    ax = axes3[1]
    ax.plot(met25_arr, qd_met25, '-', color='#FF9800', lw=2.5)
    ax.axvline(x=1, color='#999', ls=':', lw=1); ax.axhline(y=wt_qd, color='#666', ls='--', lw=1)
    ax.set_xlabel('f_Met25'); ax.set_ylabel('QD (amol/cell)')
    ax.set_title('f_Met25 -> QD (H2Se loss enabled)'); ax.grid(alpha=0.3)

    ax = axes3[2]
    QQ = np.zeros((len(gsh1_arr), len(met25_arr)))
    for i, g in enumerate(gsh1_arr):
        for j, m in enumerate(met25_arr):
            QQ[i, j] = simulate(g, m, 1)[0]
    im = ax.pcolormesh(met25_arr, gsh1_arr, QQ, cmap='YlOrRd', shading='auto')
    ax.axhline(y=1, color='#2196F3', ls='--', lw=1.5); ax.axvline(x=1, color='#2196F3', ls='--', lw=1.5)
    ax.set_xlabel('f_Met25'); ax.set_ylabel('f_GSH1')
    ax.set_title('QD (amol/cell): f_GSH1 x f_Met25')
    plt.colorbar(im, ax=ax)

    plt.tight_layout(pad=2)
    plt.savefig('D:/CdSe_model_v4.2_regulation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Fig3 saved: CdSe_model_v4.2_regulation.png")
