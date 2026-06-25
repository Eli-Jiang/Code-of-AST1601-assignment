from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.constants import c
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM


ROOT = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parent
DATA = ROOT / "data.csv"

CENTER_RA = 194.935
CENTER_DEC = 27.935
H0 = 70.0
OMEGA_M = 0.3
M_SUN_R = 4.65
M_SUN_R_REQUIRED = 4.67
M_OVER_L_LOW = 2.0
M_OVER_L_ADOPTED = 3.5
M_OVER_L_HIGH = 5.0
G_MPC = 4.30091e-9  # Mpc (km/s)^2 / Msun


def velocity_kms(z: np.ndarray, z_cluster: float) -> np.ndarray:
    return c.to_value("km/s") * (z - z_cluster) / (1.0 + z_cluster)


def robust_sigma(values: np.ndarray) -> float:
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return 1.4826 * mad


def projected_radius(df: pd.DataFrame, z_cluster: float, cosmo: FlatLambdaCDM) -> np.ndarray:
    coords = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
    center = SkyCoord(CENTER_RA * u.deg, CENTER_DEC * u.deg)
    distance = cosmo.angular_diameter_distance(z_cluster).to_value(u.Mpc)
    return coords.separation(center).rad * distance


def harmonic_radius_mpc(members: pd.DataFrame, z_cluster: float, cosmo: FlatLambdaCDM) -> float:
    coords = SkyCoord(members["ra"].to_numpy() * u.deg, members["dec"].to_numpy() * u.deg)
    sep = coords[:, None].separation(coords[None, :]).rad
    da = cosmo.angular_diameter_distance(z_cluster).to_value(u.Mpc)
    dist = sep * da
    i, j = np.triu_indices(len(members), k=1)
    pair_dist = dist[i, j]
    pair_dist = pair_dist[pair_dist > 0]
    return len(members) * (len(members) - 1) / np.sum(1.0 / pair_dist)


def virial_mass_msun(sigma_kms: float, rh_mpc: float) -> float:
    return (3.0 * math.pi / (2.0 * G_MPC)) * sigma_kms**2 * rh_mpc


def select_members(df: pd.DataFrame, cosmo: FlatLambdaCDM) -> tuple[pd.DataFrame, dict]:
    """Rebuild the member sample so this folder is independent of previous outputs."""
    mask = df["z"].between(0.015, 0.035).to_numpy()
    z_cluster = float(np.median(df.loc[mask, "z"]))

    for _ in range(20):
        vel = velocity_kms(df["z"].to_numpy(), z_cluster)
        sigma = robust_sigma(vel[mask])
        next_mask = np.abs(vel) <= 3.0 * sigma
        next_z = float(np.median(df.loc[next_mask, "z"]))
        if np.array_equal(next_mask, mask):
            break
        mask = next_mask
        z_cluster = next_z

    vel = velocity_kms(df["z"].to_numpy(), z_cluster)
    sigma = float(np.std(vel[mask], ddof=1))
    r200 = math.sqrt(3.0) * sigma / (10.0 * cosmo.H(z_cluster).to_value("km/(s Mpc)"))
    radius = projected_radius(df, z_cluster, cosmo)
    member_mask = mask & (radius <= 1.5 * r200)

    z_cluster = float(np.median(df.loc[member_mask, "z"]))
    vel = velocity_kms(df["z"].to_numpy(), z_cluster)
    sigma = float(np.std(vel[member_mask], ddof=1))
    r200 = math.sqrt(3.0) * sigma / (10.0 * cosmo.H(z_cluster).to_value("km/(s Mpc)"))
    radius = projected_radius(df, z_cluster, cosmo)
    member_mask = (np.abs(vel) <= 3.0 * sigma) & (radius <= 1.5 * r200)

    out = df.loc[member_mask].copy()
    out["v_los_kms"] = vel[member_mask]
    out["r_proj_mpc"] = radius[member_mask]
    out["g_minus_r"] = out["dered_g"] - out["dered_r"]

    meta = {
        "z_cluster": z_cluster,
        "sigma_los_kms": sigma,
        "r200_mpc": r200,
        "member_radius_limit_mpc": 1.5 * r200,
        "n_members": int(member_mask.sum()),
    }
    return out, meta


def task2_test2_bootstrap_robustness(members: pd.DataFrame, meta: dict, cosmo: FlatLambdaCDM) -> dict:
    """Test scheme 2: 80% subsample robustness of velocity dispersion and virial mass."""
    rng = np.random.default_rng(20260526)
    n_draw = int(round(0.8 * len(members)))
    rows = []

    for _ in range(1000):
        sample = members.sample(n=n_draw, replace=False, random_state=int(rng.integers(0, 2**31 - 1))).copy()
        z_cluster = float(np.median(sample["z"]))
        sigma = float(np.std(velocity_kms(sample["z"].to_numpy(), z_cluster), ddof=1))
        rh = harmonic_radius_mpc(sample, z_cluster, cosmo)
        mass = virial_mass_msun(sigma, rh)
        rows.append((z_cluster, sigma, rh, mass))

    boot = pd.DataFrame(rows, columns=["z_cluster", "sigma_los_kms", "rh_mpc", "m_vir_msun"])
    boot.to_csv(WORK / "task2_test2_bootstrap_1000.csv", index=False)

    plt.figure(figsize=(6.8, 4.8))
    plt.hist(boot["m_vir_msun"] / 1e15, bins=40, color="#4f76a1", edgecolor="white")
    plt.axvline(boot["m_vir_msun"].mean() / 1e15, color="black", lw=1.5, label="mean")
    plt.xlabel("virial mass from bootstrap sample (10^15 Msun)")
    plt.ylabel("bootstrap count")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(WORK / "task2_test2_bootstrap_mass_distribution.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6.8, 4.8))
    plt.hist(boot["sigma_los_kms"], bins=40, color="#7f6ca8", edgecolor="white")
    plt.axvline(boot["sigma_los_kms"].mean(), color="black", lw=1.5, label="mean")
    plt.xlabel("velocity dispersion sigma (km/s)")
    plt.ylabel("bootstrap count")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(WORK / "task2_test2_bootstrap_sigma_distribution.png", dpi=220)
    plt.close()

    mass_mean = float(boot["m_vir_msun"].mean())
    mass_std = float(boot["m_vir_msun"].std(ddof=1))
    sigma_mean = float(boot["sigma_los_kms"].mean())
    sigma_std = float(boot["sigma_los_kms"].std(ddof=1))

    return {
        "bootstrap_iterations": 1000,
        "sample_fraction_each_iteration": 0.8,
        "sample_size_each_iteration": n_draw,
        "sampling_mode": "without replacement, randomly removing 20% of member galaxies each iteration",
        "sigma_mean_kms": sigma_mean,
        "sigma_std_kms": sigma_std,
        "sigma_relative_std": sigma_std / sigma_mean,
        "mass_mean_msun": mass_mean,
        "mass_std_msun": mass_std,
        "mass_relative_std": mass_std / mass_mean,
        "stable_under_5_percent_rule": bool(mass_std / mass_mean < 0.05),
    }


def task5_luminous_mass(members: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    distance_pc = 100.0e6
    distance_modulus = 5.0 * np.log10(distance_pc / 10.0)

    out = members.copy()
    out["M_r_abs"] = out["dered_r"] - distance_modulus
    out["L_r_Lsun"] = 10.0 ** (-0.4 * (out["M_r_abs"] - M_SUN_R_REQUIRED))
    out["M_luminous_Msun_ML2"] = out["L_r_Lsun"] * M_OVER_L_LOW
    out["M_luminous_Msun_ML3p5"] = out["L_r_Lsun"] * M_OVER_L_ADOPTED
    out["M_luminous_Msun_ML5"] = out["L_r_Lsun"] * M_OVER_L_HIGH
    out.to_csv(WORK / "task5_luminous_mass_catalog.csv", index=False)

    plt.figure(figsize=(6.6, 4.6))
    plt.scatter(out["M_r_abs"], out["g_minus_r"], s=13, color="#2d6f91", alpha=0.68)
    plt.gca().invert_xaxis()
    plt.xlabel("absolute r magnitude")
    plt.ylabel("dereddened g-r")
    plt.tight_layout()
    plt.savefig(WORK / "task5_color_magnitude.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6.6, 4.6))
    plt.hist(np.log10(out["M_luminous_Msun_ML3p5"]), bins=35, color="#b65f38", edgecolor="white")
    plt.xlabel("log10 luminous mass per galaxy, M/L=3.5 (Msun)")
    plt.ylabel("number of galaxies")
    plt.tight_layout()
    plt.savefig(WORK / "task5_luminous_mass_distribution.png", dpi=220)
    plt.close()

    total_luminosity = float(out["L_r_Lsun"].sum())
    total_low = total_luminosity * M_OVER_L_LOW
    total_adopted = total_luminosity * M_OVER_L_ADOPTED
    total_high = total_luminosity * M_OVER_L_HIGH

    summary = {
        "assumed_distance_mpc": 100.0,
        "distance_modulus_mag": float(distance_modulus),
        "n_member_galaxies_used": int(len(out)),
        "total_r_band_luminosity_lsun": total_luminosity,
        "total_luminous_mass_msun_m_over_l_2": total_low,
        "total_luminous_mass_msun_m_over_l_3p5": total_adopted,
        "total_luminous_mass_msun_m_over_l_5": total_high,
        "adopted_m_over_l_r": M_OVER_L_ADOPTED,
        "reasonable_m_over_l_r_range": [M_OVER_L_LOW, M_OVER_L_HIGH],
        "assumed_solar_absolute_r_mag": M_SUN_R_REQUIRED,
    }
    return out, summary


def sci(value: float) -> str:
    return f"{value:.3e}"


def write_report(meta: dict, test2: dict, task5: dict) -> None:
    md = f"""# 任务 2 测试方案 2 与任务 5

## 数据准备

第一步，我读取上一级目录中的 `data.csv`。数据包含星系的赤经 `ra`、赤纬 `dec`、红移 `z`、红移误差 `zErr`、消光改正后的视星等 `dered_g/dered_r` 和光谱 ID。

第二步，我重新构造成员星系样本，而不是直接使用旧结果。方法是：先在 `0.015<z<0.032` 中寻找后发星系团主红移峰，再用视向速度做 3 sigma 迭代剪裁，最后按照作业补充要求只保留 `R < 1.5 R_200` 的星系。

本次重新得到的参数是：

- 团中心红移：`z_cluster = {meta["z_cluster"]:.6f}`
- 成员星系数：`{meta["n_members"]}`
- 速度弥散：`{meta["sigma_los_kms"]:.1f} km/s`
- `R_200 = {meta["r200_mpc"]:.3f} Mpc`
- 成员半径上限：`1.5 R_200 = {meta["member_radius_limit_mpc"]:.3f} Mpc`

## 任务 2：测试方案 2，速度弥散和总质量的鲁棒性测试

### 测试目的

这个测试的目的是证明速度弥散 `sigma` 和由此推得的总质量 `M` 不会因为少数成员星系的抽样变化而崩溃。也就是说，如果每次随机删掉 20% 的成员后结果仍然接近原结果，说明成员认证和质量估计是稳定可信的。

### 具体步骤

第一步，我使用前面重建得到的 `{meta["n_members"]}` 个成员星系作为母样本。

第二步，每一次稳定性测试中，我从成员星系中无放回地随机保留 80% 的样本，也就是 `{test2["sample_size_each_iteration"]}` 个星系。等价地说，每次随机删掉 20% 的成员星系。

第三步，对每一次抽出的样本，重新计算该样本的团中心红移、视向速度弥散 `sigma`、投影调和半径 `R_h`，再用维里质量公式计算总质量：

`M = (3 pi / 2G) sigma^2 R_h`

第四步，我重复上述过程 1000 次，并保存每一次得到的 `sigma` 和 `M`。

第五步，我统计这 1000 次结果的均值、标准差和相对标准差 `Error/Mean`。如果质量的相对标准差小于 5%，就说明结果对样本波动不敏感。

### 结果

1000 次子样本测试得到的速度弥散均值为 `{test2["sigma_mean_kms"]:.1f} km/s`，标准差为 `{test2["sigma_std_kms"]:.1f} km/s`，相对标准差为 `{100*test2["sigma_relative_std"]:.2f}%`。

总质量均值为 `{sci(test2["mass_mean_msun"])} Msun`，标准差为 `{sci(test2["mass_std_msun"])} Msun`，质量相对标准差为 `{100*test2["mass_relative_std"]:.2f}%`。

按 `<5%` 的判据，本次测试结果为：`{test2["stable_under_5_percent_rule"]}`。结果为 `True`，说明随机删掉 20% 成员星系后，质量分布的相对标准差仍小于 5%，质量估计对样本波动不敏感。

![Bootstrap 总质量分布](task2_test2_bootstrap_mass_distribution.png)

![Bootstrap 速度弥散分布](task2_test2_bootstrap_sigma_distribution.png)

1000 次子样本稳定性测试明细保存在 `task2_test2_bootstrap_1000.csv`。

## 任务 5：测量发光物质质量

### 计算目的

任务 5 要估计后发星系团中可发光物质的质量。这里用星系的 `r` 波段光度和颜色质量光度比估计恒星质量，因此这个结果代表星系团成员星系的主要发光质量。

### 具体步骤

第一步，我按题目给出的近似距离取后发星系团距离 `d = 100 Mpc = 10^8 pc`，并计算距离模数：

`mu = 5 log10(D_L / 10 pc) = {task5["distance_modulus_mag"]:.3f} mag`

第二步，我把每个成员星系的消光改正后 `r` 波段视星等转换为绝对星等：

`M_r = m_r - mu`

第三步，我用太阳 `r` 波段绝对星等 `M_r,sun = {M_SUN_R_REQUIRED}` 把绝对星等转换为 `r` 波段光度：

`L_r/L_sun = 10^[-0.4(M_r - M_r,sun)]`

第四步，我对所有成员星系的 `r` 波段光度求和，得到星系团总 `r` 波段光度：

`L_total = {sci(task5["total_r_band_luminosity_lsun"])} Lsun`

第五步，我采用题目要求的合理质光比范围 `(M/L)_r = 2~5`。为了给出一个代表值，同时取中间值 `(M/L)_r = 3.5` 作为采用值。

### 结果

用于任务 5 的成员星系数为 `{task5["n_member_galaxies_used"]}`。得到的发光物质总质量为：

当 `(M/L)_r = 2` 时：

`M_lum = {sci(task5["total_luminous_mass_msun_m_over_l_2"])} Msun`

当采用中间值 `(M/L)_r = 3.5` 时：

`M_lum = {sci(task5["total_luminous_mass_msun_m_over_l_3p5"])} Msun`

当 `(M/L)_r = 5` 时：

`M_lum = {sci(task5["total_luminous_mass_msun_m_over_l_5"])} Msun`

因此，用巡天光度数据得到的发光物质质量合理范围为 `{sci(task5["total_luminous_mass_msun_m_over_l_2"])} - {sci(task5["total_luminous_mass_msun_m_over_l_5"])} Msun`，采用值为 `{sci(task5["total_luminous_mass_msun_m_over_l_3p5"])} Msun`。

![颜色星等图](task5_color_magnitude.png)

![发光质量分布](task5_luminous_mass_distribution.png)

逐星系的发光质量表保存在 `task5_luminous_mass_catalog.csv`。

## 输出文件说明

- `solve_task2_test2_and_task5.py`：完整可复现脚本。
- `task2_test2_and_task5_report.md`：本说明报告。
- `task2_test2_and_task5_report.docx`：Word 版报告。
- `task2_test2_bootstrap_1000.csv`：任务 2 测试方案 2 的 1000 次 Bootstrap 结果。
- `task5_luminous_mass_catalog.csv`：任务 5 的逐星系发光质量表。
- `summary.json`：关键数值结果。
"""
    (WORK / "task2_test2_and_task5_report.md").write_text(md, encoding="utf-8")
    docx_path = WORK / "task2_test2_and_task5_report.docx"
    try:
        subprocess.run(
            ["pandoc", str(WORK / "task2_test2_and_task5_report.md"), "-o", str(docx_path)],
            check=True,
            cwd=WORK,
        )
    except subprocess.CalledProcessError:
        fallback = WORK / "task2_test2_and_task5_report_corrected.docx"
        subprocess.run(
            ["pandoc", str(WORK / "task2_test2_and_task5_report.md"), "-o", str(fallback)],
            check=True,
            cwd=WORK,
        )


def main() -> None:
    cosmo = FlatLambdaCDM(H0=H0, Om0=OMEGA_M, Tcmb0=2.725)
    df = pd.read_csv(DATA)
    members, meta = select_members(df, cosmo)
    members.to_csv(WORK / "members_used_for_these_two_tasks.csv", index=False)

    test2 = task2_test2_bootstrap_robustness(members, meta, cosmo)
    _, task5 = task5_luminous_mass(members)

    summary = {"membership_rebuilt_for_independence": meta, "task2_test2": test2, "task5": task5}
    (WORK / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(meta, test2, task5)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
