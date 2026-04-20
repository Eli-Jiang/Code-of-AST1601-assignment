# -*- coding: utf-8 -*-
import re
import math
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from itertools import combinations

# =========================
# 1. 读取文件
# =========================
file_path = r"D:\LSX\Grade2\天文学\两小儿辩日\地日距离测量.xlsx"   # 改成你的文件路径
df = pd.read_excel(file_path)

# 地点 | 杆长/cm | 影长/cm | 经度 | 纬度 | 太阳方位角 | 时间

# =========================
# 2. 经纬度统一为十进制度
# =========================
def parse_angle(x):
    """
    将经纬度统一转换为十进制度（decimal degree）。
    支持两种输入格式：
    1. 十进制度：
    2. 度分秒：

    返回：
        float：十进制度
    """
    # 1) 如果本来就是数字，说明已经是十进制度，直接返回
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)

    # 2) 转成字符串，去掉首尾空格
    s = str(x).strip()

    # 3) 如果字符串里不含“°”，就按十进制度处理
    #    例如 "113.612317"
    if '°' not in s:
        try:
            return float(s)
        except ValueError:
            return np.nan

    # 4) 如果含“°”，就按度分秒处理
    #    用正则提取里面的数字，例如：
    #    "118° 51' 13.370\"" -> [118, 51, 13.370]
    nums = re.findall(r'\d+(?:\.\d+)?', s)

    deg = float(nums[0])      # 度
    minute = float(nums[1])   # 分
    second = float(nums[2])   # 秒

    # 5) 度分秒转换为十进制度
    return deg + minute / 60.0 + second / 3600.0

df['经度_deg'] = df['经度'].apply(parse_angle)
df['纬度_deg'] = df['纬度'].apply(parse_angle)

# =========================
# 3. 时间统一
# =========================
df['时间_dt'] = pd.to_datetime(df['时间'])

# 时间是北京时间 UTC+8
TIMEZONE = 8

# =========================
# 4. 根据经纬度+时间计算太阳方位角
# 方位角定义：从正北开始，顺时针，单位 degree
# =========================
def solar_position(lat_deg, lon_deg, dt, timezone=8):    
    """
    返回：
    elevation_deg: 太阳高度角
    azimuth_deg:   太阳方位角（从正北顺时针）
    """
    # 一年中的第几天
    n = dt.timetuple().tm_yday

    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0

    # 年角 gamma
    gamma = 2.0 * math.pi / 365.0 * (n - 1 + (hour - 12) / 24.0)

    # 时间修正方程（分钟）
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )

    # 太阳赤纬（弧度）
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )

    # 真太阳时修正
    time_offset = eqtime + 4.0 * lon_deg - 60.0 * timezone
    tst = hour * 60.0 + time_offset

    # 时角（度）
    ha_deg = tst / 4.0 - 180.0
    ha = math.radians(ha_deg)

    lat = math.radians(lat_deg)

    # 天顶角
    cos_zenith = (
        math.sin(lat) * math.sin(decl)
        + math.cos(lat) * math.cos(decl) * math.cos(ha)
    )
    cos_zenith = min(1.0, max(-1.0, cos_zenith))
    zenith = math.acos(cos_zenith)
    elevation = 90.0 - math.degrees(zenith)

    # 方位角：从正北顺时针
    az = math.degrees(math.atan2(
        math.sin(ha),
        math.cos(ha) * math.sin(lat) - math.tan(decl) * math.cos(lat)
    ))
    azimuth = (az + 180.0) % 360.0

    return elevation, azimuth

# 若太阳方位角缺失，则补算
az_list = []
for i, row in df.iterrows():
    val = row.get('太阳方位角', np.nan)
    if pd.isna(val) or str(val).strip() == '':
        _, az = solar_position(row['纬度_deg'], row['经度_deg'], row['时间_dt'], TIMEZONE)
        az_list.append(az)
    else:
        az_list.append(float(val))

df['太阳方位角_deg'] = az_list

# =========================
# 5. 用杆长和影长算太阳高度角
# =========================
df['太阳高度角_deg_测量'] = np.degrees(np.arctan(df['杆长/cm'] / df['影长/cm']))

# 同时保存理论太阳高度角，方便对照
elev_list = []
for i, row in df.iterrows():
    elev, _ = solar_position(row['纬度_deg'], row['经度_deg'], row['时间_dt'], TIMEZONE)
    elev_list.append(elev)

df['太阳高度角_deg_理论'] = elev_list

# =========================
# 6. 为检验“天圆地方”模型，
#把各观测点位置表示成二维平面坐标，仍然是从真实经纬度出发计算
# =========================
R = 6371.0
lat0_deg = df['纬度_deg'].mean()
lon0_deg = df['经度_deg'].mean()

lat0 = np.radians(lat0_deg)
lon0 = np.radians(lon0_deg)

lat = np.radians(df['纬度_deg'].values)
lon = np.radians(df['经度_deg'].values)

df['x_km'] = R * (lon - lon0) * np.cos(lat0)
df['y_km'] = R * (lat - np.radians(lat0_deg))

# =========================
# 7. 两两地点真实地面距离
# =========================
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

pair_results = []
for i, j in combinations(range(len(df)), 2):
    d = haversine(df.loc[i, '经度_deg'], df.loc[i, '纬度_deg'],
                  df.loc[j, '经度_deg'], df.loc[j, '纬度_deg'])
    pair_results.append({
        '地点1': df.loc[i, '地点'],
        '地点2': df.loc[j, '地点'],
        '地面距离_km': d
    })

pair_df = pd.DataFrame(pair_results)

# =========================
# 8. “天圆地方”拟合共同太阳垂足和太阳高度
# 方位角：从正北顺时针
# 单位方向：x东向=sin(A), y北向=cos(A)
# =========================
alpha = np.radians(df['太阳高度角_deg_测量'].values)
az = np.radians(df['太阳方位角_deg'].values)

ux = np.sin(az)
uy = np.cos(az)

cot_alpha = 1.0 / np.tan(alpha)

x_site = df['x_km'].values
y_site = df['y_km'].values

def residuals(params):
    X, Y, H = params
    pred_x = x_site + H * cot_alpha * ux
    pred_y = y_site + H * cot_alpha * uy
    return np.concatenate([pred_x - X, pred_y - Y])

X0 = np.mean(x_site)
Y0 = np.mean(y_site)
H0 = 5000.0

result = least_squares(residuals, x0=[X0, Y0, H0])
X_fit, Y_fit, H_fit = result.x

df['太阳垂足_x_km'] = x_site + H_fit * cot_alpha * ux
df['太阳垂足_y_km'] = y_site + H_fit * cot_alpha * uy

df['残差_km'] = np.sqrt(
    (df['太阳垂足_x_km'] - X_fit) ** 2 +
    (df['太阳垂足_y_km'] - Y_fit) ** 2
)

df['地日距离_km'] = H_fit / np.sin(alpha)

# =========================
# 9. 输出结果
# =========================
print("===== 拟合结果 =====")
print(f"太阳垂足 = ({X_fit:.3f}, {Y_fit:.3f}) km")
print(f"太阳高度 H = {H_fit:.3f} km")
print(f"残差均值 = {df['残差_km'].mean():.3f} km")
print(f"残差最大值 = {df['残差_km'].max():.3f} km")
print(f"平均地日距离 = {df['地日距离_km'].mean():.3f} km")

print("\n===== 各地点结果 =====")
print(df[['地点', '经度_deg', '纬度_deg', '太阳方位角_deg',
          '太阳高度角_deg_测量', '太阳高度角_deg_理论',
          '残差_km', '地日距离_km']])

# =========================
# 10. 导出 Excel
# =========================
summary_df = pd.DataFrame({
    '拟合太阳垂足X_km': [X_fit],
    '拟合太阳垂足Y_km': [Y_fit],
    '拟合太阳高度H_km': [H_fit],
    '残差均值_km': [df['残差_km'].mean()],
    '残差最大值_km': [df['残差_km'].max()],
    '平均地日距离_km': [df['地日距离_km'].mean()]
})

out_file = "结果_统一坐标并补方位角.xlsx"
with pd.ExcelWriter(out_file, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='各地点结果', index=False)
    pair_df.to_excel(writer, sheet_name='地点两两距离', index=False)
    summary_df.to_excel(writer, sheet_name='拟合总结果', index=False)

print(f"\n结果已保存到: {out_file}")