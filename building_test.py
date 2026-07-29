import requests
import pandas as pd
import numpy as np
from pvlib import solarposition, irradiance, location
from datetime import datetime
import pytz

# ===== 1. 카카오 API로 주소 -> 위경도 변환 =====
KAKAO_API_KEY = "3b0545d36adb734d199a3d683e9afabc"

# ===== 1. 주소 -> 위경도 =====
def geocode_address(address: str, api_key: str = KAKAO_API_KEY):
    url = "https://dapi.kakao.com/v2/local/search/address.json"
    headers = {"Authorization": f"KakaoAK {api_key}"}
    params = {"query": address}
    res = requests.get(url, headers=headers, params=params)
    res.raise_for_status()
    data = res.json()
    if not data["documents"]:
        raise ValueError(f"주소를 찾을 수 없습니다: {address}")
    doc = data["documents"][0]
    return float(doc["y"]), float(doc["x"])  # lat, lon


# ===== 2. 남쪽 기준 방위각으로 변환하는 헬퍼 =====
def to_south_azimuth(north_azimuth):
    """pvlib 기본(북=0) -> 남쪽 기준(남=0, 동=-90, 서=+90)으로 변환"""
    az = north_azimuth - 180
    az = (az + 180) % 360 - 180  # -180~180 범위로 정규화
    return az


# ===== 3. 연간 태양 경로 + 청천공 일사량 계산 =====
def get_annual_clearsky(lat, lon, tz="Asia/Seoul", year=2025):
    site = location.Location(lat, lon, tz=tz, altitude=0)
    times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00",
                           freq="1h", tz=tz)

    solpos = site.get_solarposition(times)
    clearsky = site.get_clearsky(times, model="ineichen")  # ghi, dni, dhi

    df = pd.concat([solpos, clearsky], axis=1)
    # 태양이 지평선 위에 있을 때만 유효
    df = df[df["apparent_elevation"] > 0]
    return df


# ===== 4. tilt/azimuth 조합별 연간 누적 POA 일사량 계산 =====
def find_optimal_tilt_azimuth(df, tilt_range=range(0, 61, 5),
                               azimuth_range=range(-90, 91, 10)):
    """
    tilt_range: 경사각 후보 (0~60도, 5도 간격)
    azimuth_range: 남쪽 기준 방위각 후보 (-90=동쪽, 0=정남, +90=서쪽), 10도 간격
    """
    results = []

    for tilt in tilt_range:
        for az_south in azimuth_range:
            # pvlib은 방위각을 북=0 기준으로 받으므로 다시 변환 (남=0 -> 북=0)
            surface_azimuth_north = (az_south + 180) % 360

            poa = irradiance.get_total_irradiance(
                surface_tilt=tilt,
                surface_azimuth=surface_azimuth_north,
                solar_zenith=df["apparent_zenith"],
                solar_azimuth=df["azimuth"],
                dni=df["dni"],
                ghi=df["ghi"],
                dhi=df["dhi"],
                model="isotropic"
            )

            annual_poa = poa["poa_global"].sum()  # Wh/m^2, 연간 누적
            results.append({
                "tilt": tilt,
                "azimuth_south": az_south,
                "annual_poa_kWh_m2": annual_poa / 1000
            })

    result_df = pd.DataFrame(results)
    best = result_df.loc[result_df["annual_poa_kWh_m2"].idxmax()]
    return result_df, best


# ===== 5. 통합 실행 함수 =====
def optimize_solar_layout(address: str):
    lat, lon = geocode_address(address)
    print(f"주소: {address} -> 위도 {lat:.5f}, 경도 {lon:.5f}")

    df = get_annual_clearsky(lat, lon)
    result_df, best = find_optimal_tilt_azimuth(df)

    print("\n=== 최적 배치 결과 ===")
    print(f"최적 경사각(tilt): {best['tilt']:.0f}°")
    print(f"최적 방위각(남쪽 기준): {best['azimuth_south']:.0f}° "
          f"({'정남' if best['azimuth_south']==0 else ('동쪽으로 치우침' if best['azimuth_south']<0 else '서쪽으로 치우침')})")
    print(f"연간 예상 누적 일사량: {best['annual_poa_kWh_m2']:.1f} kWh/m²")

    return result_df, best


if __name__ == "__main__":
    address = "서울특별시 중구 세종대로 110"
    result_df, best = optimize_solar_layout(address)