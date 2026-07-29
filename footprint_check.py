import requests
import numpy as np
from shapely.geometry import shape, Polygon
from shapely import wkt

VWORLD_API_KEY = "E6BC6724-E010-3D7C-B6DD-FF06F832B729"

# ===== 1. VWorld API로 좌표 -> 건물 폴리곤(GeoJSON) 조회 =====
def get_building_polygon(lat: float, lon: float, api_key: str = VWORLD_API_KEY):
    """
    VWorld 데이터API(Building) - 좌표 기준 반경 내 건물 폴리곤 검색
    (실제 서비스명/파라미터는 VWorld 개발자센터에서 발급받은 Building 레이어 기준으로 조정 필요)
    """
    url = "https://api.vworld.kr/req/data"
    params = {
        "service": "data",
        "request": "GetFeature",
        "data": "LT_C_BULDHFCT",  # 건물통합정보 레이어 (예시 코드, 실제 레이어ID 확인 필요)
        "key": api_key,
        "geomFilter": f"POINT({lon} {lat})",
        "buffer": "5",  # meter 단위 버퍼
        "format": "json",
        "geometry": "true",
        "crs": "EPSG:4326",
    }
    res = requests.get(url, params=params)
    res.raise_for_status()
    data = res.json()

    features = data.get("response", {}).get("result", {}).get("featureCollection", {}).get("features", [])
    if not features:
        raise ValueError("해당 좌표 근처에서 건물 폴리곤을 찾을 수 없습니다.")

    # 가장 가까운(첫 번째) 건물 사용
    geom = features[0]["geometry"]
    polygon = shape(geom)
    return polygon


# ===== 2. 폴리곤 -> 최소외접사각형 -> 장축 방위각 계산 =====
def get_ridge_azimuth(polygon: Polygon):
    """
    건물 폴리곤의 최소외접사각형(min bounding rectangle)을 구하고,
    긴 변의 방향(azimuth, 북=0 기준)을 반환.
    용마루는 이 장축과 평행하다고 가정.
    """
    mbr = polygon.minimum_rotated_rectangle
    coords = list(mbr.exterior.coords)[:-1]  # 마지막 점은 첫 점과 동일하므로 제외

    # 네 변의 길이 계산해서 가장 긴 변 찾기
    edges = []
    for i in range(4):
        p1 = np.array(coords[i])
        p2 = np.array(coords[(i + 1) % 4])
        length = np.linalg.norm(p2 - p1)
        edges.append((length, p1, p2))

    edges.sort(key=lambda e: e[0], reverse=True)
    _, p1, p2 = edges[0]  # 가장 긴 변 = 장축

    # 방위각 계산 (북=0, 시계방향 기준)
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    azimuth_rad = np.arctan2(dx, dy)
    azimuth_deg = (np.degrees(azimuth_rad) + 360) % 360

    # 장축 방향은 180도 대칭이므로 0~180 범위로 정규화
    ridge_azimuth = azimuth_deg % 180

    return ridge_azimuth


# ===== 3. 용마루 방향 -> 지붕 양쪽 사면 방위각(남쪽 기준) 산출 =====
def get_roof_slope_azimuths(ridge_azimuth_north: float):
    """
    ridge_azimuth_north: 용마루 방향, 북=0 기준, 0~180 범위
    지붕 두 사면은 용마루와 수직(±90도) 방향을 바라봄.
    반환값은 남쪽 기준(0=정남, +는 서쪽, -는 동쪽) 두 사면 방위각.
    """
    slope1_north = (ridge_azimuth_north + 90) % 360
    slope2_north = (ridge_azimuth_north - 90) % 360

    def to_south(az_north):
        az = az_north - 180
        return (az + 180) % 360 - 180

    slope1_south = to_south(slope1_north)
    slope2_south = to_south(slope2_north)

    return slope1_south, slope2_south


# ===== 4. 통합 실행 =====
def analyze_roof_orientation(lat: float, lon: float):
    polygon = get_building_polygon(lat, lon)
    ridge_az = get_ridge_azimuth(polygon)
    slope1, slope2 = get_roof_slope_azimuths(ridge_az)

    print(f"용마루 방향(북 기준): {ridge_az:.1f}°")
    print(f"지붕 사면 A 방위각(남쪽 기준): {slope1:.1f}°")
    print(f"지붕 사면 B 방위각(남쪽 기준): {slope2:.1f}°")

    return ridge_az, slope1, slope2


if __name__ == "__main__":
    # 예시: 앞서 카카오 지오코딩으로 얻은 lat, lon 사용
    lat, lon = 37.56637, 126.97792  # 테스트용 좌표
    ridge_az, slope1, slope2 = analyze_roof_orientation(lat, lon)