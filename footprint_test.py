import requests
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape, Polygon, MultiPolygon, box, LineString
from shapely.affinity import rotate as shapely_rotate
from shapely.ops import transform as shapely_transform
from shapely.ops import split
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image, ImageDraw
import math

API_KEY = "E6BC6724-E010-3D7C-B6DD-FF06F832B729"
DOMAIN = "localhost"

to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True)  # UTM 52N (한국 대부분 커버)
to_wgs = Transformer.from_crs("EPSG:32652", "EPSG:4326", always_xy=True)

# ===== 1. 좌표 -> 건물 폴리곤 (MultiPolygon 처리 포함) =====
def get_building_polygon(lat: float, lon: float):
    url = "https://api.vworld.kr/req/data"
    params = {
        "service": "data",
        "request": "GetFeature",
        "data": "LT_C_SPBD",
        "key": API_KEY,
        "domain": DOMAIN,
        "geomFilter": f"POINT({lon} {lat})",
        "format": "json",
        "geometry": "true",
        "crs": "EPSG:4326",
        "size": "10",
    }
    res = requests.get(url, params=params)
    data = res.json()

    if data["response"]["status"] != "OK":
        raise ValueError("건물 폴리곤 조회 실패")

    features = data["response"]["result"]["featureCollection"]["features"]
    if not features:
        raise ValueError("해당 좌표를 포함하는 건물을 찾을 수 없습니다.")

    props = features[0]["properties"]
    geometry = shape(features[0]["geometry"])

    if isinstance(geometry, MultiPolygon):
        geometry = max(geometry.geoms, key=lambda p: p.area)

    return geometry, props


# ===== 2. 폴리곤 -> 용마루 방향(장축 방위각, 북 기준) =====
def get_ridge_azimuth(polygon: Polygon):
    mbr = polygon.minimum_rotated_rectangle
    coords = list(mbr.exterior.coords)[:-1]

    edges = []
    for i in range(4):
        p1 = np.array(coords[i])
        p2 = np.array(coords[(i + 1) % 4])
        length = np.linalg.norm(p2 - p1)
        edges.append((length, p1, p2))

    edges.sort(key=lambda e: e[0], reverse=True)
    _, p1, p2 = edges[0]

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    azimuth_rad = np.arctan2(dx, dy)
    azimuth_deg = (np.degrees(azimuth_rad) + 360) % 360

    return azimuth_deg % 180  # 0~180 범위로 정규화


# ===== 3. 용마루 방향 -> 지붕 두 사면 방위각 (남쪽 기준) =====
def get_roof_slope_azimuths(ridge_azimuth_north: float):
    slope1_north = (ridge_azimuth_north + 90) % 360
    slope2_north = (ridge_azimuth_north - 90) % 360

    def to_south(az_north):
        az = az_north - 180
        return (az + 180) % 360 - 180

    return to_south(slope1_north), to_south(slope2_north)


# ===== 4. 통합 실행 =====
def analyze_roof_orientation(lat: float, lon: float):
    polygon, props = get_building_polygon(lat, lon)
    print(f"건물명: {props.get('buld_nm', '(이름 없음)')}, "
          f"층수: {props.get('gro_flo_co', '?')}층")

    ridge_az = get_ridge_azimuth(polygon)
    slope1, slope2 = get_roof_slope_azimuths(ridge_az)

    print(f"용마루 방향(북 기준): {ridge_az:.1f}°")
    print(f"지붕 사면 A 방위각(남쪽 기준): {slope1:.1f}°")
    print(f"지붕 사면 B 방위각(남쪽 기준): {slope2:.1f}°")

    return ridge_az, slope1, slope2


def validate_with_satellite(lat, lon, output_path="roof_check.png"):
    ridge_az, slope1, slope2 = analyze_roof_orientation(lat, lon)

    url = "https://api.vworld.kr/req/image"
    params = {
        "service": "image",
        "request": "getmap",
        "key": API_KEY,
        "domain": DOMAIN,
        "center": f"{lon},{lat}",
        "zoom": "18",  # 19 -> 18로 수정 (최대 허용값)
        "size": "500,500",
        "format": "png",
        "basemap": "PHOTO",
    }
    res = requests.get(url, params=params)
    content_type = res.headers.get("Content-Type", "")

    if "image" not in content_type:
        print("\n이미지 응답이 아닙니다. 에러 내용:")
        print(res.text[:500])
        return ridge_az, slope1, slope2

    with open(output_path, "wb") as f:
        f.write(res.content)
    print(f"\n위성사진 저장됨 -> {output_path}")
    print(f"이 이미지에서 건물 지붕 능선(용마루) 방향과 계산값(북 기준 {ridge_az:.1f}°)이 육안으로 맞는지 비교해보세요.")

    return ridge_az, slope1, slope2


def draw_ridge_overlay(image_path, ridge_azimuth_north, output_path="roof_check_overlay.png"):
    """
    위성사진 중심(=조회 좌표)에 십자선과 계산된 용마루 방향선을 겹쳐 그림
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    cx, cy = w // 2, h // 2

    # 중심점 십자선 (조회한 좌표 위치)
    draw.line([(cx - 15, cy), (cx + 15, cy)], fill="red", width=3)
    draw.line([(cx, cy - 15), (cx, cy + 15)], fill="red", width=3)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline="red", width=2)

    # 용마루 방향선 (북=0, 시계방향 기준 -> 이미지 좌표는 y가 아래로 증가하므로 변환)
    length = 200
    rad = math.radians(ridge_azimuth_north)
    dx = length * math.sin(rad)
    dy = -length * math.cos(rad)  # 이미지에서 위쪽=북쪽이므로 y는 반대 부호

    draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill="yellow", width=4)

    img.save(output_path)
    print(f"오버레이 이미지 저장됨 -> {output_path}")
    print("빨간 십자선 = 조회 좌표 위치, 노란 선 = 계산된 용마루 방향(북 기준 {:.1f}°)".format(ridge_azimuth_north))


def check_aspect_ratio(polygon):
    mbr = polygon.minimum_rotated_rectangle
    coords = list(mbr.exterior.coords)[:-1]

    import numpy as np
    lengths = []
    for i in range(4):
        p1 = np.array(coords[i])
        p2 = np.array(coords[(i + 1) % 4])
        lengths.append(np.linalg.norm(p2 - p1))

    lengths.sort(reverse=True)
    long_side, short_side = lengths[0], lengths[2]  # 마주보는 변끼리 같으므로 0,2번
    ratio = long_side / short_side

    print(f"장변: {long_side*111000:.1f}m, 단변: {short_side*111000:.1f}m, 비율: {ratio:.2f}")
    if ratio < 1.2:
        print("⚠️ 가로/세로 비율이 거의 1:1 — 장축 판정이 불안정할 수 있음 (신뢰도 낮음)")
    return ratio


def latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, img_w, img_h):
    """위경도 -> 정적맵 이미지 픽셀 좌표 변환 (Web Mercator 기준)"""
    def project(lat, lon, zoom):
        siny = min(max(math.sin(math.radians(lat)), -0.9999), 0.9999)
        x = 256 * (0.5 + lon / 360) * (2 ** zoom)
        y = 256 * (0.5 - math.log((1 + siny) / (1 - siny)) / (4 * math.pi)) * (2 ** zoom)
        return x, y

    cx_world, cy_world = project(center_lat, center_lon, zoom)
    px_world, py_world = project(lat, lon, zoom)
    img_x = img_w / 2 + (px_world - cx_world)
    img_y = img_h / 2 + (py_world - cy_world)
    return img_x, img_y


def draw_polygon_overlay(image_path, polygon: Polygon, center_lat, center_lon,
                          zoom=18, output_path="roof_check_polygon.png"):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    # 실제 건물 폴리곤 외곽선을 픽셀 좌표로 변환
    pixel_coords = [
        latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, w, h)
        for lon, lat in polygon.exterior.coords
    ]
    draw.line(pixel_coords, fill="red", width=4)

    # 최소외접사각형(장축 판정에 쓰인 사각형)도 같이 표시
    mbr_coords = [
        latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, w, h)
        for lon, lat in polygon.minimum_rotated_rectangle.exterior.coords
    ]
    draw.line(mbr_coords, fill="yellow", width=3)

    img.save(output_path)
    print(f"저장됨 -> {output_path}  (빨간선=실제 건물 폴리곤, 노란선=장축 판정용 사각형)")


def polygon_to_utm(polygon_wgs84: Polygon) -> Polygon:
    return shapely_transform(lambda x, y: to_utm.transform(x, y), polygon_wgs84)


def polygon_to_wgs84(polygon_utm: Polygon) -> Polygon:
    return shapely_transform(lambda x, y: to_wgs.transform(x, y), polygon_utm)


def generate_module_layout(
    polygon_wgs84: Polygon,
    surface_azimuth_north: float,   # 모듈이 바라볼 방향 (북 기준, 도) - 지난 단계에서 구한 slope 값
    module_width: float = 1.0,      # 모듈 가로(m), 열 방향
    module_height: float = 2.0,     # 모듈 세로(m), 경사를 타고 내려가는 방향
    row_gap: float = 0.02,
    col_gap: float = 0.02,
    edge_margin: float = 0.5,       # 지붕 가장자리 이격거리(m)
    module_watt: float = 450,       # 모듈 1장당 용량(W)
):
    poly_m = polygon_to_utm(polygon_wgs84)

    poly_m_inset = poly_m.buffer(-edge_margin)
    if poly_m_inset.is_empty:
        raise ValueError("이격거리를 제외하면 모듈을 배치할 공간이 없습니다.")

    centroid = poly_m_inset.centroid
    # 회전시켜 "모듈 방향 = 좌표축"이 되도록 정렬
    poly_rot = shapely_rotate(poly_m_inset, -surface_azimuth_north, origin=centroid, use_radians=False)

    minx, miny, maxx, maxy = poly_rot.bounds
    step_x = module_width + col_gap
    step_y = module_height + row_gap

    modules_rot = []
    y = miny
    while y + module_height <= maxy:
        x = minx
        while x + module_width <= maxx:
            cell = box(x, y, x + module_width, y + module_height)
            if poly_rot.contains(cell):
                modules_rot.append(cell)
            x += step_x
        y += step_y

    # 원래 방향/좌표계로 복원 (시각화 및 후속 계산용)
    modules_wgs84 = [
        polygon_to_wgs84(shapely_rotate(cell, surface_azimuth_north, origin=centroid, use_radians=False))
        for cell in modules_rot
    ]

    total_count = len(modules_rot)
    total_capacity_kw = total_count * module_watt / 1000

    print(f"배치 가능 모듈 수: {total_count}장")
    print(f"예상 총 설비용량: {total_capacity_kw:.2f} kW")

    return modules_wgs84, total_count, total_capacity_kw


def draw_modules_overlay(image_path, modules_wgs84, center_lat, center_lon,
                          zoom=18, output_path="module_layout.png"):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for module_poly in modules_wgs84:
        pixel_coords = [
            latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, w, h)
            for lon, lat in module_poly.exterior.coords
        ]
        draw.polygon(pixel_coords, outline="red", width=2)

    img.save(output_path)
    print(f"저장됨 -> {output_path}")


def plot_module_layout_precise(poly_m_inset, modules_rot, output_path="module_layout_precise.png"):
    """
    UTM 미터 좌표계에서 폴리곤과 모듈 배치를 그대로 정밀하게 시각화 (위성사진 해상도 무관)
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # 건물(회전된 상태) 폴리곤 외곽선
    x, y = poly_m_inset.exterior.xy
    ax.plot(x, y, color="black", linewidth=2, label="건물 폴리곤(이격거리 적용)")

    # 모듈들
    for i, cell in enumerate(modules_rot):
        mx, my = cell.exterior.xy
        ax.fill(mx, my, facecolor="steelblue", edgecolor="white", linewidth=0.5, alpha=0.9)

    ax.set_aspect("equal")
    ax.set_title(f"모듈 배치 결과 ({len(modules_rot)}장)")
    ax.legend()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"저장됨 -> {output_path}")


def split_polygon_by_ridge(polygon_wgs84: Polygon, ridge_azimuth_north: float):
    """건물 폴리곤을 용마루 선 기준으로 두 개의 지붕 사면 폴리곤으로 분할"""
    poly_m = polygon_to_utm(polygon_wgs84)
    centroid = poly_m.centroid

    diag = ((poly_m.bounds[2] - poly_m.bounds[0]) ** 2 +
            (poly_m.bounds[3] - poly_m.bounds[1]) ** 2) ** 0.5

    rad = np.radians(ridge_azimuth_north)
    dx, dy = diag * np.sin(rad), diag * np.cos(rad)

    ridge_line = LineString([
        (centroid.x - dx, centroid.y - dy),
        (centroid.x + dx, centroid.y + dy),
    ])

    pieces = list(split(poly_m, ridge_line).geoms)
    if len(pieces) != 2:
        raise ValueError(f"용마루 선으로 폴리곤이 정확히 2개로 안 나뉘었습니다 (결과: {len(pieces)}개) — "
                          f"비정형 건물이라 이 방식이 안 맞을 수 있습니다.")

    # 어느 조각이 사면 A(slope1) 방향인지 내적으로 판별
    slope1_north = (ridge_azimuth_north + 90) % 360
    rad1 = np.radians(slope1_north)
    slope1_dir = np.array([np.sin(rad1), np.cos(rad1)])

    piece_a, piece_b = pieces
    vec_a = np.array([piece_a.centroid.x - centroid.x, piece_a.centroid.y - centroid.y])
    slope1_piece, slope2_piece = (piece_a, piece_b) if np.dot(vec_a, slope1_dir) > 0 else (piece_b, piece_a)

    return polygon_to_wgs84(slope1_piece), polygon_to_wgs84(slope2_piece)


def generate_gable_layout(polygon_wgs84: Polygon, **module_kwargs):
    """용마루형 지붕 전체 파이프라인: 분할 -> 사면별 배치 -> 합산"""
    ridge_az = get_ridge_azimuth(polygon_wgs84)
    slope1_south, slope2_south = get_roof_slope_azimuths(ridge_az)
    slope1_north = (slope1_south + 180) % 360
    slope2_north = (slope2_south + 180) % 360

    slope1_poly, slope2_poly = split_polygon_by_ridge(polygon_wgs84, ridge_az)

    modules1, count1, kw1 = generate_module_layout(slope1_poly, slope1_north, **module_kwargs)
    modules2, count2, kw2 = generate_module_layout(slope2_poly, slope2_north, **module_kwargs)

    print(f"\n[사면 A] 남향 기준 {slope1_south:.1f}° -> {count1}장, {kw1:.2f}kW")
    print(f"[사면 B] 남향 기준 {slope2_south:.1f}° -> {count2}장, {kw2:.2f}kW")
    print(f"[합계] {count1 + count2}장, {kw1 + kw2:.2f}kW")

    return modules1 + modules2, count1 + count2, kw1 + kw2


if __name__ == "__main__":
    lat, lon = 35.8314266762098, 128.519360993013

    print("=== 1. 건물 폴리곤 및 속성 조회 ===")
    polygon, props = get_building_polygon(lat, lon)
    print(f"건물명: {props.get('buld_nm', '(이름 없음)')}, 층수: {props.get('gro_flo_co', '?')}층")

    print("\n=== 2. 방위각 및 지붕 사면 분석 ===")
    ridge_az = get_ridge_azimuth(polygon)
    slope1, slope2 = get_roof_slope_azimuths(ridge_az)
    print(f"용마루 방향(북 기준): {ridge_az:.1f}°")
    print(f"지붕 사면 A 방위각(남쪽 기준): {slope1:.1f}°")
    print(f"지붕 사면 B 방위각(남쪽 기준): {slope2:.1f}°")

    print("\n=== 3. 가로/세로 비율 확인 (장축 신뢰도 검증) ===")
    check_aspect_ratio(polygon)

    print("\n=== 4. 위성사진 다운로드 ===")
    validate_with_satellite(lat, lon)

    print("\n=== 5. 위성사진 오버레이 시각화 (용마루 & 폴리곤) ===")
    # 5-1. 계산된 실제 용마루 방향선 오버레이
    draw_ridge_overlay("roof_check.png", ridge_azimuth_north=ridge_az)
    
    # 5-2. 실제 건물 외곽선 및 MBR 사각형 오버레이
    draw_polygon_overlay("roof_check.png", polygon, center_lat=lat, center_lon=lon, zoom=18)

    print("\n=== 6. [박공지붕] 2개 사면 분할 및 태양광 모듈 배치 (generate_gable_layout) ===")
    # split_polygon_by_ridge가 이 함수 내부에서 호출되어 지붕을 반으로 나누고 각 사면에 배치합니다.
    all_modules_wgs84, total_count, total_capacity_kw = generate_gable_layout(
        polygon,
        module_width=1.0,     # 모듈 가로(m)
        module_height=2.0,    # 모듈 세로(m)
        edge_margin=0.5,      # 지붕 테두리 이격거리(m)
        module_watt=450       # 모듈 용량(W)
    )

    print("\n=== 7. 위성사진 위에 최종 모듈 배치 오버레이 ===")
    draw_modules_overlay("roof_check.png", all_modules_wgs84, center_lat=lat, center_lon=lon, zoom=18, output_path="gable_module_layout.png")

    print("\n=== 8. [정밀 시각화] UTM 좌표계 기반 Matplotlib 플롯 (plot_module_layout_precise) ===")
    # split_polygon_by_ridge로 나뉜 첫 번째 사면(Slope A)을 정밀 플롯팅해봅니다.
    slope1_poly, slope2_poly = split_polygon_by_ridge(polygon, ridge_az)
    
    # 1번 사면 UTM 변환 및 이격거리 적용
    slope1_utm = polygon_to_utm(slope1_poly)
    slope1_inset = slope1_utm.buffer(-0.5)
    
    if not slope1_inset.is_empty:
        slope1_north = (ridge_az + 90) % 360
        centroid = slope1_inset.centroid
        
        # 정렬 회전
        slope1_rot = shapely_rotate(slope1_inset, -slope1_north, origin=centroid, use_radians=False)
        
        # 모듈 격자 생성 (회전된 상태)
        minx, miny, maxx, maxy = slope1_rot.bounds
        step_x, step_y = 1.0 + 0.02, 2.0 + 0.02
        modules1_rot = []
        y = miny
        while y + 2.0 <= maxy:
            x = minx
            while x + 1.0 <= maxx:
                cell = box(x, y, x + 1.0, y + 2.0)
                if slope1_rot.contains(cell):
                    modules1_rot.append(cell)
                x += step_x
            y += step_y

        # UTM 정밀 배치 플롯 이미지 저장
        plot_module_layout_precise(slope1_rot, modules1_rot, output_path="roof_slope1_precise.png")
