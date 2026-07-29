import requests
import xml.etree.ElementTree as ET

API_KEY = "E6BC6724-E010-3D7C-B6DD-FF06F832B729"
DOMAIN = "localhost"

TEST_LAT, TEST_LON = 35.1057147891365, 129.03441205823


# ===== 1. 지오코더 API: 위경도 좌표 -> 주소 변환 (역지오코딩) =====
def get_address_from_coords(lat, lon):
    url = "https://api.vworld.kr/req/address"
    params = {
        "service": "address",
        "request": "getAddress",
        "point": f"{lon},{lat}",  # VWorld는 (경도, 위도) 순서
        "type": "BOTH",  # ROAD(도로명), PARCEL(지번), BOTH(둘 다)
        "crs": "epsg:4326",
        "format": "json",
        "key": API_KEY,
        "domain": DOMAIN,
    }
    res = requests.get(url, params=params)
    print("\n=== [1. 역지오코딩 (좌표 -> 주소)] ===")
    if res.status_code == 200:
        data = res.json()
        result = data.get("response", {}).get("result", [])
        for item in result:
            print(
                f"- [{item.get('type')}] {item.get('text')} (zipcode: {item.get('zipcode')})"
            )
    else:
        print("요청 실패:", res.status_code)


# ===== 2. Data API: 특정 좌표 위치의 건물 속성 데이터 조회 =====
def get_building_data_by_point(lat, lon):
    url = "https://api.vworld.kr/req/data"
    params = {
        "service": "data",
        "request": "GetFeature",
        "data": "LT_C_SPBD",  # 건축물공간정보(건물 레이어)
        "geomFilter": f"POINT({lon} {lat})",
        "crs": "EPSG:4326",
        "format": "json",
        "key": API_KEY,
        "domain": DOMAIN,
    }
    res = requests.get(url, params=params)
    print("\n=== [2. Data API (좌표 기반 건물 속성 조회)] ===")
    if res.status_code == 200:
        data = res.json()
        features = (
            data.get("response", {})
            .get("result", {})
            .get("featureCollection", {})
            .get("features", [])
        )
        if features:
            for f in features:
                props = f.get("properties", {})
                print(
                    f"건물명: {props.get('buld_nm', 'N/A')} | 건물용도: {props.get('main_purps', 'N/A')}"
                )
                print(f"전체 속성: {props}")
        else:
            print("해당 좌표 위치에서 건물을 찾지 못했습니다.")
    else:
        print("요청 실패:", res.status_code)


# ===== 3. WFS API: 좌표 주변 BBOX 영역 내 공간데이터 조회 =====
def get_wfs_building_by_bbox(lat, lon, delta=0.0005):
    # 입력받은 좌표를 중심으로 작은 사각형(BBOX) 영역 생성
    min_x, max_x = lon - delta, lon + delta
    min_y, max_y = lat - delta, lat + delta

    url = "https://api.vworld.kr/req/wfs"
    params = {
        "key": API_KEY,
        "domain": DOMAIN,
        "service": "wfs",
        "version": "1.1.0",
        "request": "GetFeature",
        "typename": "lt_c_spbd",  # 건물정보 레이어명 (대소문자 구분 없음)
        "srsname": "EPSG:4326",
        "bbox": f"{min_x},{min_y},{max_x},{max_y},EPSG:4326",
    }
    res = requests.get(url, params=params)
    print("\n=== [3. WFS API (BBOX 기반 건물 데이터 조회)] ===")
    if res.status_code == 200:
        try:
            root = ET.fromstring(res.text)
            # GML/XML 응답 Parsing
            features = root.findall(".//{http://www.opengis.net/gml}featureMember")
            print(f"조회된 건물 객체 수: {len(features)}")
            for idx, ft in enumerate(features[:3]):  # 상위 3개만 출력
                print(f"\n--- 건물 #{idx+1} XML 데이터 ---")
                for child in ft.find("."):
                    tag_name = child.tag.split("}")[-1]
                    if child.text and child.text.strip():
                        print(f"  {tag_name}: {child.text.strip()}")
        except ET.ParseError:
            print("XML 파싱 에러:", res.text[:300])
    else:
        print("요청 실패:", res.status_code)


if __name__ == "__main__":
    get_address_from_coords(TEST_LAT, TEST_LON)
    get_building_data_by_point(TEST_LAT, TEST_LON)
    get_wfs_building_by_bbox(TEST_LAT, TEST_LON)