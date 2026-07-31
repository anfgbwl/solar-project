import streamlit as st                          # 웹 UI 프레임워크 (버튼, 슬라이더, 이미지 표시 등)
import requests                                 # 카카오/브이월드 API에 HTTP 요청 보낼 때 사용
import numpy as np                              # 벡터/각도 계산, 배열 연산
import math                                     # 위경도-픽셀 변환 시 삼각함수 계산 시 사용
import io                                       # API가 준 이미지 바이트를 PIL 이미지로 바로 읽는 용도
import json                                     # JS <-> Python 데이터 전달용
from PIL import Image, ImageDraw                # 위성사진 위에 폴리곤/모듈 그리는 시각화 기능

import streamlit.components.v1 as components    # 카카오 지도 커스텀 컴포넌트용

from pvlib import location, irradiance          # 태양 위치/일사량 계산**발전량 추정 엔진
import pandas as pd                             # 시간대별 데이터 관리 DataFrame

from pyproj import Transformer                                                      # 위경도-UTM 좌표계 변환기
from shapely.geometry import shape, Polygon, MultiPolygon, box, LineString          # 도형(폴리곤/사각형/선분)
import shapely.affinity as affinity
from shapely.affinity import rotate as shapely_rotate                               # 폴리곤 회전
from shapely.ops import transform as shapely_transform                              # 폴리곤 좌표계 변경
from shapely.ops import split                                                       # 폴리곤 자르는 용도(용마루선)
from shapely.ops import unary_union                                                 # 여러 장애물 폴리곤을 하나로 합칠 때 사용

from streamlit_image_coordinates import streamlit_image_coordinates                 # 직접 위성사진 위에 지붕 그리기


# API 키 설정
KAKAO_REST_API_KEY = "3b0545d36adb734d199a3d683e9afabc"                             # 카카오 지오코딩 개인 API Key
KAKAO_JS_KEY = "e423587a7f23d373ce7f37dd556cb724"                                   # 카카오 JS Key
VWORLD_API_KEY = "E6BC6724-E010-3D7C-B6DD-FF06F832B729"                             # 브이월드 개인 API Key
DOMAIN = "localhost"


# 좌표 변환기: 생성 한번만, 재사용
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True)            # 위경도(4326) -> UTM 52N(미터 단위, 한국 대부분 커버)
to_wgs = Transformer.from_crs("EPSG:32652", "EPSG:4326", always_xy=True)            # 반대로 UTM -> 위경도 (결과를 다시 지도에 그릴 때 필요)


#------------------------------------------------------------
# 0. 태양 위치 / 일사량 계산 (pvlib 담당 구간)
# ------------------------------------------------------------
@st.cache_data(ttl=3600) # 같은 (lat, lon)으로 재호출되면 1시간 동안 캐시된 값을 그대로 반환 (Streamlit 재실행 구조에서 중복 계산 방지)
def get_annual_clearsky_cached(lat: float, lon: float, year: int = 2025):
    """위경도 기준 연간 청천공 일사량 + 태양위치 (캐싱해서 중복 계산 방지)"""
    lat, lon = round(lat, 4), round(lon, 4)  # 좌표를 소수 4자리로 반올림 (미세한 좌표 차이로 캐시가 매번 안 걸리는 것 방지)
    site = location.Location(lat, lon, tz="Asia/Seoul", altitude=0)                 # pvlib 지점 객체 생성 (시간대: 한국 표준시)
    times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="1h", tz="Asia/Seoul")
    solpos = site.get_solarposition(times)                                          # 각 시간마다 태양 고도각/방위각 계산
    clearsky = site.get_clearsky(times, model="ineichen")                           # 맑은 날 가정한 일사량(GHI/DNI/DHI) 추정 (Ineichen 모델)
    df = pd.concat([solpos, clearsky], axis=1)                                      # 두 결과를 하나의 표로 합침
    return df[df["apparent_elevation"] > 0]                                         # 태양이 지평선 아래(밤)인 시간대는 제외하고 반환


def estimate_annual_yield_kwh_per_kw(lat, lon, tilt, surface_azimuth_south, performance_ratio=0.8):
    """
    특정 tilt/azimuth 조합의 연간 예상 발전량 (kWh / kW 설비용량 기준)
    performance_ratio: 인버터 손실, 온도 손실, 배선 손실 등을 반영한 종합 효율 (실무 통상 0.75~0.85)
    """
    df = get_annual_clearsky_cached(lat, lon)                                       # 캐싱된 연간 일사량 데이터 가져오기
    surface_azimuth_north = (surface_azimuth_south + 180) % 360                     # pvlib은 북=0 기준이라, 남쪽 기준 입력값을 북쪽 기준으로 변환

    poa = irradiance.get_total_irradiance(                                          # 이 모듈 표면이 실제로 받는 일사량(POA, Plane of Array) 계산
        surface_tilt=tilt,                                                          # 모듈 경사각
        surface_azimuth=surface_azimuth_north,                                      # 모듈이 바라보는 방향(북 기준)
        solar_zenith=df["apparent_zenith"],                                         # 태양 천정각(=90-고도각) 시계열
        solar_azimuth=df["azimuth"],                                                # 태양 방위각 시계열
        dni=df["dni"], ghi=df["ghi"], dhi=df["dhi"],                                # 직달/전천/산란 일사량
        model="isotropic",                                                          # 하늘 확산광을 균일하다고 가정하는 단순 모델
    )
    annual_poa_kwh_m2 = poa["poa_global"].sum() / 1000  # 시간별 W/m²를 1년치 합산 후 Wh->kWh로 환산 (m²당 연간 일사에너지)
    # 표준시험조건(1000W/m²)에서 1㎡가 곧 1kWp에 대응한다고 근사 -> POA(kWh/m²) 값을 그대로 kWh/kWp로 사용
    return annual_poa_kwh_m2 * performance_ratio                                    # 실제 손실을 반영해 최종 kWh/kWp 산출


def find_optimal_flat_orientation_fast(lat, lon, tilt_range=range(10, 36, 5), azimuth_range=range(-60, 61, 15)): 
    # 평지붕(자유 배치)용: 여러 tilt/azimuth 조합 중 연간 발전량이 가장 높은 조합을 찾는 함수 (numpy 벡터화 버전)
    df = get_annual_clearsky_cached(lat, lon)                                       # 캐싱된 연간 일사량 데이터

    zenith = df["apparent_zenith"].to_numpy()                                       # pandas Series -> numpy 배열 (연산 속도 위해)
    sun_az = df["azimuth"].to_numpy()
    dni = df["dni"].to_numpy()
    ghi = df["ghi"].to_numpy()
    dhi = df["dhi"].to_numpy()

    tilts = np.array(list(tilt_range))                                              # 후보 경사각들 (예: 10,15,20,25,30,35)
    azimuths_south = np.array(list(azimuth_range))                                  # 후보 방위각들, 남쪽 기준 (예: -60~60, 15도 간격)
    azimuths_north = (azimuths_south + 180) % 360                                   # pvlib 계산용으로 북쪽 기준 변환

    # tilt x azimuth 모든 조합을 2차원 격자로 생성
    tilt_grid, az_grid = np.meshgrid(tilts, azimuths_north, indexing="ij")
    tilt_flat = tilt_grid.ravel()[:, None]                                          # (조합 수, 1) 형태로 펼침 - 아래서 시간축과 브로드캐스팅하기 위함
    az_flat = az_grid.ravel()[:, None]                                              # (조합 수, 1)

    poa = irradiance.get_total_irradiance(                                          # (조합 수, 1) x (1, 시간 수) 형태로 한 번에 모든 조합·모든 시간대 계산
        surface_tilt=tilt_flat,
        surface_azimuth=az_flat,
        solar_zenith=zenith[None, :],                                               # (1, 시간 수)로 차원 맞춤
        solar_azimuth=sun_az[None, :],
        dni=dni[None, :], ghi=ghi[None, :], dhi=dhi[None, :],
        model="isotropic",
    )

    annual_kwh_m2 = poa["poa_global"].sum(axis=1) / 1000                            # 각 조합별로 시간 축을 합산 -> 조합 수만큼의 연간 발전량 배열
    best_idx = np.argmax(annual_kwh_m2)                                             # 그중 발전량이 최대인 조합의 인덱스

    best_tilt = tilt_grid.ravel()[best_idx]                                         # 최적 경사각
    best_az_south = azimuths_south[np.unravel_index(best_idx, tilt_grid.shape)[1]]  # 최적 방위각(남쪽 기준으로 다시 변환)
    best_yield = annual_kwh_m2[best_idx]                                            # 최적 조합의 연간 kWh/kWp

    return best_tilt, best_az_south, best_yield                                     # (경사각, 남쪽기준 방위각, kWh/kWp) 반환


# ------------------------------------------------------------
# 1. API - 주소 및 건물 정보 조회
# ------------------------------------------------------------
@st.cache_data(ttl=3600)  # 같은 주소 재검색 시 API 재호출 없이 캐시 반환
def get_location_info(address):
    url = "https://dapi.kakao.com/v2/local/search/address.json"
    headers = {"Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"}                    # 카카오는 Bearer가 아니라 KakaoAK 방식 인증
    params = {"query": address}
    res = requests.get(url, headers=headers, params=params, timeout=10)             # 10초 타임아웃 설정
    if res.status_code == 200:
        docs = res.json().get("documents", [])
        if docs:
            return float(docs[0]["y"]), float(docs[0]["x"]), docs[0]["address_name"]    # 위도, 경도, 정제된 주소명 반환
    return None, None, None         # 검색 실패 시 3개 다 None (호출부에서 별도 예외처리는 안 돼 있음 - 주소 오탈자 시 이후 코드에서 에러날 수 있음)

@st.cache_data(ttl=3600)
def get_building_polygon(lat: float, lon: float):
    url = "https://api.vworld.kr/req/data"
    params = {
        "service": "data", "request": "GetFeature", "data": "LT_C_SPBD",            # LT_C_SPBD = 건물통합정보 레이어ID (실제 확인된 값)
        "key": VWORLD_API_KEY, "domain": DOMAIN,
        "geomFilter": f"POINT({lon} {lat})", "format": "json",                      # 이 좌표를 포함하는 건물 검색
        "geometry": "true", "crs": "EPSG:4326", "size": "10",
    }
    res = requests.get(url, params=params)
    data = res.json()
    if data.get("response", {}).get("status") != "OK":                              # VWorld는 HTTP 200이어도 status 필드로 성공/실패 구분함
        raise ValueError("건물 폴리곤 조회 실패 (VWorld API)")

    features = data["response"]["result"]["featureCollection"]["features"]
    if not features:
        raise ValueError("해당 좌표를 포함하는 건물을 찾을 수 없습니다.")

    props = features[0]["properties"]                                               # 건물명, 층수 등 속성 정보
    geometry = shape(features[0]["geometry"])                                       # GeoJSON -> shapely 도형 객체로 변환
    if isinstance(geometry, MultiPolygon):                                          # 건물이 여러 조각으로 분리돼 있으면
        geometry = max(geometry.geoms, key=lambda p: p.area)                        # 그중 면적이 가장 큰 조각만 대표로 사용
    
    return geometry, props


# ------------------------------------------------------------
# 2. 카카오 지도 JS 그리기 도구
# ------------------------------------------------------------
def render_kakao_draw_map(center_lat, center_lon, kakao_js_key, height=650):
    """
    카카오맵을 위성사진(HYBRID) 모드로 띄우고, 클릭으로 지붕/용마루선/장애물을 그리는
    순수 JS 도구. Streamlit 컴포넌트가 아니라서 그린 결과가 파이썬으로 자동으로
    넘어오진 않고, 화면의 '좌표 내보내기' 버튼을 누르면 텍스트박스에 JSON이 뜨는데
    그걸 사용자가 직접 복사해서 아래 Streamlit 입력창에 붙여넣는 방식(수동 연동).
    """
    html_template = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { font-family: sans-serif; margin: 0; }
  #map { width: 100%; height: __MAPHEIGHT__px; }
  .toolbar { margin-bottom: 6px; }
  button { margin-right: 6px; margin-bottom: 4px; padding: 6px 10px; cursor: pointer; }
  #output { width: 100%; height: 90px; margin-top: 6px; font-family: monospace; font-size: 11px; box-sizing: border-box; }
  .status { font-size: 13px; margin-top: 6px; color: #333; }
</style>
</head>
<body>
<div class="toolbar">
  <button id="btn-roof" onclick="setMode('roof')">지붕 그리기</button>
  <button id="btn-ridge" onclick="setMode('ridge')">용마루선 그리기</button>
  <button id="btn-obstacle" onclick="setMode('obstacle')">장애물 그리기</button>
  <button onclick="finishCurrent()">현재 도형 완성</button>
  <button onclick="undoPoint()">마지막 점/도형 취소</button>
  <button onclick="resetAll()">지도 위 전체 초기화</button>
  <button onclick="exportData()" style="background:#FEE500;">좌표 내보내기 (아래 박스에 표시)</button>
</div>
<div id="map"></div>
<div class="status" id="status">모드: 지붕 그리기 | 지붕 0개, 용마루선 0개, 장애물 0개</div>
<textarea id="output" readonly placeholder="여기에 좌표 JSON이 표시됩니다. 전체 선택(Ctrl+A) 후 복사해서 아래 Streamlit 입력창에 붙여넣으세요."></textarea>
 
<script src="//dapi.kakao.com/v2/maps/sdk.js?appkey=__KAKAOKEY__"></script>
<script>
var map = new kakao.maps.Map(document.getElementById('map'), {
  center: new kakao.maps.LatLng(__LAT__, __LON__),
  level: 2                                    // 숫자가 작을수록 확대 (1~14, 건물 단위는 1~3 권장)
});
map.setMapTypeId(kakao.maps.MapTypeId.HYBRID);  // 위성사진 + 도로/라벨 같이 표시 (SKYVIEW로 바꾸면 라벨 없는 순수 위성사진)
 
var mode = 'roof';                 // 현재 그리기 모드: roof / ridge / obstacle
var currentPoints = [];            // 지금 그리는 중인 점들 (kakao.maps.LatLng 객체)
var currentMarkers = [];           // 지금 그리는 중인 점들의 화면 표시용 원(circle) 오버레이
var currentLine = null;            // 지금 그리는 중인 임시 연결선
 
var roofs = [];                    // 완성된 지붕들: {overlay, points:[[lat,lng],...]}
var ridges = [];                   // 완성된 용마루선들: {overlay, points:[[lat,lng],[lat,lng]]}
var obstacles = [];                // 완성된 장애물들: {overlay, points:[[lat,lng],...]}
 
function modeColor() {
  if (mode === 'roof') return '#FF0000';
  if (mode === 'ridge') return '#00CC00';
  return '#808080';
}
 
function setMode(m) {
  mode = m;
  clearCurrent();       // 모드를 바꾸면 그리던 중인 임시 점들은 취소
  updateStatus();
}
 
function clearCurrent() {
  currentPoints = [];
  currentMarkers.forEach(function(mk){ mk.setMap(null); });
  currentMarkers = [];
  if (currentLine) { currentLine.setMap(null); currentLine = null; }
}
 
function updateStatus() {
  var modeLabel = mode === 'roof' ? '지붕 그리기' : (mode === 'ridge' ? '용마루선 그리기' : '장애물 그리기');
  document.getElementById('status').innerText =
    '모드: ' + modeLabel + ' | 지붕 ' + roofs.length + '개, 용마루선 ' + ridges.length + '개, 장애물 ' + obstacles.length + '개'
    + ' (현재 찍은 점: ' + currentPoints.length + '개)';
}
 
// 지도 클릭 -> 점 하나 추가
kakao.maps.event.addListener(map, 'click', function(mouseEvent) {
  var latlng = mouseEvent.latLng;
  currentPoints.push(latlng);
 
  var marker = new kakao.maps.Circle({                 // 클릭 지점 표시용 작은 원
    map: map, center: latlng, radius: 1,
    strokeWeight: 6, strokeColor: modeColor(), strokeOpacity: 1,
    fillColor: modeColor(), fillOpacity: 1
  });
  currentMarkers.push(marker);
 
  if (currentLine) currentLine.setMap(null);
  if (currentPoints.length >= 2) {                      // 점이 2개 이상이면 임시 연결선도 표시
    currentLine = new kakao.maps.Polyline({
      map: map, path: currentPoints, strokeWeight: 3, strokeColor: modeColor(), strokeOpacity: 0.9
    });
  }
 
  // 용마루선/장애물은 클릭 2번이면 자동으로 도형 완성 (지붕은 점을 몇 개 찍을지 몰라서 수동 완성)
  if ((mode === 'ridge' || mode === 'obstacle') && currentPoints.length === 2) {
    finishCurrent();
  }
 
  updateStatus();
});
 
function finishCurrent() {
  if (mode === 'roof') {
    if (currentPoints.length < 3) { alert('지붕은 점을 3개 이상 찍어야 합니다.'); return; }
    var polygon = new kakao.maps.Polygon({
      map: map, path: currentPoints, strokeWeight: 2, strokeColor: '#FF0000',
      fillColor: '#FF0000', fillOpacity: 0.25
    });
    roofs.push({ overlay: polygon, points: currentPoints.map(function(p){ return [p.getLat(), p.getLng()]; }) });
 
  } else if (mode === 'ridge') {
    if (currentPoints.length < 2) { alert('용마루선은 점을 2개 찍어야 합니다.'); return; }
    var polyline = new kakao.maps.Polyline({
      map: map, path: currentPoints, strokeWeight: 4, strokeColor: '#00CC00'
    });
    ridges.push({ overlay: polyline, points: currentPoints.map(function(p){ return [p.getLat(), p.getLng()]; }) });
 
  } else if (mode === 'obstacle') {
    if (currentPoints.length < 2) { alert('장애물은 대각선 두 점을 찍어야 합니다.'); return; }
    var p1 = currentPoints[0], p2 = currentPoints[1];
    var rectPath = [                                    // 대각선 두 점으로 축 정렬 사각형 4개 꼭짓점 구성
      p1,
      new kakao.maps.LatLng(p1.getLat(), p2.getLng()),
      p2,
      new kakao.maps.LatLng(p2.getLat(), p1.getLng())
    ];
    var polygon = new kakao.maps.Polygon({
      map: map, path: rectPath, strokeWeight: 2, strokeColor: '#808080',
      fillColor: '#808080', fillOpacity: 0.4
    });
    obstacles.push({ overlay: polygon, points: rectPath.map(function(p){ return [p.getLat(), p.getLng()]; }) });
  }
 
  clearCurrent();
  updateStatus();
}
 
function undoPoint() {
  if (currentPoints.length > 0) {                       // 그리는 중인 점이 있으면 그 점만 취소
    currentPoints.pop();
    var mk = currentMarkers.pop();
    if (mk) mk.setMap(null);
    if (currentLine) { currentLine.setMap(null); currentLine = null; }
    if (currentPoints.length >= 2) {
      currentLine = new kakao.maps.Polyline({
        map: map, path: currentPoints, strokeWeight: 3, strokeColor: modeColor(), strokeOpacity: 0.9
      });
    }
  } else {                                               // 그리는 중인 점이 없으면 마지막으로 완성한 도형을 통째로 취소
    if (mode === 'roof' && roofs.length > 0) {
      roofs.pop().overlay.setMap(null);
    } else if (mode === 'ridge' && ridges.length > 0) {
      ridges.pop().overlay.setMap(null);
    } else if (mode === 'obstacle' && obstacles.length > 0) {
      obstacles.pop().overlay.setMap(null);
    }
  }
  updateStatus();
}
 
function resetAll() {
  clearCurrent();
  roofs.forEach(function(r){ r.overlay.setMap(null); });
  ridges.forEach(function(r){ r.overlay.setMap(null); });
  obstacles.forEach(function(r){ r.overlay.setMap(null); });
  roofs = []; ridges = []; obstacles = [];
  updateStatus();
}
 
function exportData() {
  var data = {
    roofs: roofs.map(function(r){ return r.points; }),
    ridges: ridges.map(function(r){ return r.points; }),
    obstacles: obstacles.map(function(r){ return r.points; })
  };
  var jsonStr = JSON.stringify(data);
  document.getElementById('output').value = jsonStr;
  try {
    navigator.clipboard.writeText(jsonStr);             // 가능하면 클립보드에 자동 복사도 시도 (브라우저 보안정책상 실패할 수 있음 - 그때는 직접 복사)
  } catch (e) { /* 자동 복사 실패는 무시 - 텍스트박스에서 수동으로 복사하면 됨 */ }
}
 
updateStatus();
</script>
</body>
</html>
"""
    html = (
        html_template
        .replace("__MAPHEIGHT__", str(max(height - 260, 300)))
        .replace("__LAT__", str(center_lat))
        .replace("__LON__", str(center_lon))
        .replace("__KAKAOKEY__", kakao_js_key)
    )
    components.html(html, height=height, scrolling=True)
 


# ------------------------------------------------------------
# 3. 용마루 방향 / 지붕 사면 방위각 / 형태 판정
# ------------------------------------------------------------
def get_ridge_azimuth(polygon: Polygon):                                            # 건물 폴리곤의 최소외접사각형을 구해서, 가장 긴 변의 방향을 용마루 방향으로 근사
    mbr = polygon.minimum_rotated_rectangle                                         # 폴리곤을 감싸는 최소 회전 사각형
    coords = list(mbr.exterior.coords)[:-1]                                         # 마지막 점은 첫 점과 중복이라 제외 (사각형이라 4개 좌표)
    edges = []
    for i in range(4):
        p1, p2 = np.array(coords[i]), np.array(coords[(i + 1) % 4])                 # 사각형의 4개 변을 순서대로 순회
        edges.append((np.linalg.norm(p2 - p1), p1, p2))                             # (변의 길이, 시작점, 끝점) 저장
    edges.sort(key=lambda e: e[0], reverse=True)                                    # 길이 기준 내림차순 정렬
    _, p1, p2 = edges[0]                                                            # 가장 긴 변 = 장축(용마루로 간주)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]                                           # 장축의 방향 벡터 (경도차, 위도차)
    return (np.degrees(np.arctan2(dx, dy)) + 360) % 360 % 180                       # 북 기준 방위각으로 변환 후 0~180도로 정규화 (180도 대칭이므로)

def get_roof_slope_azimuths(ridge_azimuth_north: float):                            # 용마루 방향에 따라 수직인 두 방향이 지붕의 양쪽 사면이 바라보는 방향이 됨
    s1_n = (ridge_azimuth_north + 90) % 360                                         # 사면 A: 용마루에서 시계방향으로 90도
    s2_n = (ridge_azimuth_north - 90) % 360                                         # 사면 B: 용마루에서 반시계방향으로 90도 (사면 A의 반대편)
    to_s = lambda az: (az - 180 + 180) % 360 - 180                                  # 북쪽 기준 각도를 남쪽 기준(-180~180)으로 변환하는 람다
    return to_s(s1_n), to_s(s2_n)                                                   # 사면A 남쪽기준 방위각, 사면B 남쪽기준 방위각

def find_matching_ridge_line(roof_polygon_wgs84, ridge_lines_latlon):
    """이 지붕 폴리곤을 실제로 가로지르는 용마루선을 자동으로 찾아서 반환 (없으면 None)"""
    for p1_latlon, p2_latlon in ridge_lines_latlon:
        line = LineString([(p1_latlon[1], p1_latlon[0]), (p2_latlon[1], p2_latlon[0])])  # (lon, lat) 순서
        if roof_polygon_wgs84.intersects(line):
            return p1_latlon, p2_latlon
    return None

def check_aspect_ratio(polygon):                                # 건물의 장변/단변 비율을 구해서, 이 값이 낮으면(정사각형에 가까우면) 용마루 판정을 신뢰하기 어렵다는 지표로 사용
    mbr = polygon.minimum_rotated_rectangle
    coords = list(mbr.exterior.coords)[:-1]
    lengths = [np.linalg.norm(np.array(coords[i]) - np.array(coords[(i + 1) % 4])) for i in range(4)]
    lengths.sort(reverse=True)
    return lengths[0] / lengths[2]                              # 마주보는 변끼리는 길이가 같으므로, 0번째(장변)/2번째(단변) = 종횡비

def latlon_to_pixel(lat, lon, center_lat, center_lon, zoom, img_w, img_h):                  # 위경도를 정적맵 이미지 위의 픽셀 좌표로 변환
    def project(lat, lon, zoom):
        siny = min(max(math.sin(math.radians(lat)), -0.9999), 0.9999)                       # 극지방 근처 발산 방지용으로 값 범위 제한
        x = 256 * (0.5 + lon / 360) * (2 ** zoom)                                           # 경도 -> 전체 지도 픽셀 x좌표
        y = 256 * (0.5 - math.log((1 + siny) / (1 - siny)) / (4 * math.pi)) * (2 ** zoom)   # 위도 -> 전체 지도 픽셀 y좌표 (메르카토르 투영)
        return x, y
    cx_w, cy_w = project(center_lat, center_lon, zoom)                                      # 이미지 중심(=조회 좌표)의 전체지도 픽셀 위치
    px_w, py_w = project(lat, lon, zoom)                                                    # 변환하려는 지점의 전체지도 픽셀 위치
    return img_w / 2 + (px_w - cx_w), img_h / 2 + (py_w - cy_w)                             # 중심 기준 상대좌표로 변환해서 실제 이미지 내 픽셀 위치 산출

def polygon_to_utm(p): return shapely_transform(lambda x, y: to_utm.transform(x, y), p)
def polygon_to_wgs84(p): return shapely_transform(lambda x, y: to_wgs.transform(x, y), p)

def latlon_pairs_to_polygon(latlon_pairs):
    """
    카카오맵 JS에서 내보낸 [[lat, lon], [lat, lon], ...] 형태의 좌표 목록을
    shapely Polygon으로 변환 (NEW).
    코드베이스 전체 컨벤션과 동일하게 (lon, lat) 순서로 저장.
    """
    return Polygon([(lon, lat) for lat, lon in latlon_pairs])


# ------------------------------------------------------------
# 4. 지붕 분할 및 모듈 격자 배치 로직
# ------------------------------------------------------------
def split_polygon_by_ridge(polygon_wgs84: Polygon, ridge_azimuth_north: float):         # 건물 폴리곤을 용마루 선을 기준으로 두 개의 지붕 사면 폴리곤으로 잘라냄
    poly_m = polygon_to_utm(polygon_wgs84)                                              # 미터 단위 좌표계로 변환 (거리 계산 정확도를 위해)
    centroid = poly_m.centroid                                                          # 폴리곤 중심점 (용마루선이 지나갈 기준점)
    diag = ((poly_m.bounds[2] - poly_m.bounds[0])**2 + (poly_m.bounds[3] - poly_m.bounds[1])**2)**0.5       # 폴리곤 대각선 길이
    rad = np.radians(ridge_azimuth_north)
    dx, dy = diag * np.sin(rad), diag * np.cos(rad)                                                         # 용마루 방향의 단위벡터 x 충분히 긴 길이
    ridge_line = LineString([(centroid.x - dx, centroid.y - dy), (centroid.x + dx, centroid.y + dy)])       # 중심을 지나며 폴리곤을 완전히 관통하는 직선 생성
    
    pieces = list(split(poly_m, ridge_line).geoms)                                                          # 이 직선으로 폴리곤을 자름
    if len(pieces) != 2:
        raise ValueError(f"용마루 분할 실패 (조각 수: {len(pieces)}개)")                                        # 비정형 건물이면 2개로 안 나뉠 수 있음 -> 에러로 처리

    slope1_north = (ridge_azimuth_north + 90) % 360                                                         # 사면 A가 바라보는 방향(북 기준)
    rad1 = np.radians(slope1_north)
    slope1_dir = np.array([np.sin(rad1), np.cos(rad1)])                                                     # 사면 A 방향의 단위벡터
    vec_a = np.array([pieces[0].centroid.x - centroid.x, pieces[0].centroid.y - centroid.y])                # 첫 번째 조각이 중심에서 어느 쪽에 있는지

    # 내적이 양수면(같은 방향이면) 첫 조각이 사면A, 아니면 반대로 배정
    p1, p2 = (pieces[0], pieces[1]) if np.dot(vec_a, slope1_dir) > 0 else (pieces[1], pieces[0])
    return polygon_to_wgs84(p1), polygon_to_wgs84(p2)                                   # 다시 위경도로 변환해서 반환 (이후 다른 함수들과 좌표계 통일)

# 헬퍼 함수 추가: 직접 지붕을 그릴 때 용마루도 직접 지정
def split_polygon_by_manual_line(polygon_wgs84, p1_latlon, p2_latlon):
    """
    사용자가 클릭 2번으로 찍은 두 점을 잇는 선을 용마루로 간주해서 폴리곤을 분할.
    자동 추정(MBR 장축)과 달리, 실제 그린 선의 위치와 각도를 그대로 반영함.
    """
    poly_m = polygon_to_utm(polygon_wgs84)

    lat1, lon1 = p1_latlon
    lat2, lon2 = p2_latlon
    p1 = to_utm.transform(lon1, lat1)
    p2 = to_utm.transform(lon2, lat2)

    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = (dx ** 2 + dy ** 2) ** 0.5
    if length == 0:
        raise ValueError("용마루선의 두 점이 같은 위치입니다. 다시 그어주세요.")
    ux, uy = dx / length, dy / length

    diag = ((poly_m.bounds[2] - poly_m.bounds[0]) ** 2 + (poly_m.bounds[3] - poly_m.bounds[1]) ** 2) ** 0.5
    ext = diag * 2
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    ridge_line = LineString([(mx - ux * ext, my - uy * ext), (mx + ux * ext, my + uy * ext)])

    pieces = list(split(poly_m, ridge_line).geoms)
    if len(pieces) != 2:
        raise ValueError(f"용마루선 오류: (조각 수: {len(pieces)}개). "
                          f"선이 지붕을 완전히 가로지르도록 다시 그어주세요.")

    ridge_az_full = (np.degrees(np.arctan2(ux, uy)) + 360) % 360                                                        # 0~360도 방향
    slope1_north = (ridge_az_full + 90) % 360
    rad1 = np.radians(slope1_north)
    slope1_dir = np.array([np.sin(rad1), np.cos(rad1)])
    centroid = poly_m.centroid
    vec_a = np.array([pieces[0].centroid.x - centroid.x, pieces[0].centroid.y - centroid.y])
    p1_piece, p2_piece = (pieces[0], pieces[1]) if np.dot(vec_a, slope1_dir) > 0 else (pieces[1], pieces[0])

    return polygon_to_wgs84(p1_piece), polygon_to_wgs84(p2_piece), ridge_az_full % 180

def get_polygon_edge_angle(poly_m):
    """
    폴리곤의 최소 외접 사각형(MBR)의 가장 긴 변이 기울어진 각도를 계산 (도 단위)
    """
    mbr = poly_m.minimum_rotated_rectangle
    coords = list(mbr.exterior.coords)
    
    # 변의 길이와 각도 찾기
    max_len = 0
    best_angle = 0
    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i+1]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length > max_len:
            max_len = length
            # 수평선 대비 기울어진 각도 (degree)
            best_angle = math.degrees(math.atan2(dy, dx))
            
    return best_angle

# 폴리곤 안에 지정 방위각 방향으로 모듈을 격자로 채워 넣는 핵심 함수******************************
def generate_module_layout(polygon_wgs84, alignment_azimuth, module_w, module_h, margin, watt):
    """
    지붕의 실제 기울기 각도(MBR)를 측정하여 완벽히 수평으로 보정한 후 
    격자 배치 및 역회전을 수행합니다.
    """
    if polygon_wgs84 is None or polygon_wgs84.is_empty or polygon_wgs84.area == 0:
        return [], 0, 0.0

    # 1. WGS84 -> UTM 미터 단위 변환
    poly_m = polygon_to_utm(polygon_wgs84)
    
    # 여백 차감
    buffered_poly = poly_m.buffer(-margin)
    if buffered_poly.is_empty:
        return [], 0, 0.0

    # 2. 지붕 외곽선 자체의 기울기 각도 자동 추출!
    roof_angle = get_polygon_edge_angle(buffered_poly)
    
    cx, cy = buffered_poly.centroid.x, buffered_poly.centroid.y
    origin_pt = (cx, cy)

    # 3. 지붕을 완전히 평평한 상태(0도)로 회전
    rotated_poly = affinity.rotate(buffered_poly, -roof_angle, origin=origin_pt)
    
    # 4. 바운딩 박스 기준 수평 격자 배치
    minx, miny, maxx, maxy = rotated_poly.bounds
    modules_m = []
    
    step_x = module_w + 0.02
    step_y = module_h + 0.02

    y = miny
    while y + module_h <= maxy:
        x = minx
        while x + module_w <= maxx:
            mod_box = box(x, y, x + module_w, y + module_h)
            
            # 수평 지붕 안에 들어오는지 확인
            if rotated_poly.contains(mod_box):
                # 5. 채워진 모듈을 지붕 본래 각도로 되돌리기(역회전)
                original_mod_box = affinity.rotate(mod_box, roof_angle, origin=origin_pt)
                modules_m.append(original_mod_box)
                
            x += step_x
        y += step_y

    # 6. 위경도 좌표 재변환
    modules_wgs84 = [polygon_to_wgs84(m) for m in modules_m]
    
    count = len(modules_wgs84)
    total_kw = round((count * watt) / 1000.0, 2)

    return modules_wgs84, count, total_kw


# ------------------------------------------------------------
# 5. 시각화 (결과 렌더링)
# ------------------------------------------------------------
@st.cache_data(ttl=3600)
def get_satellite_image(lat, lon):
    url = "https://api.vworld.kr/req/image"
    params = {
        "service": "image", "request": "getmap", "key": VWORLD_API_KEY,
        "domain": DOMAIN, "center": f"{lon},{lat}", "zoom": "18",                   # zoom은 7~18 범위만 허용됨 (18=최대 확대)
        "size": "500,500", "format": "png", "basemap": "PHOTO",                     # basemap=PHOTO -> 항공/위성사진
    }
    res = requests.get(url, params=params)
    if "image" in res.headers.get("Content-Type", ""):                              # 응답이 진짜 이미지인지 확인 (에러 시 JSON이 오므로 이 체크가 중요)
        return Image.open(io.BytesIO(res.content)).convert("RGB")
    return None

def draw_ridge_overlay(base_img, polygons, manual_ridge_lines, ridge_azimuths, center_lat, center_lon):           # N개 지붕의 용마루 방향선들을 위성사진 위에 노란색으로 그리기
    img = base_img.copy()                                                                                         # 원본 훼손 방지를 위해 복사본에 그림
    draw = ImageDraw.Draw(img)
    w, h = img.size     

    # 1. 수동으로 직접 그린 용마루선들이 있는 경우 -> 실제 클릭 좌표대로 선 그리기
    if manual_ridge_lines:
        for line in manual_ridge_lines:
            p1_ll, p2_ll = line
            # 위경도 좌표를 이미지 픽셀 좌표로 변환
            px1 = latlon_to_pixel(p1_ll[0], p1_ll[1], center_lat, center_lon, 18, w, h)
            px2 = latlon_to_pixel(p2_ll[0], p2_ll[1], center_lat, center_lon, 18, w, h)
            draw.line([px1, px2], fill="yellow", width=4)

    # 2. 수동 용마루선이 없는 지붕(자동 또는 단순 방위각) -> 각 지붕의 무게중심 기준 방위각선 그리기
    else:
        for poly, ridge_az in zip(polygons, ridge_azimuths):
            # 각 지붕 폴리곤의 중심점 구하기
            c_lon, c_lat = poly.centroid.x, poly.centroid.y
            cx, cy = latlon_to_pixel(c_lat, c_lon, center_lat, center_lon, 18, w, h)

            rad = math.radians(ridge_az)
            dx, dy = 80 * math.sin(rad), -80 * math.cos(rad)
            draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill="yellow", width=3)

    return img

def draw_polygon_overlay(base_img, polygons, center_lat, center_lon):               # N개 지붕의 외곽 테두리(빨강) 및 MBR(노랑) 모두 그리기
    img = base_img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    for poly in polygons:
        # 지붕 외곽선 (빨간선)
        px_coords = [latlon_to_pixel(lat, lon, center_lat, center_lon, 18, w, h) for lon, lat in poly.exterior.coords]
        draw.line(px_coords, fill="red", width=4)
        
        # 지붕 최소외접사각형 (노란선)
        mbr_coords = [latlon_to_pixel(lat, lon, center_lat, center_lon, 18, w, h) for lon, lat in poly.minimum_rotated_rectangle.exterior.coords]
        draw.line(mbr_coords, fill="yellow", width=2)
        
    return img

def draw_modules_overlay(base_img, modules_wgs84, center_lat, center_lon):          # 배치된 모듈 하나하나를 위성사진 위에 빨간 사각형으로 그림 (모듈이 작으면 다닥다닥 붙어 뭉쳐 보일 수 있음 - 시각적 한계)
    img = base_img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for m in modules_wgs84:
        px = [latlon_to_pixel(lat, lon, center_lat, center_lon, 18, w, h) for lon, lat in m.exterior.coords]
        draw.polygon(px, outline="red", width=2)
    return img


# ============================================================
# STREAMLIT UI
# ============================================================
st.set_page_config(page_title="PV 모듈 자동배치", layout="wide")                # 브라우저 탭 제목, 화면 넓게 사용

# ---- 사이드바 입력 위젯들 ----
st.sidebar.image("hanbit_logo.svg")                                           # 로고 이미지 (실행 경로에 파일이 없으면 에러날 수 있음 - 상대경로 주의)
st.sidebar.header("모듈 배치 설정")
module_w = st.sidebar.number_input("모듈 가로(m)", value=1.134, step=0.1)       # 모듈 가로 길이 입력 (기본 1.0m)
module_h = st.sidebar.number_input("모듈 세로(m)", value=2.465, step=0.1)       # 모듈 세로 길이 입력 (기본 2.0m)
margin = st.sidebar.number_input("지붕 이격거리(m)", value=0.5, step=0.1)       # 지붕 가장자리에서 얼마나 띄울지 (유지보수/소방 통로용)
watt = st.sidebar.number_input("모듈 1장당 용량(W)", value=640, step=10)        # 모듈 1장의 정격 출력
tilt_input = st.sidebar.number_input("지붕 경사각(tilt, °)", value=15.0, step=1.0, 
                                     help="박공지붕은 실측/도면상 경사각, 평지붕은 무시되고 자동 최적화됩니다.")
# ↑ 박공지붕일 때 발전량 계산에 쓰이는 경사각. 평지붕은 아래 로직에서 opt_tilt로 별도 계산되므로 이 값은 무시됨

# ---- 메인 화면 ----
st.title("태양광 모듈 자동 배치")

# 주소 입력창
address = st.text_input("건물 주소:", placeholder="주소를 입력하세요.")             # 사용자가 주소를 입력하는 텍스트박스

st.subheader("지붕 타입 및 용마루 설정")
roof_option = st.radio(                                                         # 지붕 형태를 사용자가 직접 고르는 라디오버튼 (CV 자동인식 대신 택한 방식)
    "지붕 구조를 선택하세요:",
    options=[
        "일반 옥상형 / 평지붕 (전체 풀(Full) 배치)",
        "박공지붕 (용마루 2사면 분할 배치)",
        "자동 판정 (가로/세로 비율 기준)"
    ],
    index=0                                                                     # 기본 선택값 = 첫 번째(평지붕)
)

st.divider()

# ------------------------------------------------------------
# 수동 지붕 그리기 (카카오맵 JS 임베드 + 좌표 복사·붙여넣기 방식)
# ------------------------------------------------------------
# 예전에는 VWorld 위성사진(zoom 최대 18) 위에 클릭으로 점을 찍는 방식(streamlit_image_coordinates)이었는데,
# VWorld StaticMap이 줌 18 이상을 지원하지 않아 정밀하게 그리기 어려웠음
# 그래서 그리는 화면만 카카오맵(줌/이동 자유로움)으로 바꾸고, 완성된 좌표를 복사해서
# Streamlit 입력창에 붙여넣는 방식으로 변경, 분석 로직(용마루 분할, 모듈 배치 등)은 그대로 재사용
st.subheader("지붕 그리기 (선택사항)")
st.caption("VWorld 자동 인식이 옆 건물과 병합되는 등 잘못됐을 때, 또는 배기구·실외기처럼 "
           "모듈을 깔 수 없는 장애물을 제외하고 싶을 때 사용하세요. "
           "이미지를 클릭해서 점을 하나씩 찍어주세요. 지붕은 여러 개 그릴 수 있습니다.")

manual_mode = st.checkbox("자동 인식 대신 직접 그리기 모드 사용")

if manual_mode:
    # 세션 상태 기본값 - 이 세 리스트가 최종적으로 분석 로직(아래 분석 및 모듈 배치 실행 버튼)이 읽어가는 데이터임
    st.session_state.setdefault("manual_roofs", [])            # shapely Polygon 리스트 (지붕 여러 개)
    st.session_state.setdefault("manual_ridge_lines", [])      # [(p1_latlon, p2_latlon), ...] 용마루선 리스트
    st.session_state.setdefault("manual_obstacles", [])        # shapely Polygon 리스트 (장애물)

    if st.button("주소 위치 확인"):
        g_lat, g_lon, g_addr = get_location_info(address)
        if g_lat is None:
            st.error("주소를 찾을 수 없습니다. 주소를 다시 확인해주세요.")
        else:
            st.session_state["manual_geo_lat"] = g_lat
            st.session_state["manual_geo_lon"] = g_lon
            st.session_state["manual_geo_addr"] = g_addr
            
    if st.session_state.get("manual_geo_lat") is not None:
        st.success(f"위치 확인됨: {st.session_state['manual_geo_addr']}")

        render_kakao_draw_map(                                        # 카카오맵 그리기 도구 렌더링
            center_lat=st.session_state["manual_geo_lat"],
            center_lon=st.session_state["manual_geo_lon"],
            kakao_js_key=KAKAO_JS_KEY,
            height=650,
        )
 
        pasted_json = st.text_area(
            "여기에 복사한 좌표 JSON을 붙여넣으세요",
            height=100,
            key="pasted_coords",
            placeholder='예: {"roofs": [[[37.5, 127.0], ...]], "ridges": [...], "obstacles": [...]}',
        )

        if st.button("붙여넣은 좌표 반영하기"):
            try:
                data = json.loads(pasted_json)                         # 카카오맵에서 복사해온 JSON 문자열 파싱

                new_roofs = [latlon_pairs_to_polygon(r) for r in data.get("roofs", [])]
                new_ridges = [(tuple(p1), tuple(p2)) for p1, p2 in data.get("ridges", [])]   # (lat,lon) 튜플 2개짜리 리스트
                new_obstacles = [latlon_pairs_to_polygon(o) for o in data.get("obstacles", [])]

                # 기존에 반영된 것들에 추가 (덮어쓰기 아님 - 여러 번 나눠서 그리고 붙여넣어도 누적됨)
                st.session_state["manual_roofs"].extend(new_roofs)
                st.session_state["manual_ridge_lines"].extend(new_ridges)
                st.session_state["manual_obstacles"].extend(new_obstacles)

                st.success(f"반영 완료 — 지붕 {len(new_roofs)}개, 용마루선 {len(new_ridges)}개, "
                            f"장애물 {len(new_obstacles)}개가 추가됐습니다.")
                st.rerun()
            except Exception as e:
                st.error(f"좌표 파싱 실패: {e} — 텍스트박스 내용을 통째로(중괄호 포함) 복사했는지 확인해주세요.")
    
        # ---- 지금까지 반영된 상태 표시 + 카테고리별 개별 삭제 버튼 ----
        status_cols = st.columns(3)

        n_roofs = len(st.session_state["manual_roofs"])
        with status_cols[0]:
            if n_roofs:
                st.info(f"지붕 {n_roofs}개 반영됨")
            else:
                st.warning("지붕 외곽선 아직 없음")
            if st.button("지붕만 지우기", disabled=(n_roofs == 0)):
                st.session_state["manual_roofs"] = []
                st.rerun()

        n_ridges = len(st.session_state["manual_ridge_lines"])
        with status_cols[1]:
            if n_ridges:
                st.info(f"용마루선 {n_ridges}개 반영됨")
            else:
                st.caption("용마루선 없음")
            if st.button("용마루선만 지우기", disabled=(n_ridges == 0)):
                st.session_state["manual_ridge_lines"] = []
                st.rerun()

        n_obstacles = len(st.session_state["manual_obstacles"])
        with status_cols[2]:
            if n_obstacles:
                st.info(f"장애물 {n_obstacles}개 반영됨")
            else:
                st.caption("장애물 없음")
            if st.button("장애물만 지우기", disabled=(n_obstacles == 0)):
                st.session_state["manual_obstacles"] = []
                st.rerun()

        st.divider()
        if st.button("전체 초기화 (지붕+용마루선+장애물 다)"):
            st.session_state["manual_roofs"] = []
            st.session_state["manual_ridge_lines"] = []
            st.session_state["manual_obstacles"] = []
            st.rerun()
 
st.divider()

# ---- 버튼을 누르면 아래 블록 전체가 실행됨 ----
if st.button("분석 및 모듈 배치 실행"):
    with st.spinner("주소 및 건물 데이터 분석 중..."):
        try:
            manual_roofs = st.session_state.get("manual_roofs", [])

            # 1. 수동 vs 자동 조건 분기
            if manual_mode and manual_roofs:
                # [수동 모드] 직접 그린 지붕(N개) 데이터 사용
                lat = st.session_state["manual_geo_lat"]
                lon = st.session_state["manual_geo_lon"]
                addr_name = st.session_state["manual_geo_addr"]

                # 장애물 통합
                obstacles = st.session_state.get("manual_obstacles", [])
                union_obs = unary_union(obstacles) if obstacles else None

                # 장애물 제외 처리 후 리스트화
                roof_polygons = []
                for r_poly in manual_roofs:
                    if union_obs and r_poly.intersects(union_obs):
                        diff_poly = r_poly.difference(union_obs)
                        if isinstance(diff_poly, MultiPolygon):
                            roof_polygons.extend(list(diff_poly.geoms))
                        elif not diff_poly.is_empty:
                            roof_polygons.append(diff_poly)
                    else:
                        roof_polygons.append(r_poly)

                manual_ridge_lines = st.session_state.get("manual_ridge_lines", [])

            else:
                # [자동 모드] VWorld API 데이터 (1개) 사용
                lat, lon, addr_name = get_location_info(address)
                polygon, props = get_building_polygon(lat, lon)
                roof_polygons = [polygon]                                 # VWorld 지붕 1개를 리스트에 보관
                manual_ridge_lines = []

            # 2. 지붕 형태 판정 (박공 vs 평지붕)
            if "박공지붕" in roof_option:
                is_gable = True
            elif "일반 옥상형" in roof_option:
                is_gable = False
            else: # 자동 판정
                avg_ratio = np.mean([check_aspect_ratio(p) for p in roof_polygons])
                is_gable = True if avg_ratio >= 1.2 else False

            # 평지붕일 때 최적 각도 산출
            if not is_gable:
                opt_tilt, opt_azimuth_south, yield_per_kw = find_optimal_flat_orientation_fast(lat, lon)
                opt_azimuth_north = (opt_azimuth_south + 180) % 360

            # 3. N개 지붕 순회하며 모듈 배치 수행
            all_modules = []
            total_c = 0
            total_kw = 0.0
            total_yield_kwh = 0.0
            c1_sum, kw1_sum, c2_sum, kw2_sum = 0, 0.0, 0, 0.0
            s1_s_last, s2_s_last = 0, 0 
            all_ridge_azs = []

            for poly in roof_polygons:
                # 용마루선 교차 매칭 확인
                matched_ridge = find_matching_ridge_line(poly, manual_ridge_lines)

                if is_gable:
                    if matched_ridge:
                        p1_ll, p2_ll = matched_ridge
                        p1, p2, ridge_az = split_polygon_by_manual_line(poly, p1_ll, p2_ll)
                    else:
                        ridge_az = get_ridge_azimuth(poly)
                        p1, p2 = split_polygon_by_ridge(poly, ridge_az)

                    s1_s, s2_s = get_roof_slope_azimuths(ridge_az)
                    s1_n, s2_n = (s1_s + 180) % 360, (s2_s + 180) % 360

                    m1, c1, kw1 = generate_module_layout(p1, s1_n, module_w, module_h, margin, watt)
                    m2, c2, kw2 = generate_module_layout(p2, s2_n, module_w, module_h, margin, watt)

                    yield1 = estimate_annual_yield_kwh_per_kw(lat, lon, tilt_input, s1_s) * kw1
                    yield2 = estimate_annual_yield_kwh_per_kw(lat, lon, tilt_input, s2_s) * kw2

                    all_modules.extend(m1 + m2)
                    total_c += (c1 + c2)
                    total_kw += (kw1 + kw2)
                    total_yield_kwh += (yield1 + yield2)

                    c1_sum += c1; kw1_sum += kw1
                    c2_sum += c2; kw2_sum += kw2
                    s1_s_last, s2_s_last = s1_s, s2_s
                    main_ridge_az = ridge_az
                else:
                    m, c, kw = generate_module_layout(poly, opt_azimuth_north, module_w, module_h, margin, watt)
                    all_modules.extend(m)
                    total_c += c
                    total_kw += kw
                    total_yield_kwh += (yield_per_kw * kw)
                    main_ridge_az = get_ridge_azimuth(poly)

            # 3.5. 지붕 폴리곤 유효성 최종 검증 (추가된 안전장치)
            if not roof_polygons:
                st.warning("⚠️ 유효한 지붕 영역이 없습니다. 장애물이 지붕 전체를 가리고 있거나 지붕 영역을 다시 그려주세요.")
                st.stop()

            # 4. 결과 집계 및 세션 저장
            ratio = check_aspect_ratio(roof_polygons[0])
            detected_type = f"박공지붕 ({len(roof_polygons)}개 구획)" if is_gable else f"일반 옥상형 ({len(roof_polygons)}개 구획)"

            results = {
                "addr_name": addr_name,
                "lat": lat, "lon": lon,
                "polygon": roof_polygons[0],
                "all_polygons": roof_polygons,                  # 전체 수동 지붕 리스트
                "manual_ridge_lines": manual_ridge_lines,
                "all_ridge_azs": all_ridge_azs,                 # 전체 용마루 각도 리스트
                "ridge_az": main_ridge_az,
                "ratio": ratio,
                "is_gable": is_gable,
                "detected_type": detected_type,
                "all_modules": all_modules,
                "total_c": total_c, "total_kw": total_kw,
                "total_yield_kwh": total_yield_kwh,
                "s1_s": s1_s_last, "s2_s": s2_s_last,
            }

            if is_gable:
                results.update({"c1": c1_sum, "kw1": kw1_sum, "c2": c2_sum, "kw2": kw2_sum})
            else:
                results.update({"opt_tilt": opt_tilt, "opt_azimuth_south": opt_azimuth_south})

            st.session_state["results"] = results
            st.success(f"총 {len(roof_polygons)}개 지붕에 대해 배치가 완료되었습니다!")

        except Exception as e:
            st.error(f"⚠️ 분석 오류: {e}")
            
# ---- 결과 화면은 버튼 클릭 여부와 무관하게, 세션에 저장된 값이 있으면 항상 그림 ----
if "results" in st.session_state:
    r = st.session_state["results"]
    lat, lon = r["lat"], r["lon"]
    
    st.metric("예상 연간 발전량", f"{total_yield_kwh:,.0f} kWh/년")
    st.success(f"선택된 주소: **{r['addr_name']}**")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("적용된 지붕 형태", detected_type)
    col2.metric("총 모듈 배치 수량", f"{total_c} 장")
    col3.metric("예상 총 설비용량", f"{total_kw:.2f} kW")
    col4.metric("건물 가로/세로 비율", f"{ratio:.2f}")

    st.divider()
    st.subheader("지붕 및 사면별 분석 결과")
    if is_gable:
        st.write(f"- **사면 A:** {r['c1']}장 ({r['kw1']:.2f} kW)")
        st.write(f"- **사면 B:** {r['c2']}장 ({r['kw2']:.2f} kW)")
    else:
        st.write(f"- **전체 지붕 일괄 배치:** {total_c}장 ({total_kw:.2f} kW)")

    st.divider()
    st.subheader("배치 결과")
    base_img = get_satellite_image(lat, lon)
    if base_img:
        img_poly = draw_polygon_overlay(base_img, r["all_polygons"], lat, lon)
        img_ridge = draw_ridge_overlay(
            base_img, 
            r["all_polygons"], 
            r.get("manual_ridge_lines", []), 
            r["all_ridge_azs"], 
            lat, lon
        )
        img_modules = draw_modules_overlay(base_img, all_modules, lat, lon)

        tab1, tab2, tab3, tab4 = st.tabs(["모듈 풀배치 결과", "건물 외곽 테두리", "지붕 장축 방향", "원본 위성사진"])
        with tab1:
            st.image(img_modules, caption=f"최종 배치 결과 ({total_c}장)", use_container_width=True)
        with tab2:
            st.image(img_poly, caption="건물 외곽선(빨간선) (총 {len(r['all_polygons'])}개 구획)", use_container_width=True)
        with tab3:
            st.image(img_ridge, caption=f"지붕별 용마루/장축 방향선", use_container_width=True)
        with tab4:
            st.image(base_img, caption="VWorld 18레벨 원본 위성사진", use_container_width=True)


    # ---- 이제 이 버튼은 바깥쪽 if의 영향을 받지 않음 (session_state["analysis_done"] 기준이라 안정적) ----
    st.divider()
    if st.button("PV 상세 검색 (고급 분석)"):
        st.session_state["pv_lat"] = r["lat"]
        st.session_state["pv_lon"] = r["lon"]
        st.session_state["address"] = r["addr_name"]
        st.session_state["pv_ridge_az"] = r["ridge_az"]
        st.session_state["pv_s1_s"] = r["s1_s"]
        st.session_state["pv_s2_s"] = r["s2_s"]
        st.switch_page("pages/1_PV_detail.py")