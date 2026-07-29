import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

import pvlib
from pvlib.location import Location
from pvlib.pvsystem import PVSystem
from pvlib.modelchain import ModelChain
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS

st.set_page_config(page_title="PV 상세 검색", layout="wide")
st.title("PV 상세 검색 (pvlib 고급 분석)")

# ---- 메인 페이지에서 넘어온 좌표 확인 ----
if "pv_lat" not in st.session_state:
    st.warning("메인 화면에서 먼저 건물 주소를 분석하고 '상세 검색'을 눌러주세요.")
    st.stop()

lat, lon = st.session_state["pv_lat"], st.session_state["pv_lon"]
st.caption(f"분석 좌표: {lat:.6f}, {lon:.6f}")


# ---- 1. PVGIS 실제 기상데이터(TMY) 가져오기 (청천공 가정 대신 진짜 관측 기반) ----
@st.cache_data(ttl=86400)
def get_tmy_weather(lat, lon):
    """PVGIS에서 표준기상년(TMY) 데이터를 받아옴 - 실제 구름/계절 패턴 반영"""
    data, meta = pvlib.iotools.get_pvgis_tmy(lat, lon, map_variables=True)
    return data  # DatetimeIndex, columns: ghi, dni, dhi, temp_air, wind_speed 등


with st.spinner("PVGIS 실제 기상데이터 불러오는 중... (최초 1회, 이후 캐시됨)"):
    try:
        weather = get_tmy_weather(lat, lon)
    except Exception as e:
        st.error(f"PVGIS 데이터 조회 실패: {e}")
        st.stop()

site = Location(lat, lon, tz="Asia/Seoul", altitude=0)


# ---- 2. 사이드바: 시스템 스펙 입력 ----
st.sidebar.header("시스템 스펙")
system_kw = st.sidebar.number_input("설비용량 (kWp)", value=10.0, step=1.0)
module_type = st.sidebar.selectbox("모듈 배면 유형", ["open_rack_glass_glass", "close_mount_glass_glass", "open_rack_glass_polymer"])
gamma_pdc = st.sidebar.slider("온도계수 (%/°C)", -0.5, -0.2, -0.4, step=0.01) / 100  # 결정질 실리콘 통상 -0.3~-0.45%/°C

st.sidebar.header("손실 항목 (%)")
soiling = st.sidebar.slider("오염(soiling)", 0.0, 10.0, 2.0)
shading = st.sidebar.slider("음영(shading)", 0.0, 10.0, 1.0)
mismatch = st.sidebar.slider("모듈 불일치", 0.0, 5.0, 2.0)
wiring = st.sidebar.slider("배선손실", 0.0, 5.0, 2.0)
inverter_eff = st.sidebar.slider("인버터 효율", 90.0, 99.0, 96.0)
availability = st.sidebar.slider("가동률(정비/고장 등)", 90.0, 100.0, 98.0)

total_loss_pct = 100 * (1 - (1-soiling/100)*(1-shading/100)*(1-mismatch/100)*(1-wiring/100)*(1-(100-availability)/100))


def run_pv_system(tilt, azimuth_south, weather, site, system_kw, gamma_pdc, module_type, total_loss_pct):
    """특정 tilt/azimuth 조합에 대해 ModelChain으로 전체 시뮬레이션 실행"""
    azimuth_north = (azimuth_south + 180) % 360

    system = PVSystem(
        surface_tilt=tilt,
        surface_azimuth=azimuth_north,
        module_parameters={"pdc0": system_kw * 1000, "gamma_pdc": gamma_pdc},
        inverter_parameters={"pdc0": system_kw * 1000 / (inverter_eff/100)},
        temperature_model_parameters=TEMPERATURE_MODEL_PARAMETERS["sapm"][module_type],
        losses_parameters={"soiling": soiling, "shading": shading, "mismatch": mismatch,
                            "wiring": wiring, "availability": 100-availability},
    )

    mc = ModelChain(
        system, site,
        aoi_model="physical",       # 입사각 손실 반영 (기존엔 아예 없었음)
        spectral_model="no_loss",
        losses_model="pvwatts",     # 위에서 정의한 손실 항목들을 실제로 적용
    )
    mc.run_model(weather)
    return mc


# ---- 3. tilt x azimuth 히트맵 (상세 격자 탐색) ----
st.subheader("📊 경사각 × 방위각 연간 발전량 히트맵")

col_a, col_b = st.columns(2)
tilt_min, tilt_max = col_a.select_slider(
    "경사각 범위(°)", options=list(range(0, 65, 5)), value=(0, 40)
)
tilt_step = 5       # 고정값으로 별도 지정
az_min, az_max = col_b.select_slider("방위각 범위(남=0, °)", options=list(range(-90, 100, 10)), value=(-90, 90))

run_heatmap = st.button("히트맵 계산 실행 (다소 시간 소요)")

if run_heatmap:
    tilts = list(range(tilt_min, tilt_max + 1, 5))
    azimuths = list(range(az_min, az_max + 1, 10))

    results = np.zeros((len(tilts), len(azimuths)))
    progress = st.progress(0, text="계산 중...")
    total_iter = len(tilts) * len(azimuths)
    i = 0

    for ti, tilt in enumerate(tilts):
        for ai, az in enumerate(azimuths):
            mc = run_pv_system(tilt, az, weather, site, system_kw, gamma_pdc, module_type, total_loss_pct)
            annual_kwh = mc.results.ac.sum() / 1000  # W -> kWh (시간당 데이터이므로 sum이 곧 Wh 합)
            results[ti, ai] = annual_kwh
            i += 1
            progress.progress(i / total_iter, text=f"계산 중... ({i}/{total_iter})")

    progress.empty()

    fig = go.Figure(data=go.Heatmap(
        z=results, x=azimuths, y=tilts,
        colorscale="YlOrRd",
        colorbar=dict(title="연간 발전량(kWh)"),
    ))
    fig.update_layout(xaxis_title="방위각(남=0°)", yaxis_title="경사각(°)", height=500)
    st.plotly_chart(fig, use_container_width=True)

    best_idx = np.unravel_index(np.argmax(results), results.shape)
    best_tilt, best_az = tilts[best_idx[0]], azimuths[best_idx[1]]
    st.success(f"✅ 최적 조합: 경사각 {best_tilt}°, 방위각(남 기준) {best_az}° → 연간 {results[best_idx]:,.0f} kWh")

    st.session_state["heatmap_best"] = (best_tilt, best_az)


# ---- 4. 특정 조합 상세 분석 (월별 발전량, 손실 breakdown) ----
st.divider()
st.subheader("📈 특정 조합 상세 분석")

default_tilt, default_az = st.session_state.get("heatmap_best", (30, 0))
sel_tilt = st.slider("분석할 경사각(°)", 0, 60, default_tilt)
sel_az = st.slider("분석할 방위각(남=0, °)", -90, 90, default_az)

if st.button("상세 분석 실행"):
    mc = run_pv_system(sel_tilt, sel_az, weather, site, system_kw, gamma_pdc, module_type, total_loss_pct)

    ac = mc.results.ac / 1000  # kW
    annual_kwh = ac.sum()
    monthly = ac.resample("M").sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("연간 발전량", f"{annual_kwh:,.0f} kWh")
    col2.metric("kWp당 발전량 (specific yield)", f"{annual_kwh/system_kw:,.0f} kWh/kWp")
    col3.metric("적용 총 손실률", f"{total_loss_pct:.1f}%")

    # 월별 발전량 바 차트
    fig_month = px.bar(
        x=monthly.index.strftime("%-m월"), y=monthly.values,
        labels={"x": "월", "y": "발전량 (kWh)"},
        title="월별 예상 발전량",
    )
    st.plotly_chart(fig_month, use_container_width=True)

    # 셀 온도 vs 대기온도 비교 (온도손실 체감용)
    if hasattr(mc.results, "cell_temperature"):
        temp_df = pd.DataFrame({
            "대기온도": weather["temp_air"],
            "모듈 셀온도": mc.results.cell_temperature,
        }).resample("D").mean()
        fig_temp = px.line(temp_df, title="일별 평균 대기온도 vs 모듈 셀온도")
        st.plotly_chart(fig_temp, use_container_width=True)

    # 손실 항목별 breakdown
    st.subheader("손실 항목 breakdown")
    loss_data = {
        "오염(soiling)": soiling, "음영(shading)": shading,
        "모듈 불일치": mismatch, "배선손실": wiring,
        "미가동(availability)": 100 - availability,
        "인버터 손실": 100 - inverter_eff,
    }
    fig_loss = px.bar(x=list(loss_data.keys()), y=list(loss_data.values()),
                       labels={"x": "항목", "y": "손실률(%)"}, title="손실 항목별 비중")
    st.plotly_chart(fig_loss, use_container_width=True)