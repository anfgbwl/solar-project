import datetime
import pandas as pd
from pvlib import solarposition

# 1. 위치 설정(서울기준 위도, 경도)
latitude = 37.5665
longitude = 126.9780

# 2. 날짜 설정(오늘 날짜)
today = datetime.date.today()

# 3. 오늘 하루동안 1시간 간격으로 시간대 생성(한국시간: UTC+9)
times = pd.date_range(
    start=f"{today} 05:00:00",
    end=f"{today} 21:00:00",
    freq="1h",
    tz="Asia/Seoul",
)

# 4. pvlib를 이용한 태양위치 계산(고도: apparent_zenith/elevation, 방위각: azimuth)
solpos = solarposition.get_solarposition(times, latitude, longitude)

# 5. 결과 출력(고도가 0도 이상인 태양 뜬 시간만 확인)
solar_daytime = solpos[solpos["elevation"] > 0]
print("--- 오늘 시간대별 태양 고도 및 방위각 ---")
print(solar_daytime[["elevation", "azimuth"]])