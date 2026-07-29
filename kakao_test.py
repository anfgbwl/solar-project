import requests

# 1. 카카오 REST API 키 입력 (본인의 키로 교체하세요)
KAKAO_REST_API_KEY = "3b0545d36adb734d199a3d683e9afabc"

def get_location_info(address):
    url = "https://dapi.kakao.com/v2/local/search/address.json"
    headers = {
        "Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"
    }
    params = {
        "query": address
    }

    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            documents = data.get("documents", [])

            if not documents:
                print("❌ 주소 검색 결과가 없습니다. 정확한 도로명/지번 주소를 입력해 주세요.")
                return None

            # 첫 번째 검색 결과 가져오기
            result = documents[0]
            address_name = result.get("address_name")
            lon = float(result.get("x"))  # 경도 (Longitude)
            lat = float(result.get("y"))  # 위도 (Latitude)

            print(f"✅ 주소 검색 성공!")
            print(f"📍 검색 주소: {address_name}")
            print(f"👉 위도(Lat): {lat}")
            print(f"👉 경도(Lon): {lon}\n")

            return {"lat": lat, "lon": lon, "address": address_name}
        
        elif response.status_code == 401:
            print("❌ API 키 인증 실패! REST API 키가 올바르게 입력되었는지 확인하세요.")
        else:
            print(f"⚠️ 에러 발생 (상태 코드: {response.status_code})")

    except Exception as e:
        print(f"❌ 네트워크 연결 오류: {e}")

    return None

# --- 테스트 실행 ---
if __name__ == "__main__":
    # 테스트하고 싶으신 건물 주소를 적어보세요!
    test_address = "부산 중구 샘길 14"
    get_location_info(test_address)