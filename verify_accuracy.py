from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import numpy as np
from main import compute_gmst, eci_to_ecef, ecef_to_geodetic, eci_to_geodetic


def test_coordinate_conversion():
    print("=== 测试坐标转换精度 ===")
    
    test_cases = [
        {"name": "近地轨道(LEO)", "x": 7000.0, "y": 0.0, "z": 0.0},
        {"name": "地球同步轨道(GEO)", "x": 42164.0, "y": 0.0, "z": 0.0},
        {"name": "极轨道", "x": 0.0, "y": 0.0, "z": 7000.0},
        {"name": "倾斜轨道", "x": 5000.0, "y": 5000.0, "z": 1000.0},
    ]
    
    jd = 2460415.5
    fr = 0.0
    
    for case in test_cases:
        r = np.array([case["x"], case["y"], case["z"]])
        gmst = compute_gmst(jd, fr)
        r_ecef = eci_to_ecef(r, gmst)
        lon, lat, alt = ecef_to_geodetic(r_ecef)
        
        r_mag = np.linalg.norm(r)
        expected_alt = r_mag - 6371.0
        
        print(f"\n{case['name']}:")
        print(f"  ECI: [{r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}] km")
        print(f"  ECEF: [{r_ecef[0]:.2f}, {r_ecef[1]:.2f}, {r_ecef[2]:.2f}] km")
        print(f"  大地坐标: 经度={lon:.4f}°, 纬度={lat:.4f}°, 高度={alt:.2f} km")
        print(f"  预期高度: {expected_alt:.2f} km")
        print(f"  高度误差: {abs(alt - expected_alt):.4f} km")


def test_orbit_accuracy():
    print("\n\n=== 测试轨道计算精度 ===")
    
    tle1 = "1 25544U 98067A   24144.50000000  .00020000  00000-0  30000-3 0  9993"
    tle2 = "2 25544  51.6400 180.0000 0006703  90.0000 270.0000 15.49561209  1234"
    
    sat = Satrec.twoline2rv(tle1, tle2)
    
    current_time = datetime.utcnow()
    
    print(f"\n卫星: ISS (ZARYA)")
    print(f"时间: {current_time}")
    
    positions = []
    for i in range(10):
        time_point = current_time + timedelta(minutes=i * 10)
        
        jd, fr = jday(
            time_point.year, time_point.month, time_point.day,
            time_point.hour, time_point.minute, time_point.second
        )
        
        e, r, v = sat.sgp4(jd, fr)
        
        if e == 0:
            lon, lat, alt = eci_to_geodetic(np.array(r), jd, fr)
            r_mag = np.linalg.norm(r)
            
            positions.append({
                "time": time_point,
                "eci": r,
                "lon": lon,
                "lat": lat,
                "alt": alt,
                "r_mag": r_mag
            })
            
            print(f"\n  T+{i*10:3d}分钟:")
            print(f"    ECI: [{r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}] km")
            print(f"    大地: 经度={lon:.4f}°, 纬度={lat:.4f}°, 高度={alt:.2f} km")
            print(f"    轨道半径: {r_mag:.2f} km")
    
    print(f"\n轨道周期统计:")
    alts = [p["alt"] for p in positions]
    print(f"  高度范围: {min(alts):.2f} - {max(alts):.2f} km")
    print(f"  高度变化: {max(alts) - min(alts):.4f} km")
    
    r_mags = [p["r_mag"] for p in positions]
    print(f"  轨道半径范围: {min(r_mags):.2f} - {max(r_mags):.2f} km")
    print(f"  轨道半径变化: {max(r_mags) - min(r_mags):.4f} km")


def test_elliptical_orbit():
    print("\n\n=== 测试椭圆轨道(Molniya) ===")
    
    tle1 = "1 27411U 02003A   24144.50000000  .00000100  00000-0  10000-3 0  9999"
    tle2 = "2 27411  63.4000 120.0000 7400000 280.0000  20.0000  2.00600000  1234"
    
    sat = Satrec.twoline2rv(tle1, tle2)
    
    current_time = datetime.utcnow()
    
    print(f"\n卫星: MOLNIYA 1-90")
    print(f"偏心率: 0.74 (高椭圆轨道)")
    
    positions = []
    period_minutes = 720
    
    for i in range(24):
        time_point = current_time + timedelta(minutes=i * 30)
        
        jd, fr = jday(
            time_point.year, time_point.month, time_point.day,
            time_point.hour, time_point.minute, time_point.second
        )
        
        e, r, v = sat.sgp4(jd, fr)
        
        if e == 0:
            lon, lat, alt = eci_to_geodetic(np.array(r), jd, fr)
            r_mag = np.linalg.norm(r)
            
            positions.append({
                "time": time_point,
                "alt": alt,
                "r_mag": r_mag
            })
    
    alts = [p["alt"] for p in positions]
    r_mags = [p["r_mag"] for p in positions]
    
    print(f"\n  近地点高度: {min(alts):.2f} km")
    print(f"  远地点高度: {max(alts):.2f} km")
    print(f"  近地点轨道半径: {min(r_mags):.2f} km")
    print(f"  远地点轨道半径: {max(r_mags):.2f} km")
    
    expected_perigee = 6371 * (1 - 0.74)
    expected_apogee = 6371 * (1 + 0.74)
    print(f"\n  预期近地点半径: ~{expected_perigee:.2f} km")
    print(f"  预期远地点半径: ~{expected_apogee:.2f} km")


if __name__ == "__main__":
    test_coordinate_conversion()
    test_orbit_accuracy()
    test_elliptical_orbit()
    print("\n\n=== 精度验证完成 ===")
