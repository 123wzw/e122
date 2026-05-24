from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import numpy as np
from typing import List, Dict, Any
from pydantic import BaseModel

from tle_data import TLE_SATELLITES

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SatelliteInfo(BaseModel):
    id: int
    name: str
    tle1: str
    tle2: str

class Position(BaseModel):
    longitude: float
    latitude: float
    altitude: float

class SatellitePosition(BaseModel):
    id: int
    name: str
    position: Position
    timestamp: str

class OrbitPoint(BaseModel):
    longitude: float
    latitude: float
    altitude: float
    timestamp: str

class SatelliteOrbit(BaseModel):
    id: int
    name: str
    orbit: List[OrbitPoint]

class CollisionWarning(BaseModel):
    satellite1_id: int
    satellite1_name: str
    satellite2_id: int
    satellite2_name: str
    distance_km: float
    timestamp: str


class DeltaV(BaseModel):
    radial: float = 0.0
    tangential: float = 0.0
    normal: float = 0.0


class OrbitManeuverRequest(BaseModel):
    satellite_id: int
    delta_v: DeltaV
    maneuver_time: str = None


class OrbitManeuverResponse(BaseModel):
    satellite_id: int
    satellite_name: str
    original_orbit: List[OrbitPoint]
    maneuvered_orbit: List[OrbitPoint]
    delta_v: DeltaV
    delta_v_magnitude: float
    maneuver_time: str


def compute_gmst(jd: float, fr: float) -> float:
    jd_ut1 = jd + fr
    t = (jd_ut1 - 2451545.0) / 36525.0
    
    gmst_sec = (67310.54841 + (876600 * 3600 + 8640184.812866) * t 
                + 0.093104 * t**2 - 6.2e-6 * t**3)
    
    gmst_rad = (gmst_sec % 86400.0) / 86400.0 * 2 * np.pi
    return gmst_rad


def eci_to_ecef(r_eci: np.ndarray, gmst: float) -> np.ndarray:
    cos_gmst = np.cos(gmst)
    sin_gmst = np.sin(gmst)
    
    rotation_matrix = np.array([
        [cos_gmst, sin_gmst, 0],
        [-sin_gmst, cos_gmst, 0],
        [0, 0, 1]
    ])
    
    return rotation_matrix @ r_eci


def ecef_to_geodetic(r_ecef: np.ndarray) -> tuple:
    x, y, z = r_ecef
    
    a = 6378.137
    e2 = 6.69437999014e-3
    b = a * np.sqrt(1 - e2)
    
    r = np.sqrt(x**2 + y**2)
    
    longitude = np.degrees(np.arctan2(y, x))
    
    if r < 1e-10:
        latitude = 90.0 if z > 0 else -90.0
        altitude = abs(z) - b
        return longitude, latitude, altitude
    
    p = r
    E = np.sqrt(a**2 - b**2)
    F = 54.0 * (b**2) * (z**2)
    G = p**2 + (1 - e2) * z**2 - e2 * E**2
    c = (e2**2 * F * p**2) / (G**3)
    s = np.power(1 + c + np.sqrt(c**2 + 2 * c), 1/3)
    k = s + 1 + 1 / s
    P = F / (3 * k**2 * G**2)
    Q = np.sqrt(1 + 2 * e2**2 * P)
    r0 = (-P * e2 * p) / (1 + Q) + np.sqrt(0.5 * a**2 * (1 + 1/Q) 
           - P * (1 - e2) * z**2 / (Q * (1 + Q)) - 0.5 * P * p**2)
    
    U = np.sqrt((p - e2 * r0)**2 + z**2)
    V = np.sqrt((p - e2 * r0)**2 + (1 - e2) * z**2)
    
    z0 = (b**2 * z) / (a * V)
    
    latitude = np.degrees(np.arctan2(z + (a**2 - b**2) * z0 / (b * V), p))
    altitude = U * (1 - b**2 / (a * V))
    
    return longitude, latitude, altitude


def eci_to_geodetic(r: np.ndarray, jd: float, fr: float) -> tuple:
    gmst = compute_gmst(jd, fr)
    r_ecef = eci_to_ecef(r, gmst)
    longitude, latitude, altitude = ecef_to_geodetic(r_ecef)
    return longitude, latitude, altitude


def get_satellite_position(sat: Satrec, current_time: datetime) -> Dict[str, Any]:
    jd, fr = jday(
        current_time.year, current_time.month, current_time.day,
        current_time.hour, current_time.minute, current_time.second
    )
    
    e, r, v = sat.sgp4(jd, fr)
    
    if e != 0:
        return None
    
    r_km = np.array(r)
    
    longitude, latitude, altitude = eci_to_geodetic(r_km, jd, fr)
    
    return {
        "longitude": float(longitude),
        "latitude": float(latitude),
        "altitude": float(altitude),
        "position_eci": r_km.tolist()
    }


@app.get("/api/satellites", response_model=List[SatelliteInfo])
async def get_satellites():
    return [
        {
            "id": sat["id"],
            "name": sat["name"],
            "tle1": sat["tle1"],
            "tle2": sat["tle2"]
        }
        for sat in TLE_SATELLITES
    ]


@app.get("/api/satellites/{satellite_id}/position", response_model=SatellitePosition)
async def get_satellite_current_position(satellite_id: int):
    sat_data = next((s for s in TLE_SATELLITES if s["id"] == satellite_id), None)
    if not sat_data:
        raise HTTPException(status_code=404, detail="Satellite not found")
    
    sat = Satrec.twoline2rv(sat_data["tle1"], sat_data["tle2"])
    current_time = datetime.utcnow()
    
    pos_data = get_satellite_position(sat, current_time)
    if pos_data is None:
        raise HTTPException(status_code=500, detail="Failed to compute position")
    
    return {
        "id": satellite_id,
        "name": sat_data["name"],
        "position": {
            "longitude": pos_data["longitude"],
            "latitude": pos_data["latitude"],
            "altitude": pos_data["altitude"]
        },
        "timestamp": current_time.isoformat() + "Z"
    }


@app.get("/api/satellites/positions", response_model=List[SatellitePosition])
async def get_all_satellites_position():
    current_time = datetime.utcnow()
    positions = []
    
    for sat_data in TLE_SATELLITES:
        sat = Satrec.twoline2rv(sat_data["tle1"], sat_data["tle2"])
        pos_data = get_satellite_position(sat, current_time)
        
        if pos_data:
            positions.append({
                "id": sat_data["id"],
                "name": sat_data["name"],
                "position": {
                    "longitude": pos_data["longitude"],
                    "latitude": pos_data["latitude"],
                    "altitude": pos_data["altitude"]
                },
                "timestamp": current_time.isoformat() + "Z"
            })
    
    return positions


@app.get("/api/satellites/{satellite_id}/orbit", response_model=SatelliteOrbit)
async def get_satellite_orbit(satellite_id: int, hours: float = 24.0, points_per_hour: int = 60):
    sat_data = next((s for s in TLE_SATELLITES if s["id"] == satellite_id), None)
    if not sat_data:
        raise HTTPException(status_code=404, detail="Satellite not found")
    
    sat = Satrec.twoline2rv(sat_data["tle1"], sat_data["tle2"])
    current_time = datetime.utcnow()
    
    orbit_points = []
    total_points = int(hours * points_per_hour)
    time_step = timedelta(hours=hours) / total_points
    
    for i in range(total_points):
        time_point = current_time + i * time_step
        pos_data = get_satellite_position(sat, time_point)
        
        if pos_data:
            orbit_points.append({
                "longitude": pos_data["longitude"],
                "latitude": pos_data["latitude"],
                "altitude": pos_data["altitude"],
                "timestamp": time_point.isoformat() + "Z"
            })
    
    return {
        "id": satellite_id,
        "name": sat_data["name"],
        "orbit": orbit_points
    }


@app.get("/api/satellites/orbits", response_model=List[SatelliteOrbit])
async def get_all_satellites_orbit(hours: float = 24.0, points_per_hour: int = 60):
    current_time = datetime.utcnow()
    all_orbits = []
    
    for sat_data in TLE_SATELLITES:
        sat = Satrec.twoline2rv(sat_data["tle1"], sat_data["tle2"])
        
        orbit_points = []
        total_points = int(hours * points_per_hour)
        time_step = timedelta(hours=hours) / total_points
        
        for i in range(total_points):
            time_point = current_time + i * time_step
            pos_data = get_satellite_position(sat, time_point)
            
            if pos_data:
                orbit_points.append({
                    "longitude": pos_data["longitude"],
                    "latitude": pos_data["latitude"],
                    "altitude": pos_data["altitude"],
                    "timestamp": time_point.isoformat() + "Z"
                })
        
        all_orbits.append({
            "id": sat_data["id"],
            "name": sat_data["name"],
            "orbit": orbit_points
        })
    
    return all_orbits


def get_satellite_eci_position(sat: Satrec, time_point: datetime) -> np.ndarray:
    jd, fr = jday(
        time_point.year, time_point.month, time_point.day,
        time_point.hour, time_point.minute, time_point.second
    )
    
    e, r, v = sat.sgp4(jd, fr)
    
    if e != 0:
        return None
    
    return np.array(r)


def compute_distance_at_time(sat1: Satrec, sat2: Satrec, time_point: datetime) -> float:
    pos1 = get_satellite_eci_position(sat1, time_point)
    pos2 = get_satellite_eci_position(sat2, time_point)
    
    if pos1 is None or pos2 is None:
        return float('inf')
    
    return float(np.linalg.norm(pos1 - pos2))


def find_closest_approach(sat1: Satrec, sat2: Satrec, start_time: datetime, 
                          end_time: datetime, iterations: int = 10) -> tuple:
    left = start_time
    right = end_time
    
    for _ in range(iterations):
        duration = (right - left).total_seconds()
        mid1 = left + timedelta(seconds=duration * 0.333)
        mid2 = left + timedelta(seconds=duration * 0.666)
        
        dist1 = compute_distance_at_time(sat1, sat2, mid1)
        dist2 = compute_distance_at_time(sat1, sat2, mid2)
        
        if dist1 < dist2:
            right = mid2
        else:
            left = mid1
    
    mid_time = left + (right - left) / 2
    min_dist = compute_distance_at_time(sat1, sat2, mid_time)
    
    return min_dist, mid_time


def detect_close_approaches(sat1: Satrec, sat2: Satrec, start_time: datetime, 
                            end_time: datetime, threshold_km: float, 
                            coarse_step_minutes: int = 2) -> list:
    approaches = []
    current_time = start_time
    coarse_step = timedelta(minutes=coarse_step_minutes)
    
    prev_distance = compute_distance_at_time(sat1, sat2, current_time)
    
    while current_time < end_time:
        next_time = current_time + coarse_step
        if next_time > end_time:
            next_time = end_time
        
        curr_distance = compute_distance_at_time(sat1, sat2, next_time)
        
        if (prev_distance < threshold_km * 5 or curr_distance < threshold_km * 5):
            window_start = current_time - coarse_step
            window_end = next_time + coarse_step
            
            if window_start < start_time:
                window_start = start_time
            if window_end > end_time:
                window_end = end_time
            
            min_dist, closest_time = find_closest_approach(
                sat1, sat2, window_start, window_end, iterations=15
            )
            
            if min_dist < threshold_km:
                approaches.append({
                    "distance": min_dist,
                    "time": closest_time
                })
        
        prev_distance = curr_distance
        current_time = next_time
    
    return approaches


@app.get("/api/collision-warnings", response_model=List[CollisionWarning])
async def get_collision_warnings(hours: float = 24.0, threshold_km: float = 1.0, check_interval_minutes: int = 1):
    current_time = datetime.utcnow()
    end_time = current_time + timedelta(hours=hours)
    warnings = []
    
    satellites = []
    for sat_data in TLE_SATELLITES:
        sat = Satrec.twoline2rv(sat_data["tle1"], sat_data["tle2"])
        satellites.append({
            "id": sat_data["id"],
            "name": sat_data["name"],
            "sat": sat
        })
    
    for i in range(len(satellites)):
        for j in range(i + 1, len(satellites)):
            sat1_info = satellites[i]
            sat2_info = satellites[j]
            
            approaches = detect_close_approaches(
                sat1_info["sat"], sat2_info["sat"],
                current_time, end_time, threshold_km,
                coarse_step_minutes=check_interval_minutes
            )
            
            for approach in approaches:
                existing = next(
                    (w for w in warnings 
                     if (w["satellite1_id"] == sat1_info["id"] and w["satellite2_id"] == sat2_info["id"]) or
                        (w["satellite1_id"] == sat2_info["id"] and w["satellite2_id"] == sat1_info["id"]),
                    None
                )
                
                if existing is None or approach["distance"] < existing["distance_km"]:
                    if existing:
                        warnings.remove(existing)
                    
                    warnings.append({
                        "satellite1_id": sat1_info["id"],
                        "satellite1_name": sat1_info["name"],
                        "satellite2_id": sat2_info["id"],
                        "satellite2_name": sat2_info["name"],
                        "distance_km": approach["distance"],
                        "timestamp": approach["time"].isoformat() + "Z"
                    })
    
    return sorted(warnings, key=lambda x: x["distance_km"])


def get_satellite_state(sat: Satrec, time_point: datetime) -> tuple:
    jd, fr = jday(
        time_point.year, time_point.month, time_point.day,
        time_point.hour, time_point.minute, time_point.second
    )
    
    e, r, v = sat.sgp4(jd, fr)
    
    if e != 0:
        return None, None
    
    return np.array(r), np.array(v)


def rtn_to_eci_matrix(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    r_mag = np.linalg.norm(r_eci)
    v_mag = np.linalg.norm(v_eci)
    
    if r_mag < 1e-10 or v_mag < 1e-10:
        return np.eye(3)
    
    radial = r_eci / r_mag
    
    h = np.cross(r_eci, v_eci)
    h_mag = np.linalg.norm(h)
    if h_mag < 1e-10:
        normal = np.array([0, 0, 1])
    else:
        normal = h / h_mag
    
    tangential = np.cross(normal, radial)
    tangential = tangential / np.linalg.norm(tangential)
    
    normal = np.cross(radial, tangential)
    normal = normal / np.linalg.norm(normal)
    
    return np.column_stack([radial, tangential, normal])


def apply_delta_v(sat: Satrec, maneuver_time: datetime, delta_v_rtn: np.ndarray) -> Satrec:
    r_eci, v_eci = get_satellite_state(sat, maneuver_time)
    
    if r_eci is None or v_eci is None:
        return None
    
    rtn_matrix = rtn_to_eci_matrix(r_eci, v_eci)
    delta_v_eci = rtn_matrix @ delta_v_rtn
    
    new_v_eci = v_eci + delta_v_eci
    
    jd, fr = jday(
        maneuver_time.year, maneuver_time.month, maneuver_time.day,
        maneuver_time.hour, maneuver_time.minute, maneuver_time.second
    )
    
    new_sat = Satrec()
    new_sat.sgp4init(
        2, 72, 'maneuvered', jd + fr,
        0.0, 0.0, 0.0,
        r_eci[0], r_eci[1], r_eci[2],
        new_v_eci[0], new_v_eci[1], new_v_eci[2]
    )
    
    return new_sat


def propagate_orbit(sat: Satrec, start_time: datetime, hours: float, 
                    points_per_hour: int = 60) -> List[Dict[str, Any]]:
    orbit_points = []
    total_points = int(hours * points_per_hour)
    time_step = timedelta(hours=hours) / total_points
    
    for i in range(total_points):
        time_point = start_time + i * time_step
        r_eci, v_eci = get_satellite_state(sat, time_point)
        
        if r_eci is not None:
            jd, fr = jday(
                time_point.year, time_point.month, time_point.day,
                time_point.hour, time_point.minute, time_point.second
            )
            longitude, latitude, altitude = eci_to_geodetic(r_eci, jd, fr)
            
            orbit_points.append({
                "longitude": longitude,
                "latitude": latitude,
                "altitude": altitude,
                "timestamp": time_point.isoformat() + "Z"
            })
    
    return orbit_points


@app.post("/api/maneuver", response_model=OrbitManeuverResponse)
async def compute_orbit_maneuver(request: OrbitManeuverRequest):
    sat_data = next((s for s in TLE_SATELLITES if s["id"] == request.satellite_id), None)
    if not sat_data:
        raise HTTPException(status_code=404, detail="Satellite not found")
    
    if request.maneuver_time:
        try:
            maneuver_time = datetime.fromisoformat(request.maneuver_time.replace('Z', '+00:00'))
        except ValueError:
            maneuver_time = datetime.utcnow()
    else:
        maneuver_time = datetime.utcnow()
    
    sat = Satrec.twoline2rv(sat_data["tle1"], sat_data["tle2"])
    
    delta_v_rtn = np.array([
        request.delta_v.radial,
        request.delta_v.tangential,
        request.delta_v.normal
    ])
    delta_v_magnitude = float(np.linalg.norm(delta_v_rtn))
    
    original_orbit = propagate_orbit(sat, maneuver_time, hours=24, points_per_hour=120)
    
    maneuvered_sat = apply_delta_v(sat, maneuver_time, delta_v_rtn)
    if maneuvered_sat is None:
        raise HTTPException(status_code=500, detail="Failed to apply delta-v")
    
    maneuvered_orbit = propagate_orbit(maneuvered_sat, maneuver_time, hours=24, points_per_hour=120)
    
    return {
        "satellite_id": request.satellite_id,
        "satellite_name": sat_data["name"],
        "original_orbit": original_orbit,
        "maneuvered_orbit": maneuvered_orbit,
        "delta_v": {
            "radial": request.delta_v.radial,
            "tangential": request.delta_v.tangential,
            "normal": request.delta_v.normal
        },
        "delta_v_magnitude": delta_v_magnitude,
        "maneuver_time": maneuver_time.isoformat() + "Z"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
