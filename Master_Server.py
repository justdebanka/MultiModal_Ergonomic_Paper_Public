import socket
import threading
import json
import time
import csv
import os
import cv2
import mediapipe as mp
import numpy as np
import psutil

PORT = 5005
EXPECTED_NODES = {
    "IMU1", "IMU2", "IMU3", "IMU4_ENV",  # Person 1 Nodes
    "IMU5", "IMU6", "IMU7", "IMU8",      # Person 2 Nodes
    "IMU9", "IMU10", "IMU11", "IMU12"    # Person 3 Nodes
}

cluster_lock = threading.Lock()
connected_clients = {}
cluster_running = False

# Scaled Thread-Safe Local Cache for 12 IMU Streams
latest_imu_data = {
    f"IMU{i}": {"pitch": 0.0, "yaw": 0.0, "timestamp": 0.0} for i in range(1, 13)
}
latest_env_data = {"temp": 22.0, "hum": 45.0, "gas": "Normal", "noise": 45.0, "timestamp": 0.0}

# Official REBA Lookup Matrices
TABLE_A = [
    [[1, 2, 3, 4], [2, 3, 4, 5], [2, 4, 5, 6]],
    [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
    [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
    [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]]
]
TABLE_B = [
    [[1, 2, 2], [1, 2, 3]], [[1, 2, 3], [2, 3, 4]], [[3, 4, 5], [4, 5, 5]],
    [[4, 5, 5], [5, 6, 7]], [[6, 7, 8], [7, 8, 8]], [[7, 8, 8], [8, 9, 9]]
]
TABLE_C = [
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7], [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8], [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9], [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11], [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12], [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12], [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12]
]


CSV_LOGS = {
    "LANDMARKS": "mediapipe_landmarks_log.csv",
    "SYSTEM_LATENCIES": "system_latencies_log.csv",
    "SERVER_RESOURCES": "server_resources_log.csv",
    "ENVIRONMENT_RAW": "environmental_raw_log.csv"
}
HEADERS = {
    "LANDMARKS": ["Timestamp", "Person_ID", "Joint_Name", "ID", "X", "Y", "Visibility"],
    "SYSTEM_LATENCIES": ["Timestamp", "T_Total", "T_Capture", "T_Pose", "T_Feature", "T_Fusion", "T_Alert", "T_Response"],
    "SERVER_RESOURCES": ["Timestamp", "FPS", "CPU_Usage_Pct", "Memory_Usage_Pct"],
    "ENVIRONMENT_RAW": ["Timestamp", "Temperature_C", "Humidity_Pct", "Gas_Status", "Noise_dB"]
}


for i in range(1, 13):
    node_key = f"IMU{i}"
    CSV_LOGS[node_key] = f"imu{i}_raw_log.csv"
    HEADERS[node_key] = ["Timestamp", "Pitch", "Yaw"]


for p in [1, 2, 3]:
    CSV_LOGS[f"MP_REBA_P{p}"] = f"person{p}_mediapipe_reba_scores.csv"
    CSV_LOGS[f"REDUCED_REBA_P{p}"] = f"person{p}_mediapipe_reduced_reba_scores.csv"
    CSV_LOGS[f"IMU_REBA_P{p}"] = f"person{p}_imu_reba_scores.csv"
    CSV_LOGS[f"COMBINED_HRS_P{p}"] = f"person{p}_final_combined_hrs_log.csv"
    
    HEADERS[f"MP_REBA_P{p}"] = ["Timestamp", "Trunk_Ang", "Neck_Ang", "UpperArm_Ang", "LowerArm_Ang", "Knee_Ang", "REBA_Score"]
    HEADERS[f"REDUCED_REBA_P{p}"] = ["Timestamp", "Original_REBA", "Reduced_Score", "Classification"]
    HEADERS[f"IMU_REBA_P{p}"] = ["Timestamp", "Rel_Trunk_Pitch", "Rel_UpperArm_Pitch", "Rel_Elbow_Pitch", "IMU_REBA_Score"]
    HEADERS[f"COMBINED_HRS_P{p}"] = ["Timestamp", "MediaPipe_REBA", "IMU_REBA", "Env_Risk_Score", "Final_Combined_HRS", "HRS_Risk_Tier"]

for key, filename in CSV_LOGS.items():
    if not os.path.exists(filename):
        with open(filename, 'w', newline='') as f:
            csv.writer(f).writerow(HEADERS[key])

def append_csv_row(key, row):
    with open(CSV_LOGS[key], 'a', newline='') as f:
        csv.writer(f).writerow(row)


def calculate_angle_2d(a, b, c):
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

def execute_reba_matrix_lookup(t, n, lg, ua, la, wr=1):
    trunk = np.clip(t, 1, 5); neck = np.clip(n, 1, 3); legs = np.clip(lg, 1, 4)
    u_arm = np.clip(ua, 1, 6); l_arm = np.clip(la, 1, 2); wrist = np.clip(wr, 1, 3)
    posture_a = TABLE_A[trunk - 1][neck - 1][legs - 1]
    posture_b = TABLE_B[u_arm - 1][l_arm - 1][wrist - 1]
    return TABLE_C[posture_a - 1][posture_b - 1]

def evaluate_environmental_risk():
    with cluster_lock:
        noise = latest_env_data["noise"]
        gas = latest_env_data["gas"]
        temp = latest_env_data["temp"]
    s_noise = 1 if noise <= 55 else (5 if noise <= 70 else (10 if noise <= 85 else 15))
    s_gas = 15 if gas == "GasDetected" else 1
    s_temp = 1 if (18.0 <= temp <= 26.0) else 15
    return float((0.40 * s_noise) + (0.30 * s_gas) + (0.30 * s_temp))

# ==============================================================================
# NETWORK MANAGEMENT & STREAM PARSERS
# ==============================================================================
def break_cluster_interlock(message):
    global cluster_running, connected_clients
    with cluster_lock:
        if not cluster_running: return
        cluster_running = False
        print(f"\n[INTERLOCK TRIGGERED] Reason: {message}")
        for node_id, (sock, _) in list(connected_clients.items()):
            try: sock.sendall(b"CLUSTER_RESET\n"); sock.close()
            except: pass
        connected_clients.clear()

def incoming_stream_parser(conn, node_id):
    global cluster_running, latest_imu_data, latest_env_data
    buffer = ""
    try:
        while True:
            if not cluster_running: break
            data = conn.recv(2024).decode('utf-8')
            if not data:
                break_cluster_interlock(f"Node '{node_id}' cleanly dropped out.")
                break
            buffer += data
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                if line and cluster_running:
                    packet = json.loads(line)
                    ts, p, y = packet["timestamp"], packet["pitch"], packet["yaw"]
                    
                    if node_id == "IMU4_ENV":
                        append_csv_row("IMU4", [ts, p, y])
                        if packet.get("env_update"):
                            ed = packet["env_data"]
                            append_csv_row("ENVIRONMENT_RAW", [ts, ed["temp"], ed["hum"], ed["gas"], ed["noise"]])
                            with cluster_lock:
                                latest_env_data.update({"temp": ed["temp"], "hum": ed["hum"], "gas": ed["gas"], "noise": ed["noise"], "timestamp": ts})
                        with cluster_lock: latest_imu_data["IMU4"] = {"pitch": p, "yaw": y, "timestamp": ts}
                    else:
                        append_csv_row(node_id, [ts, p, y])
                        with cluster_lock: latest_imu_data[node_id] = {"pitch": p, "yaw": y, "timestamp": ts}
    except Exception as e:
        break_cluster_interlock(f"Network error on stream line '{node_id}': {e}")

def client_registration_listener(conn, addr):
    global cluster_running, connected_clients
    try:
        data = conn.recv(1024).decode('utf-8')
        if not data: return
        packet = json.loads(data.split('\n')[0])
        node_id, status = packet.get("register_id"), packet.get("hardware_status", "FAIL")
        
        with cluster_lock:
            if cluster_running or node_id not in EXPECTED_NODES or status != "OK":
                conn.sendall(b"REJECT_CONN\n"); conn.close(); return
            connected_clients[node_id] = (conn, addr)
            print(f"[NET REGISTER] {node_id} Connected from {addr} ({len(connected_clients)}/12 Online)")
    except:
        try: conn.close()
        except: pass

def background_server_socket():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen(15)
    while True:
        try: conn, addr = server.accept(); threading.Thread(target=client_registration_listener, args=(conn, addr), daemon=True).start()
        except: break


threading.Thread(target=background_server_socket, daemon=True).start()


mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


pose_model = mp_pose.Pose(model_complexity=1, min_detection_confidence=0.4, min_tracking_confidence=0.4)
cap = cv2.VideoCapture(0)

# Multi-Person Alert Tracker State Dictionaries
last_risk_tier = {1: 1, 2: 1, 3: 1}
ts_state_entry = {1: time.time(), 2: time.time(), 3: time.time()}
t_alert_val = {1: 0.0, 2: 0.0, 3: 0.0}
t_response_val = {1: 0.0, 2: 0.0, 3: 0.0}

total_processed_frames = 0
system_execution_start = time.time()

print("\nAwaiting network registration handshakes from 12 client RPi endpoints...")
while True:
    with cluster_lock: ready = (len(connected_clients) == len(EXPECTED_NODES))
    if ready: break
    time.sleep(0.5)

input("\n[LOCK STABLE] All 12 Nodes Handshaked. Press [ENTER] to broadcast START_STREAM...\n")
with cluster_lock:
    cluster_running = True
    for nid, (c_sock, _) in connected_clients.items():
        c_sock.sendall(b"START_STREAM\n")
        threading.Thread(target=incoming_stream_parser, args=(c_sock, nid), daemon=True).start()

try:
    while cap.isOpened():
        with cluster_lock:
            if not cluster_running: break
                
        t_cap_start = time.perf_counter()
        ret, frame = cap.read()
        t_capture = time.perf_counter() - t_cap_start
        if not ret: break
        
        ts_now = time.time()
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        t_pose_start = time.perf_counter()
        results = pose_model.process(rgb_frame)
        t_pose = time.perf_counter() - t_pose_start
        
        t_feat_start = time.perf_counter()
        detected_persons_landmarks = []
        
        
        if results.pose_landmarks:
            # Save the primary detected skeleton into our spatial list
            detected_persons_landmarks.append(results.pose_landmarks.landmark)
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
        
        detected_persons_landmarks.sort(key=lambda lm: lm[23].x) # Sort by Hip joint X coordinate
        
        t_feature_accum = time.perf_counter() - t_feat_start
        t_fusion_accum = 0.0
        
        
        person_hrs_summary = {1: 1.0, 2: 1.0, 3: 1.0}
        person_class_summary = {1: "No Risk", 2: "No Risk", 3: "No Risk"}

        
        for p_idx in [1, 2, 3]:
            mp_reba = 1
            
            
            if len(detected_persons_landmarks) >= p_idx:
                t_f_start = time.perf_counter()
                lm = detected_persons_landmarks[p_idx - 1]
                
                target_lms = {"L_EAR": 7, "L_SHOULDER": 11, "L_ELBOW": 13, "L_WRIST": 15, "L_HIP": 23, "L_KNEE": 25, "L_ANKLE": 27}
                for name, idx in target_lms.items():
                    append_csv_row("LANDMARKS", [ts_now, f"Person_{p_idx}", name, idx, lm[idx].x, lm[idx].y, lm[idx].visibility])
                
                
                ear = np.array([lm[7].x * w, lm[7].y * h])
                sh = np.array([lm[11].x * w, lm[11].y * h])
                el = np.array([lm[13].x * w, lm[13].y * h])
                wr = np.array([lm[15].x * w, lm[15].y * h])
                hp = np.array([lm[23].x * w, lm[23].y * h])
                kn = np.array([lm[25].x * w, lm[25].y * h])
                ak = np.array([lm[27].x * w, lm[27].y * h])
                
                t_ang = abs(180 - calculate_angle_2d(sh, hp, kn))
                n_ang = abs(180 - calculate_angle_2d(ear, sh, hp))
                ua_ang = abs(180 - calculate_angle_2d(hp, sh, el))
                la_ang = calculate_angle_2d(sh, el, wr)
                k_ang = abs(180 - calculate_angle_2d(hp, kn, ak))
                
                s_trunk = 1 if t_ang <= 10 else (2 if t_ang <= 20 else (3 if t_ang <= 60 else 4))
                s_neck = 1 if n_ang <= 20 else 2
                s_u_arm = 1 if ua_ang <= 20 else (2 if ua_ang <= 45 else (3 if ua_ang <= 90 else 4))
                s_l_arm = 1 if (60 <= la_ang <= 100) else 2
                s_leg = 1 if k_ang <= 30 else (2 if k_ang <= 60 else 3)
                
                mp_reba = execute_reba_matrix_lookup(s_trunk, s_neck, s_leg, s_u_arm, s_l_arm)
                t_feature_accum += (time.perf_counter() - t_f_start)
                
                append_csv_row(f"MP_REBA_P{p_idx}", [ts_now, round(t_ang, 2), round(n_ang, 2), round(ua_ang, 2), round(la_ang, 2), round(k_ang, 2), mp_reba])
                mp_red = 1 if mp_reba <= 3 else (2 if mp_reba <= 7 else 3)
                append_csv_row(f"REDUCED_REBA_P{p_idx}", [ts_now, mp_reba, mp_red, "No Risk" if mp_red == 1 else ("Moderate Risk" if mp_red == 2 else "High Risk")])

            
            t_fuse_start = time.perf_counter()
            offset = (p_idx - 1) * 4
            imu_group = [f"IMU{offset + 1}", f"IMU{offset + 2}", f"IMU{offset + 3}", f"IMU{offset + 4}"]
            
            with cluster_lock:
                imu_p1 = latest_imu_data[imu_group[0]]["pitch"]
                imu_p2 = latest_imu_data[imu_group[1]]["pitch"]
                imu_p3 = latest_imu_data[imu_group[2]]["pitch"]
                imu_p4 = latest_imu_data[imu_group[3]]["pitch"]
                
            rel_trunk = abs(imu_p1 - imu_p2)
            rel_uarm = abs(imu_p3 - imu_p1)
            rel_larm = abs(imu_p4 - imu_p3)
            
            s_imu_trunk = 1 if rel_trunk <= 10 else (2 if rel_trunk <= 20 else (3 if rel_trunk <= 60 else 4))
            s_imu_uarm = 1 if rel_uarm <= 20 else (2 if rel_uarm <= 45 else (3 if rel_uarm <= 90 else 4))
            s_imu_larm = 1 if (60 <= rel_larm <= 100) else 2
            
            imu_reba = execute_reba_matrix_lookup(s_imu_trunk, 1, 1, s_imu_uarm, s_imu_larm)
            append_csv_row(f"IMU_REBA_P{p_idx}", [ts_now, round(rel_trunk, 2), round(rel_uarm, 2), round(rel_larm, 2), imu_reba])
            
            
            env_risk = evaluate_environmental_risk()
            
            
            final_hrs = (0.85 * mp_reba) + (0.10 * imu_reba) + (0.05 * env_risk)
            t_fusion_accum += (time.perf_counter() - t_fuse_start)
            
            hrs_reduced = 1 if final_hrs <= 3.0 else (2 if final_hrs <= 7.0 else 3)
            hrs_class = "No Risk" if hrs_reduced == 1 else ("Moderate Risk" if hrs_reduced == 2 else "High Risk")
            
            person_hrs_summary[p_idx] = final_hrs
            person_class_summary[p_idx] = hrs_class
            append_csv_row(f"COMBINED_HRS_P{p_idx}", [ts_now, mp_reba, imu_reba, env_risk, round(final_hrs, 2), hrs_class])
            
            # --- INDEPENDENT STATE TRANSITION VERIFICATION ---
            if hrs_reduced > last_risk_tier[p_idx]:
                t_alert_val[p_idx] = ts_now - ts_state_entry[p_idx]
                t_response_val[p_idx] = 0.0
                ts_state_entry[p_idx] = ts_now
                last_risk_tier[p_idx] = hrs_reduced
            elif hrs_reduced < last_risk_tier[p_idx]:
                t_response_val[p_idx] = ts_now - ts_state_entry[p_idx]
                t_alert_val[p_idx] = 0.0
                ts_state_entry[p_idx] = ts_now
                last_risk_tier[p_idx] = hrs_reduced
            else:
                t_alert_val[p_idx] = 0.0
                t_response_val[p_idx] = 0.0

        
        total_processed_frames += 1
        fps = total_processed_frames / (time.time() - system_execution_start)
        t_total = t_capture + t_pose + t_feature_accum + t_fusion_accum + max(t_alert_val.values())
        
        append_csv_row("SYSTEM_LATENCIES", [ts_now, round(t_total, 5), round(t_capture, 5), round(t_pose, 5), round(t_feature_accum, 5), round(t_fusion_accum, 5), round(max(t_alert_val.values()), 2), round(max(t_response_val.values()), 2)])
        append_csv_row("SERVER_RESOURCES", [ts_now, round(fps, 2), psutil.cpu_percent(), psutil.virtual_memory().percent])
        
        
        for p_id in [1, 2, 3]:
            score = person_hrs_summary[p_id]
            h_color = (0, 0, 255) if score > 7 else ((0, 255, 255) if score > 3 else (0, 255, 0))
            y_offset = (p_id - 1) * 110
            cv2.putText(frame, f"WORKER {p_id} HRS: {score:.2f} ({person_class_summary[p_id]})", (15, 35 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.65, h_color, 2)
            cv2.putText(frame, f"  -> T_Alert: {t_alert_val[p_id]:.2f}s | T_Resp: {t_response_val[p_id]:.2f}s", (15, 60 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.drawMarker(frame, (30 + (p_id*40), h - 30), h_color, cv2.MARKER_DIAMOND, 15, 2)
            
        cv2.putText(frame, f"CLUSTER ENGINE SYSTEM RES -> FPS: {fps:.1f} | CPU: {psutil.cpu_percent()}%", (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 120), 1)
        cv2.imshow("Central Holistic Multi-Person Ergonomic Fusion Engine", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

except KeyboardInterrupt:
    print("\n[SIGINT] Terminating cluster pipelines safely.")
finally:
    cap.release(); cv2.destroyAllWindows(); pose_model.close()
    break_cluster_interlock("Multi-person master execution server uncoupled.")
