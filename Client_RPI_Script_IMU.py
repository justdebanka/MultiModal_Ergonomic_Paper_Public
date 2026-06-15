import time
import math
import socket
import json
import numpy as np


IMU_ID = "IMU1"  # Change to "IMU2" or "IMU3" ...."IMU12" on the corresponding Pis

SERVER_IP = "192.168.4.10" 
PORT = 5005
SAMPLING_RATE_HZ = 50
DT = 1.0 / SAMPLING_RATE_HZ

MPU6050_ADDR = 0x68


try:
    import smbus
    bus = smbus.SMBus(1)
    bus.write_byte_data(MPU6050_ADDR, 0x6B, 0x00)
    print(f"[{IMU_ID}] Local I2C link verification: OK.")
except Exception as e:
    print(f"\n[{IMU_ID}] HARDWARE ERROR: Cannot find MPU6050 sensor on I2C bus pins.")
    exit()

def read_sensor_dynamics():
    """Reads 14 bytes from MPU6050 and converts safely to signed integers via bytes."""
    data = bus.read_i2c_block_data(MPU6050_ADDR, 0x3B, 14)
    ax = int.from_bytes(data[0:2],   byteorder='big', signed=True) / 16384.0
    ay = int.from_bytes(data[2:4],   byteorder='big', signed=True) / 16384.0
    az = int.from_bytes(data[4:6],   byteorder='big', signed=True) / 16384.0
    gx = int.from_bytes(data[8:10],  byteorder='big', signed=True) / 131.0
    gz = int.from_bytes(data[12:14], byteorder='big', signed=True) / 131.0
    return ax, ay, az, gx, gz


while True:
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    print(f"\n[{IMU_ID}] Connecting to central cluster master at {SERVER_IP}:{PORT}...")
    
    # 1. Server Presence Verification Loop
    while True:
        try:
            client_socket.connect((SERVER_IP, PORT))
            reg_packet = json.dumps({"register_id": IMU_ID, "hardware_status": "OK"}) + "\n"
            client_socket.sendall(reg_packet.encode('utf-8'))
            print(f"[{IMU_ID}] Handshake accepted. Idling in lockstep until master command issued...")
            break
        except socket.error:
            print(f"[{IMU_ID}] Cluster server offline. Retrying link in 2 seconds...")
            time.sleep(2)
            
    
    stream_authorized = False
    try:
        server_command = client_socket.recv(1024).decode('utf-8')
        if "START_STREAM" in server_command:
            print(f"[{IMU_ID}] SUCCESS: Cluster broadcast received! Running tracking loop...")
            stream_authorized = True
        elif "REJECT_CONN" in server_command or "CLUSTER_RESET" in server_command:
            print(f"[{IMU_ID}] Connection rejected or reset by server policies.")
            client_socket.close()
            time.sleep(3)
            continue
    except socket.error:
        print(f"[{IMU_ID}] Connection dropped during cluster allocation phase.")
        client_socket.close()
        continue

    
    pitch, yaw = 0.0, 0.0

    
    if stream_authorized:
        try:
            while True:
                loop_start = time.perf_counter()
                ax, ay, az, gx, gz = read_sensor_dynamics()
                
                denominator = math.sqrt(ay**2 + az**2)
                acc_pitch = math.degrees(math.atan2(-ax, denominator)) if denominator != 0 else 0.0
                
                pitch = 0.96 * (pitch + gx * DT) + 0.04 * acc_pitch
                yaw += gz * DT
                
                payload = {
                    "id": IMU_ID,
                    "timestamp": time.time(),
                    "pitch": round(pitch, 2),
                    "yaw": round(yaw, 2)
                }
                
                client_socket.sendall((json.dumps(payload) + "\n").encode('utf-8'))
                    
                elapsed = time.perf_counter() - loop_start
                if elapsed < DT:
                    time.sleep(DT - elapsed)
                    
        except socket.error as e:
            print(f"\n[{IMU_ID}] INTERLOCK ACTION: Cluster connection lost or reset command received ({e}).")
        finally:
            print(f"[{IMU_ID}] Re-entering core synchronization framework...")
            client_socket.close()
            time.sleep(1)
